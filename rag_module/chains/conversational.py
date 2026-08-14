"""
Conversational RAG -- 带对话记忆的 RAG。

面试核心价值:
1. RunnableWithMessageHistory -- 标准的多轮对话记忆管理
2. 问题上下文化 (contextualize) -- 将"那第二个呢"改写为可独立检索的问题
3. 多后端记忆存储 -- 内存 / SQL / Redis

使用方式:
    from rag_module.chains import ConversationalRAG

    rag = ConversationalRAG(pipeline)

    # 多轮对话
    rag.chat("什么是 RAG?", session_id="user1")
    rag.chat("它有什么优势?", session_id="user1")
    rag.chat("和传统搜索比呢?", session_id="user1")

    # 查看对话历史
    print(rag.get_history("user1"))
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

from .rag_chain import PipelineRetriever, format_docs


# ---- 问题上下文化 Prompt ----

CONTEXTUALIZE_SYSTEM_PROMPT = """根据对话历史，将用户的最新问题改写为一个独立、完整的检索查询。

规则:
- 如果最新问题已经完整独立，直接返回原问题
- 如果问题包含指代词（如"它"、"第二个"、"上面提到的"），从历史中解析出具体指代
- 如果问题是追问，补充必要的上下文使其独立可检索
- 只返回改写后的查询文本，不要加任何解释"""

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])


# ---- 对话 RAG Prompt ----

CONVERSATIONAL_RAG_SYSTEM_PROMPT = """你是一个专业、友好的知识问答助手。请根据提供的参考文档和对话历史回答用户问题。

回答规则:
1. 结合对话上下文理解用户的真实意图
2. 如果文档中有相关信息，准确引用并标注来源 [来源 N]
3. 如果文档信息不足以回答，诚实说明
4. 回答要自然、连贯，像人在对话一样
5. 使用中文回答"""

CONVERSATIONAL_RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONVERSATIONAL_RAG_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    ("human", (
        "# 参考文档\n\n"
        "{context}\n\n"
        "---\n\n"
        "# 用户问题\n\n"
        "{question}"
    )),
])


# ---- 内存对话历史存储 ----

class InMemoryHistory(BaseChatMessageHistory, BaseModel):
    """内存中的对话历史，适合开发和 demo。

    面试话术: 生产环境切换为 RedisChatMessageHistory 或 SQLChatMessageHistory，
    只需改一行历史工厂函数即可。
    """

    messages: List[BaseMessage] = Field(default_factory=list)
    max_turns: int = 10

    def add_messages(self, messages: List[BaseMessage]) -> None:
        self.messages.extend(messages)
        limit = self.max_turns * 2
        if len(self.messages) > limit:
            self.messages = self.messages[-limit:]

    def clear(self) -> None:
        self.messages = []


# ---- 全局历史存储 ----

_store: Dict[str, InMemoryHistory] = {}


def _get_session_history(session_id: str, max_history_turns: int = 10) -> BaseChatMessageHistory:
    """根据 session_id 获取或创建对话历史。

    面试话术: 这里切换存储后端即可支持分布式部署。
    例如: return SQLChatMessageHistory(session_id, connection_string)
    """
    if session_id not in _store:
        _store[session_id] = InMemoryHistory(max_turns=max_history_turns)
    else:
        _store[session_id].max_turns = max_history_turns
    return _store[session_id]


# ---- 对话式 RAG 类 ----

class ConversationalRAG:
    """带记忆的多轮 RAG 对话。

    核心流程:
    1. 问题上下文化: "那第二个呢" → "向量数据库 FAISS 有什么特点?"
    2. 使用上下文化后的问题进行检索
    3. 将检索结果 + 对话历史一起传给 LLM 生成回答

    面试亮点:
    - 不是简单的"把历史消息拼进 prompt"
    - 而是用单独的 LLM 调用做问题改写，保证检索质量
    - RunnableWithMessageHistory 自动管理消息窗口
    """

    def __init__(
        self,
        pipeline=None,
        llm_model: Optional[str] = None,
        top_k: int = 5,
        temperature: float = 0.3,
        max_history_turns: int = 10,
    ):
        """
        Args:
            pipeline:          RAGPipeline 实例
            llm_model:         LLM 模型名
            top_k:             检索文档数
            temperature:       LLM 温度
            max_history_turns: 保留最近 N 轮对话
        """
        import os

        if llm_model is None:
            llm_model = os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")

        self.top_k = top_k
        self.max_history_turns = max_history_turns

        # LLM client: reuse pipeline's client if available, otherwise create new
        if pipeline is not None and hasattr(pipeline, "generator") and pipeline.generator is not None:
            # Wrap the OpenAI client in a LangChain ChatOpenAI-compatible interface
            llm_client = pipeline.generator.llm_client
            self.llm = ChatOpenAI(
                model=llm_model,
                temperature=temperature,
                api_key=llm_client.api_key if hasattr(llm_client, "api_key") else os.getenv("OPENAI_API_KEY"),
                base_url=str(llm_client.base_url) if hasattr(llm_client, "base_url") else os.getenv("OPENAI_BASE_URL"),
                streaming=True,
            )
        else:
            self.llm = ChatOpenAI(
                model=llm_model,
                temperature=temperature,
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
                streaming=True,
            )

        # 检索器
        self.retriever = None
        if pipeline is not None:
            self.retriever = PipelineRetriever(pipeline=pipeline, top_k=top_k)

        # 问题上下文化链
        self.contextualize_chain = (
            CONTEXTUALIZE_PROMPT | self.llm | StrOutputParser()
        )

        # RAG 对话链（不带记忆包装，记忆在 RunnableWithMessageHistory 层）
        self._rag_chain = (
            RunnablePassthrough.assign(
                context=lambda x: self._retrieve_context(x["question"])
            )
            | CONVERSATIONAL_RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

        # 包装消息历史
        self.chain_with_history = RunnableWithMessageHistory(
            self._rag_chain,
            lambda sid: _get_session_history(sid, max_history_turns=self.max_history_turns),
            input_messages_key="question",
            history_messages_key="history",
        )

    def _retrieve_context(self, question: str) -> str:
        """检索并格式化上下文。"""
        if self.retriever is None:
            return "（未配置知识库）"
        docs = self.retriever._get_relevant_documents(question)
        return format_docs(docs)

    def _contextualize_question(
        self, question: str, session_id: str
    ) -> str:
        """将对话中的问题改写为独立的检索查询。"""
        history = _get_session_history(session_id)
        if not history.messages:
            return question

        try:
            contextualized = self.contextualize_chain.invoke({
                "question": question,
                "history": history.messages[-self.max_history_turns * 2:],
            })
            return contextualized.strip()
        except Exception as e:
            logger.warning("Question contextualization failed, using original: %s", e)
            return question

    def chat(
        self,
        question: str,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """多轮 RAG 对话（同步）。

        Args:
            question:   用户问题
            session_id: 会话 ID，不同 ID 的对话历史相互隔离

        Returns:
            {"answer": "...", "search_query": "...", "session_id": "..."}

        使用:
            rag = ConversationalRAG(pipeline)
            result = rag.chat("什么是 RAG?", session_id="user1")
            result = rag.chat("它有什么优势?", session_id="user1")
        """
        # Step 1: 问题上下文化
        search_query = self._contextualize_question(question, session_id)

        # Step 2: RAG 生成（自动注入对话历史）
        config = {"configurable": {"session_id": session_id}}
        answer = self.chain_with_history.invoke(
            {"question": search_query},
            config=config,
        )

        return {
            "answer": answer,
            "search_query": search_query,
            "session_id": session_id,
        }

    async def astream(
        self,
        question: str,
        session_id: str = "default",
    ):
        """多轮 RAG 对话（流式）。

        Yields:
            生成的文本片段。
        """
        search_query = self._contextualize_question(question, session_id)

        config = {"configurable": {"session_id": session_id}}
        async for chunk in self.chain_with_history.astream(
            {"question": search_query},
            config=config,
        ):
            yield chunk

    def stream(
        self,
        question: str,
        session_id: str = "default",
        search_query: Optional[str] = None,
    ):
        """多轮 RAG 对话（同步流式）。

        Args:
            question:     用户问题
            session_id:   会话 ID
            search_query: 预计算好的检索查询（与检索阶段保持一致）

        Yields:
            生成的文本片段。
        """
        if search_query is None:
            search_query = self._contextualize_question(question, session_id)

        config = {"configurable": {"session_id": session_id}}
        for chunk in self.chain_with_history.stream(
            {"question": search_query},
            config=config,
        ):
            yield chunk


    def get_history(self, session_id: str = "default") -> List[Dict]:
        """获取指定会话的对话历史。"""
        history = _get_session_history(session_id)
        return [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant",
             "content": m.content}
            for m in history.messages
        ]

    def clear_history(self, session_id: str = "default") -> None:
        """清除指定会话的对话历史。"""
        history = _get_session_history(session_id)
        history.clear()


def create_conversational_rag(
    pipeline=None,
    llm_model: Optional[str] = None,
    top_k: int = 5,
) -> ConversationalRAG:
    """便捷工厂函数。"""
    return ConversationalRAG(
        pipeline=pipeline,
        llm_model=llm_model,
        top_k=top_k,
    )


# ---- 独立运行 Demo ----

if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()

    from rag_module.pipeline import RAGPipeline

    # 初始化
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    pipe = RAGPipeline(
        embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "openai"),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
        llm_client=client,
        llm_model=os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo"),
        language="zh",
        hybrid_enabled=True,
    )

    docs_dir = os.getenv("RAG_DOCS_DIR", "./data/docs")
    pipe.build_knowledge_base(docs_dir)

    # 对话式 RAG
    rag = ConversationalRAG(pipeline=pipe)

    questions = [
        "什么是 RAG?",
        "它的核心步骤有哪些?",
        "第一个步骤具体怎么做?",
    ]

    for q in questions:
        result = rag.chat(q, session_id="demo")
        print(f"\n用户: {q}")
        if result["search_query"] != q:
            print(f"检索查询: {result['search_query']}")
        print(f"助手: {result['answer'][:300]}...")

    # 查看历史
    print("\n对话历史:")
    for msg in rag.get_history("demo"):
        print(f"  [{msg['role']}] {msg['content'][:80]}...")
