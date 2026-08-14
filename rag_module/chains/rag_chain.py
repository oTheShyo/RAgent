"""
LCEL RAG Chain -- 面试核心模块。

使用 LangChain Expression Language (LCEL) 构建 RAG 链，
展示以下 LangChain 核心概念:

1. RunnableParallel  -- 并行执行检索 + 透传原始问题
2. RunnablePassthrough -- 保持原始问题不被覆盖
3. RunnableLambda     -- 将自定义逻辑包裹为 LangChain Runnable
4. StrOutputParser    -- 流式输出解析
5. .with_fallbacks()  -- 降级策略
6. 自定义 BaseRetriever  -- 将自研检索器接入 LangChain 生态

运行方式:
    from rag_module.chains import build_rag_chain
    chain = build_rag_chain(pipeline)
    result = chain.invoke("什么是 RAG?")
    async for chunk in chain.astream("什么是 RAG?"):
        print(chunk, end="")
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict


# ---- 将自研 Pipeline 适配为 LangChain Retriever ----

class PipelineRetriever(BaseRetriever):
    """将 rag_module.Pipeline 的检索能力适配为 LangChain BaseRetriever。

    面试亮点: 展示如何将非 LangChain 代码无缝接入 LangChain 生态。
    不是简单调库，而是理解 LangChain 的抽象协议并正确实现。
    """

    pipeline: Any  # RAGPipeline 实例
    top_k: int = 5

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """同步检索。"""
        return self.pipeline.retrieve(query, top_k=self.top_k)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """异步检索。"""
        return self.pipeline.retrieve(query, top_k=self.top_k)


# ---- 文档格式化 ----

def format_docs(docs: List[Document]) -> str:
    """将检索到的文档列表格式化为上下文字符串。

    面试要点: 解释为什么要做格式化——
    1. 控制上下文长度，避免超出 LLM token 限制
    2. 标注来源，支持溯源
    3. 结构化呈现，帮助 LLM 更好理解
    """
    if not docs:
        return "未找到相关文档。"

    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "未知")
        content = doc.page_content.strip()[:800]
        parts.append(f"[来源 {i}] {source}\n{content}")

    return "\n\n---\n\n".join(parts)


# ---- RAG Prompt 模板 ----

RAG_SYSTEM_PROMPT = """你是一个专业的知识问答助手。请根据提供的参考文档回答用户问题。

回答规则:
1. 如果文档中有相关信息，请准确引用并标注来源编号，如 [来源 1]
2. 如果文档信息不足以回答，请诚实说明
3. 回答要简洁、有条理、用中文"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    ("human", (
        "# 参考文档\n\n"
        "{context}\n\n"
        "---\n\n"
        "# 用户问题\n\n"
        "{question}"
    )),
])


# ---- 构建 LCEL RAG 链 ----

def build_rag_chain(
    pipeline=None,
    llm_model: str = "gpt-3.5-turbo",
    top_k: int = 5,
    temperature: float = 0.3,
) -> Runnable[str, str]:
    """构建标准 LCEL RAG 链。

    这是面试中最重要的函数。链的结构:

        retriever  ──→ format_docs ──→ {"context": ..., "question": ...}
                                              │
        RunnablePassthrough() ────────────────┘
                                              │
                                              ▼
                                          prompt
                                              │
                                              ▼
                                            LLM
                                              │
                                              ▼
                                      StrOutputParser()

    面试讲解要点:
    - RunnableParallel: 并行执行两个分支，左边的检索+格式化，右边的透传问题
    - RunnablePassthrough: 不修改输入，只是把原始问题带到下游
    - 每个 | 操作符都是 observable 的，可以用 LangSmith 追踪每一步
    - .with_fallbacks(): 生产环境必须的降级策略

    Args:
        pipeline:    RAGPipeline 实例（可选，不传则只用 LLM 回答）
        llm_model:   LLM 模型名
        top_k:       检索文档数
        temperature: LLM 温度

    Returns:
        可调用的 LCEL 链 (Runnable[str, str])

    使用:
        chain = build_rag_chain(pipeline)
        answer = chain.invoke("什么是 RAG?")
        async for chunk in chain.astream("什么是 RAG?"):
            print(chunk, end="")
    """
    # 创建 LLM（从环境变量读取配置）
    import os
    from dotenv import load_dotenv
    load_dotenv()

    llm = ChatOpenAI(
        model=llm_model,
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        streaming=True,
    )

    # 构建检索分支
    if pipeline is not None:
        retriever = PipelineRetriever(pipeline=pipeline, top_k=top_k)
        context_branch: Runnable = retriever | format_docs
    else:
        # 无知识库时的降级：空上下文
        context_branch = RunnableLambda(lambda q: "（未配置知识库，将基于模型自身知识回答）")

    # LCEL 核心链
    rag_chain: Runnable[str, str] = (
        RunnableParallel(
            context=context_branch,
            question=RunnablePassthrough(),
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    # 添加降级策略: 使用相同配置的模型，且不重跑检索
    fallback_llm = ChatOpenAI(
        model=llm_model,
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        streaming=True,
    )

    fallback_context = RunnableLambda(
        lambda q: "（检索服务不可用，已降级为基于模型自身知识回答）"
    )

    fallback_chain = (
        RunnableParallel(
            context=fallback_context,
            question=RunnablePassthrough(),
        )
        | RAG_PROMPT
        | fallback_llm
        | StrOutputParser()
    )

    rag_chain = rag_chain.with_fallbacks([fallback_chain])

    return rag_chain


def create_lcel_rag_chain(
    pipeline=None,
    llm_model: Optional[str] = None,
    top_k: int = 5,
    temperature: float = 0.3,
):
    """便捷工厂函数：从 Pipeline 创建完整的 LCEL RAG 链。

    自动从环境变量读取模型配置。
    """
    import os

    if llm_model is None:
        llm_model = os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")

    return build_rag_chain(
        pipeline=pipeline,
        llm_model=llm_model,
        top_k=top_k,
        temperature=temperature,
    )


# ---- 独立运行 Demo ----

if __name__ == "__main__":
    import asyncio
    import os
    from dotenv import load_dotenv
    load_dotenv()

    from rag_module.pipeline import RAGPipeline
    from openai import OpenAI

    # 初始化 Pipeline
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

    # 构建 LCEL 链
    chain = build_rag_chain(pipeline=pipe)

    # 同步调用
    print("同步 RAG 问答:")
    print("-" * 40)
    result = chain.invoke("什么是 RAG?")
    print(result)

    # 流式调用
    async def stream_demo():
        print("\n流式 RAG 问答:")
        print("-" * 40)
        async for chunk in chain.astream("RAG 的核心步骤是什么?"):
            print(chunk, end="", flush=True)
        print()

    asyncio.run(stream_demo())
