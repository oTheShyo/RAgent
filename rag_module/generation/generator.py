"""RAG 流式生成 -- 基于检索结果的增强生成。

面试亮点: 展示 streaming + 引用溯源能力。

核心功能:
1. 流式输出: 使用 SSE (Server-Sent Events) 逐步返回生成内容
2. 引用溯源: 在生成内容中标注信息来源
3. 上下文感知: 检索结果作为上下文注入 prompt
"""
from __future__ import annotations

import logging
from typing import Generator, List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class RAGGenerator:
    """RAG 生成器 -- 基于检索结果的流式生成。

    使用方式:
        generator = RAGGenerator(llm_client)
        async for chunk in generator.generate_stream(
            query="什么是 RAG?",
            context_docs=retrieved_docs,
        ):
            print(chunk, end="")
    """

    def __init__(
        self,
        llm_client,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ):
        """
        Args:
            llm_client:   OpenAI 兼容的 LLM 客户端。
            model:        模型名称，默认使用客户端的模型。
            system_prompt: 自定义系统提示。
        """
        self.llm_client = llm_client
        self.model = model or getattr(llm_client, "model", "gpt-3.5-turbo")

        self.system_prompt = system_prompt or (
            "你是一个专业的知识问答助手。请根据提供的文档内容回答问题。"
            "如果文档内容不足以回答问题，请明确说明。"
            "回答时请引用具体的文档来源（标注 [来源 N]）。"
        )

    def build_prompt(
        self,
        query: str,
        context_docs: List[Document],
        max_context_length: int = 4000,
        extra_context: str = "",
    ) -> str:
        """构建 RAG prompt -- 将检索结果注入上下文。

        Args:
            query:              用户查询。
            context_docs:       检索到的相关文档。
            max_context_length: 上下文最大长度（字符数）。
            extra_context:      额外上下文（如知识图谱信息），注入到文档之后。

        Returns:
            构建好的 prompt 字符串。
        """
        # 构建文档上下文
        context_parts = []
        total_len = 0

        for i, doc in enumerate(context_docs, start=1):
            source = doc.metadata.get("source", f"文档{i}")
            content = doc.page_content

            # 控制上下文长度
            if total_len + len(content) > max_context_length:
                remaining = max_context_length - total_len
                if remaining > 100:
                    content = content[:remaining] + "..."
                else:
                    break

            context_parts.append(f"[来源 {i}] {source}\n{content}")
            total_len += len(content)

        context_text = "\n\n---\n\n".join(context_parts)
        if extra_context:
            context_text += "\n\n---\n\n" + extra_context

        prompt = f"""# 参考文档

{context_text}

---

# 用户问题

{query}

请基于以上参考文档回答问题。要求:
1. 如果文档中有相关信息，请准确引用，并标注来源编号，例如 [来源 1]
2. 如果文档信息不足以回答，请诚实说明
3. 回答要简洁、有条理"""
        return prompt

    def generate_stream(
        self,
        query: str,
        context_docs: List[Document],
        max_context_length: int = 4000,
        extra_context: str = "",
    ) -> Generator[str, None, None]:
        """流式生成 RAG 回答。

        Args:
            query:              用户查询。
            context_docs:       检索到的相关文档。
            max_context_length: 上下文最大长度。
            extra_context:      额外上下文（知识图谱等）。

        Yields:
            生成的文本片段。
        """
        user_prompt = self.build_prompt(query, context_docs, max_context_length, extra_context)

        try:
            stream = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                stream=True,
            )

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and getattr(delta, "content", None):
                    yield delta.content

        except Exception as e:
            logger.exception("流式生成失败: %s", e)
            yield "\n[生成错误: 服务暂时不可用，请稍后重试]"

    def generate(
        self,
        query: str,
        context_docs: List[Document],
        max_context_length: int = 4000,
        extra_context: str = "",
    ) -> str:
        """非流式生成 RAG 回答。

        Args:
            query:              用户查询。
            context_docs:       检索到的相关文档。
            max_context_length: 上下文最大长度。
            extra_context:      额外上下文（知识图谱等）。

        Returns:
            生成的回答文本。
        """
        user_prompt = self.build_prompt(query, context_docs, max_context_length, extra_context)

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
            )
            if response.choices:
                return response.choices[0].message.content or ""
            return "[生成失败: 模型未返回内容]"

        except Exception as e:
            logger.exception("生成失败: %s", e)
            return "生成过程中发生错误，请稍后重试"
