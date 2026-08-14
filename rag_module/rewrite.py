"""查询改写 (Query Rewriting) -- 优化用户查询以提升检索命中率。

面试亮点: RAG 系统中检索质量不高的常见原因之一是查询与文档的表达方式不匹配。

常见的查询改写策略:
1. 查询扩展: 为原始查询添加相关术语，增加召回
2. 查询分解: 将复杂查询拆分为多个简单子查询
3. HyDE: 先生成假设答案，用假设答案做检索
   (Hypothetical Document Embeddings)

使用场景:
- 用户查询过于简短或模糊时
- 用户查询包含专业术语时
- 需要多角度检索的复杂问题时
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)


class QueryRewriter:
    """查询改写器 -- 多种改写策略。

    使用方式:
        rewriter = QueryRewriter(llm_client)
        queries = rewriter.rewrite("向量数据库怎么选?")
    """

    def __init__(
        self,
        llm_client=None,
        method: str = "hyde",
        llm_model: Optional[str] = None,
    ):
        """
        Args:
            llm_client: LLM 客户端（用于 HyDE 和分解策略）。
            method:     默认改写策略。
            llm_model:  LLM 模型名（用于调用 LLM 客户端）。
        """
        self.llm_client = llm_client
        self.method = method
        self.llm_model = llm_model or os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")

    def rewrite(
        self,
        query: str,
        method: Optional[str] = None,
    ) -> str:
        """改写查询。

        Args:
            query:  原始查询。
            method: 改写策略，默认使用实例的 method。

        Returns:
            改写后的查询字符串。
        """
        method = method or self.method

        if method == "hyde":
            return self._hyde_rewrite(query)
        elif method == "expand":
            return self._expand_rewrite(query)
        elif method == "decompose":
            return self._decompose_rewrite(query)
        else:
            raise ValueError(
                f"不支持的改写策略: {method}。可选: hyde, expand, decompose"
            )

    def _hyde_rewrite(self, query: str) -> str:
        """HyDE (Hypothetical Document Embeddings) 策略。

        核心思想: 让 LLM 先根据查询生成一个假设答案
        （即使可能是虚构的），然后用这个假设答案做
        embedding 检索。假设答案的向量分布更接近真实文档。

        参考论文: "Precise Zero-Shot Dense Retrieval without Relevance Labels"
        """
        if self.llm_client is None:
            return query

        prompt = f"""请根据以下问题，写一段简短的假设性回答。
注意: 这个回答不需要完全准确，它的目的是帮助检索到相关文档。
请用一段话回答，2-3 句即可。

问题: {query}

假设性回答:"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            hypothetical_doc = response.choices[0].message.content.strip()
            return hypothetical_doc if hypothetical_doc else query
        except Exception as e:
            logger.warning("HyDE 改写失败，使用原始查询: %s", e)
            return query

    def _expand_rewrite(self, query: str) -> str:
        """查询扩展: 为原始查询添加关键词。

        适合: 原始查询过于简短，需要扩展搜索范围。
        """
        if self.llm_client is None:
            return query

        prompt = f"""请为以下查询生成 3-5 个相关的搜索关键词或同义表达，
用空格分隔。不要添加解释，只返回关键词。

查询: {query}

关键词:"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100,
            )
            keywords = response.choices[0].message.content.strip()
            return f"{query} {keywords}" if keywords else query
        except Exception as e:
            logger.warning("查询扩展失败，使用原始查询: %s", e)
            return query

    def _decompose_rewrite(self, query: str) -> str:
        """查询分解: 将复杂查询拆为多个简单子查询。

        适合: 复杂多面问题，单次检索难以覆盖。
        """
        if self.llm_client is None:
            return query

        prompt = f"""将以下复杂问题分解为 2-3 个简单的子问题，
每行一个，用于独立检索。只返回子问题列表。

问题: {query}

子问题:"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            sub_queries = response.choices[0].message.content.strip()
            # 返回原始查询 + 子问题的拼接
            return f"{query}\n{sub_queries}" if sub_queries else query
        except Exception as e:
            logger.warning("查询分解失败，使用原始查询: %s", e)
            return query
