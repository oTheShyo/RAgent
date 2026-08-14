"""Advanced Retrieval Patterns -- 面试核心模块。

借鉴 Dify 和 Langchain-Chatchat 的检索架构，实现三种高级检索模式：

1. ParentDocumentRetriever
   - 小 chunk 检索（高精度相似度匹配）
   - 大 chunk 返回（完整上下文给 LLM）
   - 解决 "chunk 太小丢失上下文，chunk 太大稀释语义" 的矛盾

2. SelfQueryingRetriever
   - LLM 自动将自然语言查询转为结构化过滤条件
   - 例如："2024 年的技术文档" → query="技术文档" filter={"year": 2024}
   - 展示 metadata-aware retrieval 的理解

3. MultiQueryRetriever
   - 一个用户问题 → LLM 生成多个检索查询
   - 多角度检索 + 结果去重合并
   - 解决 "用户表达方式与文档不匹配" 的问题

面试话术：
"参考了 Dify 的多路召回架构和 LangChain 的高级检索模式，
实现了 Parent Document、Self-Query、Multi-Query 三种策略。
这些不是简单的 API 调用，而是理解每种模式的适用场景和优化方向。"
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


# ====================================================================
# 1. Parent Document Retriever
# ====================================================================

class ParentDocumentRetriever:
    """父文档检索器 -- 小 chunk 检索，大 chunk 返回。

    核心思想：
    检索时用细粒度的小 chunk（embedding 更精确），
    但返回给 LLM 时用包含该 chunk 的父文档（上下文更完整）。

    面试要点：
    "这是 RAG 中处理 chunk-size trade-off 的经典方案。
    小 chunk 保证了检索精度，父文档保证了生成质量。
    RAGFlow 的 visual chunking 也是类似的思路——保持上下文完整性。"

    使用方式：
        parent_retriever = ParentDocumentRetriever(
            vector_store=store,
            parent_docs=original_docs,
            child_chunk_size=200,
        )
        results = parent_retriever.get_relevant_documents("查询")
    """

    def __init__(
        self,
        vector_store,       # VectorStoreWrapper
        parent_docs: List[Document],
        child_chunk_size: int = 200,
        top_k: int = 5,
    ):
        self.vector_store = vector_store
        self.parent_docs = parent_docs
        self.child_chunk_size = child_chunk_size
        self.top_k = top_k

        # 构建 child 内容前缀 → parent_doc 的映射
        self._child_parent_map: dict[str, Document] = {}
        self._build_mapping()

    def _build_mapping(self):
        """为每个 child chunk 建立到父文档的映射。

        策略：将父文档切分为 child_size 的小块，
        每个小块关联回父文档。检索阶段匹配到小块后，
        返回对应的完整父文档。
        """
        for parent in self.parent_docs:
            content = parent.page_content
            # 简单按 child_chunk_size 切分
            for i in range(0, len(content), self.child_chunk_size):
                child_text = content[i:i + self.child_chunk_size]
                self._child_parent_map[child_text] = parent

    def get_relevant_documents(self, query: str) -> List[Document]:
        """检索并返回父文档（去重）。"""
        # 1. 在 child chunks 中检索
        candidates = self.vector_store.search(query, top_k=self.top_k * 2)

        # 2. 找到对应的父文档（去重）
        seen_ids: set[int] = set()
        parents: List[Document] = []

        for doc in candidates:
            # 精确匹配 child 块；否则退化为内容前缀匹配
            parent = self._child_parent_map.get(doc.page_content)
            if parent is None:
                for child_text, p in self._child_parent_map.items():
                    if doc.page_content[:100] in p.page_content:
                        parent = p
                        break
            if parent is not None:
                parent_id = id(parent)
                if parent_id not in seen_ids:
                    seen_ids.add(parent_id)
                    parents.append(parent)

            if len(parents) >= self.top_k:
                break

        # 如果没有匹配到父文档，返回原始检索结果
        return parents[:self.top_k] if parents else candidates[:self.top_k]


# ====================================================================
# 2. Self-Querying Retriever
# ====================================================================

SELF_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询分析器。根据用户的问题，提取：
1. 核心语义查询（semantic_query）：用户真正想搜索的内容
2. 元数据过滤条件（filter）：从问题中提取的结构化约束

支持的过滤字段：
- source: 文档来源文件名
- date: 文档日期 (格式: YYYY-MM-DD)
- file_type: 文件类型 (pdf, txt, md, docx)

输出 JSON 格式：
{{"semantic_query": "核心查询内容", "filter": {{"field": "value"}}}}

如果没有可提取的过滤条件，filter 为空对象 {{}}。
只返回 JSON，不要其他内容。"""),
    ("human", "{question}"),
])


class SelfQueryingRetriever:
    """自查询检索器 -- LLM 自动提取查询语义和过滤条件。

    核心思想：
    用户说 "2024 年写的那篇关于 RAG 的 PDF"，
    LLM 提取出 semantic_query="RAG" + filter={"date": "2024", "file_type": "pdf"}，
    然后分别做语义检索和元数据过滤。

    面试要点：
    "这展示了 metadata-aware retrieval 的概念：
    不是所有信息都适合做 embedding，结构化约束（时间、类型、作者）
    应该用精确过滤而不是语义检索。"
    """

    def __init__(
        self,
        vector_store,       # VectorStoreWrapper
        llm_model: Optional[str] = None,
    ):
        self.vector_store = vector_store

        if llm_model is None:
            llm_model = os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")

        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Document]:
        """自查询检索。"""
        # 1. 让 LLM 分析查询，提取语义内容和过滤条件
        try:
            import json
            chain = SELF_QUERY_PROMPT | self.llm | StrOutputParser()
            result_str = chain.invoke({"question": query})
            # 提取 JSON（可能被 markdown 代码块包裹）
            if "```" in result_str:
                result_str = result_str.split("```")[1]
                if result_str.startswith("json"):
                    result_str = result_str[4:]
            parsed = json.loads(result_str.strip())
            semantic_query = parsed.get("semantic_query", query)
            metadata_filter = parsed.get("filter", {}) or {}
        except Exception as e:
            logger.warning("Self-query parsing failed, using original query: %s", e)
            semantic_query = query
            metadata_filter = {}

        # 2. 用语义查询 + 元数据过滤做检索
        if metadata_filter:
            # 有过滤条件时，先用过滤缩小候选集再语义匹配
            docs = self.vector_store.search(
                semantic_query,
                top_k=top_k * 3,
                filter=metadata_filter,
            )
        else:
            docs = self.vector_store.search(semantic_query, top_k=top_k)

        return docs[:top_k]

    async def aget_relevant_documents(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Document]:
        return self.get_relevant_documents(query, top_k)


# ====================================================================
# 3. Multi-Query Retriever
# ====================================================================

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询扩展助手。用户会提出一个问题，
你的任务是从不同角度生成 3-5 个相关的检索查询，
以帮助覆盖用户可能关心的各个方面。

规则：
- 每个查询应该从不同角度或使用不同措辞
- 包含同义词和相关术语
- 每行一个查询，不要编号
- 保留原始问题的核心意图
- 查询用中文"""),
    ("human", "{question}"),
])


class MultiQueryRetriever:
    """多查询检索器 -- 一个问题生成多个检索查询。

    核心思想：
    用户的表达方式可能与文档不完全匹配。
    让 LLM 生成多个措辞不同但语义相近的查询，
    从多个角度检索，合并去重后返回。

    面试要点：
    "这是 query expansion 的 LLM 实现。
    传统方法用同义词词典或 WordNet 扩展，
    LLM 可以生成更自然的变体，包括换一种问法、用专业术语、
    或者从不同维度切入同一个问题。"
    """

    def __init__(
        self,
        vector_store,       # VectorStoreWrapper
        llm_model: Optional[str] = None,
        num_queries: int = 4,
    ):
        self.vector_store = vector_store
        self.num_queries = num_queries

        if llm_model is None:
            llm_model = os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")

        self.llm = ChatOpenAI(
            model=llm_model,
            temperature=0.5,  # 需要一些创造性来生成不同的查询
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )

    def _generate_queries(self, question: str) -> List[str]:
        """让 LLM 生成多个检索查询。"""
        try:
            chain = MULTI_QUERY_PROMPT | self.llm | StrOutputParser()
            result = chain.invoke({"question": question})

            # 解析每行作为一个查询
            queries = []
            for line in result.strip().split("\n"):
                line = line.strip()
                # 移除可能的编号前缀
                if line and not line.startswith("#"):
                    # 移除 "1. " "1) " "- " 等前缀
                    import re
                    line = re.sub(r'^[\d]+[\.\)、]\s*', '', line).strip()
                    line = re.sub(r'^[-*]\s*', '', line).strip()
                    if line and len(line) > 2:
                        queries.append(line)

            # 确保有足够数量的查询
            queries = queries[:self.num_queries]
            if not queries:
                queries = [question]

            return queries
        except Exception as e:
            logger.warning("Multi-query generation failed, using original question: %s", e)
            return [question]

    def get_relevant_documents(
        self,
        question: str,
        top_k: int = 5,
    ) -> List[Document]:
        """多查询检索 + 去重合并。

        流程：
        1. LLM 生成 N 个变体查询
        2. 对每个查询分别检索
        3. 使用 RRF 融合多路结果
        4. 返回 top_k 去重结果
        """
        # 1. 生成多个查询
        queries = self._generate_queries(question)
        # 总是包含原始查询
        if question not in queries:
            queries.insert(0, question)

        # 2. 多路检索
        all_results: dict[str, tuple[Document, float]] = {}

        for q in queries:
            # 获取带分数的结果
            try:
                scored = self.vector_store.search_with_scores(
                    q, top_k=top_k,
                )
            except Exception as e:
                logger.warning("Multi-query search failed for query %r: %s", q, e)
                continue

            for doc, score in scored:
                doc_key = doc.page_content[:200]  # 用内容前缀做去重 key
                if doc_key not in all_results or score > all_results[doc_key][1]:
                    all_results[doc_key] = (doc, score)

        # 3. 按分数排序
        ranked = sorted(
            all_results.values(),
            key=lambda x: x[1],
            reverse=True,
        )

        return [doc for doc, _ in ranked[:top_k]]

    async def aget_relevant_documents(
        self,
        question: str,
        top_k: int = 5,
    ) -> List[Document]:
        return self.get_relevant_documents(question, top_k)


# ====================================================================
# Factory
# ====================================================================

def create_advanced_retriever(
    method: str,
    vector_store,       # VectorStoreWrapper
    **kwargs,
):
    """工厂函数：创建高级检索器。

    Args:
        method:        'parent_document' / 'self_query' / 'multi_query'
        vector_store:  VectorStoreWrapper 实例
        **kwargs:      传递给具体检索器的参数

    Returns:
        检索器实例。
    """
    if method == "parent_document":
        return ParentDocumentRetriever(
            vector_store=vector_store,
            parent_docs=kwargs.pop("parent_docs", []),
            **kwargs,
        )
    elif method == "self_query":
        return SelfQueryingRetriever(
            vector_store=vector_store,
            **kwargs,
        )
    elif method == "multi_query":
        return MultiQueryRetriever(
            vector_store=vector_store,
            **kwargs,
        )
    else:
        raise ValueError(
            f"不支持的检索方法: {method}。"
            f"可选: parent_document, self_query, multi_query"
        )
