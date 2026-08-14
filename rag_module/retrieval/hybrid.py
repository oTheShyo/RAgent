"""混合检索 -- 融合向量检索和 BM25 关键词检索的结果。

面试亮点: 手写 RRF (Reciprocal Rank Fusion) 融合算法。

背景:
- 向量检索擅长语义匹配，但可能遗漏精确关键词匹配
- BM25 擅长关键词匹配，但无法理解语义相近的表达
- 混合检索结合两者优势，通常能显著提升召回率

融合策略:
1. RRF (Reciprocal Rank Fusion) -- 基于排名的融合，无需分数归一化
2. 加权分数融合 -- 需要分数归一化，但更灵活

为什么手写而不是用 LangChain 的 EnsembleRetriever:
- 展示对融合算法的理解
- LangChain 的封装隐藏了 RRF 的核心思想
- 手写实现更灵活，可以调整融合参数
"""
from __future__ import annotations

from typing import List, Tuple

from langchain_core.documents import Document


class HybridRetriever:
    """混合检索器 -- 融合向量检索和 BM25 结果。

    使用方式:
        hybrid = HybridRetriever(vector_store, bm25_retriever)
        results = hybrid.search("什么是 RAG?", top_k=5)
    """

    def __init__(
        self,
        vector_store,     # VectorStoreWrapper
        bm25_retriever,   # BM25Retriever
        fusion_method: str = "rrf",
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ):
        """
        Args:
            vector_store:   向量存储实例。
            bm25_retriever: BM25 检索器实例。
            fusion_method:  融合方法 'rrf' / 'weighted'。
            vector_weight:  加权融合中向量检索的权重。
            bm25_weight:    加权融合中 BM25 的权重。
            rrf_k:          RRF 算法的平滑参数。
        """
        self.vector_store = vector_store
        self.bm25 = bm25_retriever
        self.fusion_method = fusion_method
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Document]:
        """混合检索。

        流程:
        1. 分别执行向量检索和 BM25 检索
        2. 根据融合策略合并结果
        3. 返回 top_k 结果

        Args:
            query:  查询文本。
            top_k:  返回的文档数量。

        Returns:
            融合后的 Document 列表。
        """
        # 1. 向量检索: 获取更多候选 (candidate_k >> top_k)
        candidate_k = max(top_k * 3, 20)
        vector_results = self.vector_store.search(query, top_k=candidate_k)

        # 2. BM25 检索
        # 提取文档文本用于 BM25 索引
        doc_texts = [doc.page_content for doc in vector_results]
        doc_ids = list(range(len(doc_texts)))

        if self.fusion_method == "rrf":
            return self._rrf_fusion(query, vector_results, candidate_k)
        elif self.fusion_method == "weighted":
            return self._weighted_fusion(
                query, vector_results, candidate_k, top_k
            )
        else:
            raise ValueError(
                f"不支持的融合方法: {self.fusion_method}"
            )

    def _rrf_fusion(
        self,
        query: str,
        vector_results: List[Document],
        candidate_k: int,
    ) -> List[Document]:
        """RRF (Reciprocal Rank Fusion) 融合。

        核心公式:
            RRF_score(d) = SUM( 1 / (k + rank_i(d)) )
        其中 rank_i(d) 是文档 d 在第 i 个检索器中的排名。

        优点:
        - 不需要分数归一化
        - 对异常分数鲁棒
        - 超参数少（仅 k）

        Args:
            query:          查询文本。
            vector_results: 向量检索结果。
            candidate_k:    候选数量。

        Returns:
            融合后的 Document 列表。
        """
        # 构建文档到向量检索排名的映射
        doc_to_rank: dict[str, int] = {}
        for rank, doc in enumerate(vector_results, start=1):
            doc_to_rank[doc.page_content] = rank

        # BM25 检索: 对全部语料打分并排名（按 doc_id 归属，而非向量结果位置）
        bm25_all = self.bm25.get_all_scores(query)
        bm25_ranked = sorted(bm25_all, key=lambda x: x[2], reverse=True)

        doc_to_bm25_rank: dict[str, int] = {}
        for rank, (_, doc_text, _) in enumerate(bm25_ranked, start=1):
            doc_to_bm25_rank[doc_text] = rank

        # RRF 融合
        rrf_scores: dict[str, float] = {}
        for doc_text in doc_to_rank:
            vec_rank = doc_to_rank.get(doc_text, candidate_k + 1)
            bm25_rank = doc_to_bm25_rank.get(doc_text, candidate_k + 1)

            rrf_scores[doc_text] = (
                1.0 / (self.rrf_k + vec_rank)
                + 1.0 / (self.rrf_k + bm25_rank)
            )

        # 按 RRF 分数排序
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # 构建结果
        text_to_doc = {doc.page_content: doc for doc in vector_results}
        results = []
        for doc_text, _ in ranked:
            if doc_text in text_to_doc:
                results.append(text_to_doc[doc_text])

        return results

    def _weighted_fusion(
        self,
        query: str,
        vector_results: List[Document],
        candidate_k: int,
        top_k: int,
    ) -> List[Document]:
        """加权分数融合 -- 需要分数归一化。

        步骤:
        1. 获取向量检索分数
        2. 获取 BM25 分数
        3. 分别做 min-max 归一化
        4. 加权求和
        """
        doc_texts = [doc.page_content for doc in vector_results]

        # 获取向量检索分数 (带分数的检索)
        vec_with_scores = self.vector_store.search_with_scores(
            query, top_k=candidate_k
        )
        doc_to_vec_score: dict[str, float] = {
            doc.page_content: score for doc, score in vec_with_scores
        }

        # 获取 BM25 分数（按 doc_id 归属，而非向量结果位置）
        bm25_all = self.bm25.get_all_scores(query)
        doc_to_bm25_score: dict[str, float] = {
            doc_text: score for _, doc_text, score in bm25_all
        }

        # Min-max 归一化
        vec_scores = [doc_to_vec_score.get(t, 0.0) for t in doc_texts]
        bm25_scores_list = [doc_to_bm25_score.get(t, 0.0) for t in doc_texts]

        vec_norm = self._minmax_normalize(vec_scores)
        bm25_norm = self._minmax_normalize(bm25_scores_list)

        # 加权求和
        fused: List[Tuple[Document, float]] = []
        for i, doc in enumerate(vector_results):
            score = (
                self.vector_weight * vec_norm[i]
                + self.bm25_weight * bm25_norm[i]
            )
            fused.append((doc, score))

        # 排序
        fused.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in fused[:top_k]]

    @staticmethod
    def _minmax_normalize(scores: List[float]) -> List[float]:
        """Min-max 归一化到 [0, 1] 区间。"""
        if not scores:
            return []

        min_val = min(scores)
        max_val = max(scores)

        if max_val == min_val:
            return [0.0] * len(scores)

        return [(s - min_val) / (max_val - min_val) for s in scores]
