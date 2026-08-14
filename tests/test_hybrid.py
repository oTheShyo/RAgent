"""Unit tests for RRF fusion and weighted fusion in HybridRetriever.

Uses a mock vector store and real BM25Retriever to test fusion logic
in isolation, without embedding API calls.
"""
import pytest
from langchain_core.documents import Document

from rag_module.retrieval.bm25 import BM25Retriever
from rag_module.retrieval.hybrid import HybridRetriever


class MockVectorStore:
    """Minimal mock vector store for testing fusion logic."""

    def __init__(self, docs: list[Document]):
        self._docs = docs

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        return self._docs[:top_k]

    def search_with_scores(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        n = min(top_k, len(self._docs))
        return [(self._docs[i], 1.0 - i * 0.1) for i in range(n)]


def _make_docs(texts: list[str]) -> list[Document]:
    return [Document(page_content=t, metadata={"source": f"doc_{i}"}) for i, t in enumerate(texts)]


class TestRRFFusion:
    def test_retrieves_from_both_sources(self):
        """RRF should combine vector + BM25 rankings."""
        docs = _make_docs([
            "machine learning is powerful",
            "deep learning for vision",
            "cooking recipes for beginners",
            "learning machine basics",
        ])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(vector_store=vs, bm25_retriever=bm25, fusion_method="rrf")
        results = hybrid.search("machine learning", top_k=4)

        # Should return docs, not empty
        assert len(results) > 0
        # Docs containing "machine learning" should rank higher than cooking
        contents = [d.page_content for d in results]
        assert "cooking recipes for beginners" not in contents[:2]

    def test_rrf_top_ranked_is_relevant(self):
        docs = _make_docs([
            "向量检索是 RAG 的核心",
            "关系数据库事务处理",
            "向量数据库 Chroma",
            "搜索引擎倒排索引",
        ])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(vector_store=vs, bm25_retriever=bm25, fusion_method="rrf")
        results = hybrid.search("向量检索", top_k=4)

        assert len(results) > 0
        assert "向量检索" in results[0].page_content

    def test_rrf_empty_query(self):
        docs = _make_docs(["alpha", "beta"])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(vector_store=vs, bm25_retriever=bm25, fusion_method="rrf")
        results = hybrid.search("", top_k=5)
        # Should not crash; may return results from vector store or empty
        assert isinstance(results, list)

    def test_rrf_doc_in_both_sources_ranks_higher(self):
        """A doc that appears high in BOTH vector and BM25 should rank higher than one in only one."""
        docs = _make_docs([
            "BM25 vector search combined",       # relevant to both
            "only vector related content",       # only vector
            "only BM25 keyword match",           # only BM25
        ])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(vector_store=vs, bm25_retriever=bm25, fusion_method="rrf")
        results = hybrid.search("BM25 vector search", top_k=3)

        assert results[0].page_content == "BM25 vector search combined"


class TestWeightedFusion:
    def test_weighted_returns_docs(self):
        docs = _make_docs([
            "machine learning models",
            "deep neural networks",
            "cooking food recipes",
        ])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(
            vector_store=vs, bm25_retriever=bm25,
            fusion_method="weighted",
            vector_weight=0.6, bm25_weight=0.4,
        )
        results = hybrid.search("machine learning", top_k=3)

        assert len(results) > 0
        assert "machine learning models" in [d.page_content for d in results]

    def test_weighted_top_k_limit(self):
        docs = _make_docs([f"doc content {i}" for i in range(10)])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(
            vector_store=vs, bm25_retriever=bm25,
            fusion_method="weighted",
        )
        results = hybrid.search("doc content", top_k=3)
        assert len(results) <= 3


class TestMinmaxNormalize:
    def test_normalize_range(self):
        scores = [0.0, 0.5, 1.0]
        norm = HybridRetriever._minmax_normalize(scores)
        assert norm[0] == 0.0
        assert norm[2] == 1.0
        assert abs(norm[1] - 0.5) < 1e-6

    def test_normalize_all_equal(self):
        scores = [3.0, 3.0, 3.0]
        norm = HybridRetriever._minmax_normalize(scores)
        assert norm == [0.0, 0.0, 0.0]

    def test_normalize_empty(self):
        assert HybridRetriever._minmax_normalize([]) == []


class TestInvalidFusion:
    def test_invalid_method_raises(self):
        docs = _make_docs(["alpha"])
        bm25 = BM25Retriever()
        bm25.index([d.page_content for d in docs])
        vs = MockVectorStore(docs)

        hybrid = HybridRetriever(
            vector_store=vs, bm25_retriever=bm25,
            fusion_method="nonexistent",
        )
        with pytest.raises(ValueError, match="不支持的融合方法"):
            hybrid.search("test", top_k=1)
