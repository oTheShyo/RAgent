"""Unit tests for the hand-written BM25 retriever.

Covers: tokenization, indexing, scoring, incremental add, edge cases.
"""
import pytest

from rag_module.retrieval.bm25 import BM25Retriever


class TestTokenize:
    def test_english_split(self):
        bm = BM25Retriever()
        tokens = bm._tokenize("machine learning models")
        assert "machine" in tokens
        assert "learning" in tokens
        assert "models" in tokens

    def test_chinese_unigram_and_bigram(self):
        bm = BM25Retriever()
        tokens = bm._tokenize("向量检索")
        assert "向" in tokens
        assert "量" in tokens
        assert "检" in tokens
        assert "索" in tokens
        assert "向量" in tokens
        assert "检索" in tokens

    def test_mixed_cn_en(self):
        bm = BM25Retriever()
        tokens = bm._tokenize("RAG 检索增强生成")
        assert "rag" in tokens
        assert "检索" in tokens

    def test_empty_string(self):
        bm = BM25Retriever()
        assert bm._tokenize("") == []

    def test_punctuation_only(self):
        bm = BM25Retriever()
        assert bm._tokenize("!!!") == []


class TestIndex:
    def test_index_sets_num_docs(self):
        bm = BM25Retriever()
        bm.index(["doc one", "doc two", "doc three"])
        assert bm._num_docs == 3
        assert bm._indexed is True

    def test_avgdl_computed(self):
        bm = BM25Retriever()
        bm.index(["ab", "cdef"])
        assert bm._avgdl > 0

    def test_inverted_index_built(self):
        bm = BM25Retriever()
        bm.index(["apple banana", "banana cherry"])
        assert "banana" in bm._inverted_index
        assert 0 in bm._inverted_index["banana"]
        assert 1 in bm._inverted_index["banana"]
        assert bm._doc_freq["banana"] == 2

    def test_empty_corpus(self):
        bm = BM25Retriever()
        bm.index([])
        assert bm._num_docs == 0
        assert bm._avgdl == 0.0


class TestAddDocuments:
    def test_incremental_add_extends_corpus(self):
        bm = BM25Retriever()
        bm.index(["alpha"])
        bm.add_documents(["beta", "gamma"])
        assert bm._num_docs == 3

    def test_incremental_add_updates_index(self):
        bm = BM25Retriever()
        bm.index(["alpha"])
        bm.add_documents(["alpha beta"])
        assert bm._doc_freq["alpha"] == 2
        assert bm._inverted_index["alpha"][1] == 1


class TestSearch:
    def test_exact_keyword_match(self):
        bm = BM25Retriever()
        bm.index([
            "The quick brown fox jumps over the lazy dog",
            "A completely unrelated document about cooking",
            "Machine learning for text classification",
        ])
        results = bm.search("quick fox", top_k=2)
        assert len(results) > 0
        assert results[0][0] == 0

    def test_chinese_keyword(self):
        bm = BM25Retriever()
        bm.index([
            "向量数据库是 RAG 的核心组件",
            "传统关系数据库用于事务处理",
            "搜索引擎使用倒排索引",
        ])
        results = bm.search("向量数据库", top_k=3)
        assert len(results) > 0
        assert results[0][0] == 0

    def test_no_match_returns_empty(self):
        bm = BM25Retriever()
        bm.index(["document about cats", "document about dogs"])
        results = bm.search("quantum physics", top_k=5)
        assert results == []

    def test_results_sorted_by_score(self):
        bm = BM25Retriever()
        bm.index([
            "rare unique term alpha",
            "common term common term common",
            "common term rare unique",
        ])
        results = bm.search("rare unique", top_k=3)
        scores = [r[2] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limit(self):
        bm = BM25Retriever()
        bm.index(["alpha", "alpha", "alpha", "alpha"])
        results = bm.search("alpha", top_k=2)
        assert len(results) == 2

    def test_search_before_index_raises(self):
        bm = BM25Retriever()
        with pytest.raises(RuntimeError, match="索引尚未构建"):
            bm.search("test", top_k=1)


class TestGetAllScores:
    def test_returns_all_docs(self):
        bm = BM25Retriever()
        bm.index(["doc one", "doc two", "doc three"])
        scores = bm.get_all_scores("one")
        assert len(scores) == 3
        assert scores[0][2] > scores[1][2]
        assert scores[0][2] > scores[2][2]

    def test_query_no_overlap_all_zero(self):
        bm = BM25Retriever()
        bm.index(["alpha", "beta"])
        scores = bm.get_all_scores("gamma")
        assert all(s[2] == 0.0 for s in scores)


class TestIDF:
    def test_idf_positive_for_existing_term(self):
        bm = BM25Retriever()
        bm.index(["term one", "term two", "other"])
        idf = bm._idf("term")
        assert idf > 0

    def test_idf_zero_for_missing_term(self):
        bm = BM25Retriever()
        bm.index(["alpha"])
        assert bm._idf("nonexistent") == 0.0

    def test_rare_term_higher_idf(self):
        bm = BM25Retriever()
        bm.index([
            "common common common rare",
            "common common common other",
            "common common common other",
        ])
        idf_rare = bm._idf("rare")
        idf_common = bm._idf("common")
        assert idf_rare > idf_common
