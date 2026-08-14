"""Unit tests for retrieval evaluation metrics.

Covers: Hit Rate, MRR, NDCG, Precision@k, Recall@k, evaluate_all.
"""
import pytest

from rag_module.evaluation.metrics import (
    hit_rate, mrr, ndcg, precision_at_k, recall_at_k, evaluate_all,
)


class TestHitRate:
    def test_all_hit(self):
        retrieved = [["d1", "d2"], ["d3", "d4"]]
        relevant = [["d1"], ["d4"]]
        assert hit_rate(retrieved, relevant) == 1.0

    def test_partial_hit(self):
        retrieved = [["d1", "d2"], ["d5", "d6"]]
        relevant = [["d1"], ["d4"]]
        assert hit_rate(retrieved, relevant) == 0.5

    def test_no_hit(self):
        retrieved = [["d5"], ["d6"]]
        relevant = [["d1"], ["d2"]]
        assert hit_rate(retrieved, relevant) == 0.0

    def test_hit_rate_at_k(self):
        retrieved = [["d1", "d2", "d3"]]
        relevant = [["d3"]]
        # Without k restriction, d3 is found
        assert hit_rate(retrieved, relevant) == 1.0
        # With k=2, only d1 and d2 are considered -> miss
        assert hit_rate(retrieved, relevant, k=2) == 0.0

    def test_empty(self):
        assert hit_rate([], []) == 0.0


class TestMRR:
    def test_first_position(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d1"]]
        assert mrr(retrieved, relevant) == 1.0

    def test_second_position(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d2"]]
        assert mrr(retrieved, relevant) == 0.5

    def test_third_position(self):
        retrieved = [["d1", "d2", "d3"]]
        relevant = [["d3"]]
        assert abs(mrr(retrieved, relevant) - 1/3) < 1e-6

    def test_no_relevant_found(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d5"]]
        assert mrr(retrieved, relevant) == 0.0

    def test_mrr_average(self):
        retrieved = [["d1"], ["d1", "d2"]]
        relevant = [["d1"], ["d2"]]
        # 1.0 + 0.5 = 1.5 / 2 = 0.75
        assert mrr(retrieved, relevant) == 0.75

    def test_mrr_at_k(self):
        retrieved = [["d1", "d2", "d3"]]
        relevant = [["d3"]]
        assert mrr(retrieved, relevant, k=2) == 0.0
        assert mrr(retrieved, relevant, k=3) == pytest.approx(1/3)

    def test_empty(self):
        assert mrr([], []) == 0.0


class TestNDCG:
    def test_perfect_ranking(self):
        retrieved = [["d1", "d2"]]
        relevance = [{"d1": 3, "d2": 2}]
        assert ndcg(retrieved, relevance) == 1.0

    def test_imperfect_ranking(self):
        retrieved = [["d2", "d1"]]
        relevance = [{"d1": 3, "d2": 2}]
        # d2 (rel=2) at rank 1, d1 (rel=3) at rank 2
        # DCG = (2^2-1)/log2(2) + (2^3-1)/log2(3) = 3 + 7/1.585
        # IDCG = (2^3-1)/log2(2) + (2^2-1)/log2(3) = 7 + 3/1.585
        result = ndcg(retrieved, relevance)
        assert 0.0 < result < 1.0

    def test_no_relevant(self):
        retrieved = [["d1", "d2"]]
        relevance = [{"d3": 3}]
        assert ndcg(retrieved, relevance) == 0.0

    def test_ndcg_at_k(self):
        retrieved = [["d1", "d2", "d3"]]
        relevance = [{"d3": 3}]
        # With k=2, d3 is not in top-2 -> DCG=0
        assert ndcg(retrieved, relevance, k=2) == 0.0
        # With k=3, d3 at rank 3
        result = ndcg(retrieved, relevance, k=3)
        assert result > 0.0

    def test_empty(self):
        assert ndcg([], []) == 0.0


class TestPrecisionAtK:
    def test_half_relevant(self):
        retrieved = [["d1", "d2", "d3", "d4"]]
        relevant = [["d1", "d3"]]
        assert precision_at_k(retrieved, relevant, k=4) == 0.5

    def test_all_relevant(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d1", "d2"]]
        assert precision_at_k(retrieved, relevant, k=2) == 1.0

    def test_none_relevant(self):
        retrieved = [["d5", "d6"]]
        relevant = [["d1", "d2"]]
        assert precision_at_k(retrieved, relevant, k=2) == 0.0

    def test_empty_retrieved(self):
        retrieved = [[]]
        relevant = [["d1"]]
        assert precision_at_k(retrieved, relevant, k=3) == 0.0

    def test_multiple_queries(self):
        retrieved = [["d1", "d2"], ["d3", "d4"]]
        relevant = [["d1"], ["d5"]]
        # Query 1: 1/2 = 0.5, Query 2: 0/2 = 0.0 -> avg 0.25
        assert precision_at_k(retrieved, relevant, k=2) == 0.25


class TestRecallAtK:
    def test_full_recall(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d1", "d2"]]
        assert recall_at_k(retrieved, relevant, k=2) == 1.0

    def test_partial_recall(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d1", "d2", "d3"]]
        assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(2/3)

    def test_no_recall(self):
        retrieved = [["d5", "d6"]]
        relevant = [["d1", "d2"]]
        assert recall_at_k(retrieved, relevant, k=2) == 0.0

    def test_empty_relevant(self):
        retrieved = [["d1"]]
        relevant = [[]]
        assert recall_at_k(retrieved, relevant, k=1) == 0.0


class TestEvaluateAll:
    def test_returns_all_metrics(self):
        retrieved = [["d1", "d2", "d3"]]
        relevant = [["d1", "d2"]]
        relevance_scores = [{"d1": 3, "d2": 2, "d3": 0}]

        results = evaluate_all(
            retrieved_ids=retrieved,
            relevant_ids=relevant,
            relevance_scores=relevance_scores,
            k_values=[1, 3],
        )

        assert "hit_rate" in results
        assert "mrr" in results
        assert "precision" in results
        assert "recall" in results
        assert "ndcg" in results
        assert 1 in results["hit_rate"]
        assert 3 in results["hit_rate"]

    def test_without_relevance_scores(self):
        retrieved = [["d1", "d2"]]
        relevant = [["d1"]]

        results = evaluate_all(
            retrieved_ids=retrieved,
            relevant_ids=relevant,
            k_values=[1, 2],
        )

        assert "ndcg" not in results
        assert "hit_rate" in results
        assert "mrr" in results
        assert "precision" in results
        assert "recall" in results

    def test_hit_rate_values_correct(self):
        retrieved = [["d1", "d2"], ["d3", "d4"]]
        relevant = [["d1"], ["d5"]]

        results = evaluate_all(
            retrieved_ids=retrieved,
            relevant_ids=relevant,
            k_values=[1, 2],
        )

        # k=1: q1 hits (d1), q2 misses -> 0.5
        assert results["hit_rate"][1] == 0.5
        # k=2: q1 hits, q2 misses -> 0.5
        assert results["hit_rate"][2] == 0.5
