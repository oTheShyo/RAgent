"""RAG 检索质量评估 -- Hit Rate, MRR, NDCG 等指标。

面试亮点: 展示你不仅会搭 RAG，还会衡量 RAG 的质量。

核心指标:
1. Hit Rate (命中率)
   -- top_k 结果中是否包含正确答案
   -- 最直观的指标，适合聊天场景

2. MRR (Mean Reciprocal Rank)
   -- 正确答案在结果中的排名倒数均值
   -- 关注第一个正确答案的位置

3. NDCG (Normalized Discounted Cumulative Gain)
   -- 考虑排名位置和相关性等级
   -- 适合有多级相关性的场景

4. Precision@k / Recall@k
   -- 精确率和召回率
   -- 经典信息检索指标
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional


def hit_rate(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
    k: Optional[int] = None,
) -> float:
    """计算 Hit Rate@k。

    Hit Rate = 在 top_k 结果中至少命中一个相关文档的查询比例。

    Args:
        retrieved_ids: 每个查询检索到的文档 ID 列表。
        relevant_ids:  每个查询的相关文档 ID 列表。
        k:             只考虑 top_k 结果。

    Returns:
        Hit Rate 值 [0, 1]。
    """
    hits = 0
    total = len(retrieved_ids)

    if total == 0:
        return 0.0

    for i, retrieved in enumerate(retrieved_ids):
        relevant_set = set(relevant_ids[i])
        top = retrieved[:k] if k else retrieved

        if any(doc_id in relevant_set for doc_id in top):
            hits += 1

    return hits / total


def mrr(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
    k: Optional[int] = None,
) -> float:
    """计算 Mean Reciprocal Rank@k。

    MRR = (1/N) * SUM(1 / rank_i)
    其中 rank_i 是第 i 个查询的第一个相关文档的排名。

    Args:
        retrieved_ids: 每个查询检索到的文档 ID 列表。
        relevant_ids:  每个查询的相关文档 ID 列表。
        k:             只考虑 top_k 结果。

    Returns:
        MRR 值 [0, 1]。
    """
    total = len(retrieved_ids)
    if total == 0:
        return 0.0

    rr_sum = 0.0

    for i, retrieved in enumerate(retrieved_ids):
        relevant_set = set(relevant_ids[i])
        top = retrieved[:k] if k else retrieved

        for rank, doc_id in enumerate(top, start=1):
            if doc_id in relevant_set:
                rr_sum += 1.0 / rank
                break

    return rr_sum / total


def ndcg(
    retrieved_ids: List[List[str]],
    relevance_scores: List[Dict[str, float]],
    k: Optional[int] = None,
) -> float:
    """计算 Normalized Discounted Cumulative Gain@k。

    NDCG = DCG / IDCG
    DCG = SUM( (2^rel_i - 1) / log2(rank + 1) )
    IDCG = 理想排序下的 DCG

    Args:
        retrieved_ids:   每个查询检索到的文档 ID 列表。
        relevance_scores: 每个查询的 {doc_id: relevance_score} 映射。
                          分数建议: 0-不相关, 1-部分相关, 2-相关, 3-高度相关
        k:               只考虑 top_k 结果。

    Returns:
        NDCG 值 [0, 1]。
    """
    total = len(retrieved_ids)
    if total == 0:
        return 0.0

    ndcg_sum = 0.0

    for i, retrieved in enumerate(retrieved_ids):
        scores = relevance_scores[i]
        top = retrieved[:k] if k else retrieved

        # 计算 DCG
        dcg = 0.0
        for rank, doc_id in enumerate(top, start=1):
            rel = scores.get(doc_id, 0)
            if rel > 0:
                dcg += (2 ** rel - 1) / math.log2(rank + 1)

        # 计算 IDCG: 按相关性分数降序排列的理想 DCG
        ideal_order = sorted(
            scores.values(), reverse=True
        )[:k] if k else sorted(scores.values(), reverse=True)

        idcg = 0.0
        for rank, rel in enumerate(ideal_order, start=1):
            if rel > 0:
                idcg += (2 ** rel - 1) / math.log2(rank + 1)

        if idcg > 0:
            ndcg_sum += dcg / idcg

    return ndcg_sum / total


def precision_at_k(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
    k: int,
) -> float:
    """计算 Precision@k。

    Precision@k = 前 k 个结果中相关文档的比例。
    """
    total = len(retrieved_ids)
    if total == 0:
        return 0.0

    precision_sum = 0.0
    for i, retrieved in enumerate(retrieved_ids):
        relevant_set = set(relevant_ids[i])
        top_k = retrieved[:k]
        if not top_k:
            continue
        relevant_count = sum(1 for doc_id in top_k if doc_id in relevant_set)
        precision_sum += relevant_count / len(top_k)

    return precision_sum / total


def recall_at_k(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
    k: int,
) -> float:
    """计算 Recall@k。

    Recall@k = 前 k 个结果中包含的相关文档占全部相关文档的比例。
    """
    total = len(retrieved_ids)
    if total == 0:
        return 0.0

    recall_sum = 0.0
    for i, retrieved in enumerate(retrieved_ids):
        relevant_set = set(relevant_ids[i])
        if not relevant_set:
            continue
        top_k = retrieved[:k]
        relevant_count = sum(1 for doc_id in top_k if doc_id in relevant_set)
        recall_sum += relevant_count / len(relevant_set)

    return recall_sum / total


def evaluate_all(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
    relevance_scores: Optional[List[Dict[str, float]]] = None,
    k_values: List[int] = [1, 3, 5, 10],
) -> Dict[str, Dict[int, float]]:
    """一次性计算所有指标。

    Args:
        retrieved_ids:   检索结果。
        relevant_ids:    相关文档。
        relevance_scores: 相关性分数（NDCG 需要）。
        k_values:        需要计算的 k 值列表。

    Returns:
        {metric_name: {k: value}} 字典。
    """
    results: Dict[str, Dict[int, float]] = {}

    for k in k_values:
        results.setdefault("hit_rate", {})[k] = hit_rate(
            retrieved_ids, relevant_ids, k
        )
        results.setdefault("mrr", {})[k] = mrr(
            retrieved_ids, relevant_ids, k
        )
        results.setdefault("precision", {})[k] = precision_at_k(
            retrieved_ids, relevant_ids, k
        )
        results.setdefault("recall", {})[k] = recall_at_k(
            retrieved_ids, relevant_ids, k
        )

        if relevance_scores:
            results.setdefault("ndcg", {})[k] = ndcg(
                retrieved_ids, relevance_scores, k
            )

    return results
