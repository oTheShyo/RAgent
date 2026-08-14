"""重排序 (Re-ranking) -- 对初检结果进行精排。

面试亮点: 展示 RAG 中的两阶段检索策略。

背景:
- 初检 (粗排): 向量/BM25 快速召回 top-k 候选
- 重排 (精排): 用更强的模型对候选重新排序

重排模型:
1. Cross-Encoder: BAAI/bge-reranker-large 等
   - 输入 [query, doc] 对，输出相关性分数
   - 精度高，但速度慢，适合少量候选
2. LLM-based: 用 GPT 等 LLM 判断相关性
   - 灵活性最高，但成本和延迟也最高

两种方式都实现了，可以选择使用。
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class Reranker:
    """重排序器 -- 支持 Cross-Encoder 和 LLM 两种方式。

    使用方式:
        reranker = Reranker(method="cross-encoder")
        reranked = reranker.rerank(query, candidates, top_k=3)
"""

    def __init__(
        self,
        method: str = "cross-encoder",
        model_name: Optional[str] = None,
        device: str = "cpu",
        llm_client=None,
        llm_model: Optional[str] = None,
    ):
        """
        Args:
            method:     重排方法 'cross-encoder' / 'llm'。
            model_name: Cross-Encoder 模型名称。
                        中文推荐: BAAI/bge-reranker-v2-m3
                        英文推荐: cross-encoder/ms-marco-MiniLM-L-6-v2
            device:     设备 'cpu' / 'cuda'。
            llm_client: LLM 客户端（method='llm' 时需要）。
            llm_model:  LLM 模型名（method='llm' 时使用）。
        """
        self.method = method
        self.device = device
        self.llm_client = llm_client
        self.llm_model = llm_model or os.getenv("RAG_LLM_MODEL", "gpt-3.5-turbo")
        self._model = None

        if method == "cross-encoder":
            self.model_name = model_name or "BAAI/bge-reranker-v2-m3"
        elif method == "llm":
            if llm_client is None:
                raise ValueError("method='llm' 时必须提供 llm_client")
        else:
            raise ValueError(
                f"不支持的重排方法: {method}。可选: cross-encoder, llm"
            )

    def _load_cross_encoder(self):
        """延迟加载 Cross-Encoder 模型。"""
        if self._model is not None:
            return

        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
        )

    def rerank(
        self,
        query: str,
        candidates: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """对候选文档重排序。

        Args:
            query:      查询文本。
            candidates: 候选文档列表。
            top_k:      返回的文档数量，None 表示返回全部。

        Returns:
            重排序后的 Document 列表。
        """
        if not candidates:
            return []

        if self.method == "cross-encoder":
            return self._cross_encoder_rerank(query, candidates, top_k)
        elif self.method == "llm":
            return self._llm_rerank(query, candidates, top_k)
        else:
            return candidates[:top_k] if top_k else candidates

    def _cross_encoder_rerank(
        self,
        query: str,
        candidates: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """使用 Cross-Encoder 重排序。

        Cross-Encoder 将 [query, doc] 对一起输入模型，输出一个相关分数。
        相比 Bi-Encoder（分别编码 query 和 doc），精度更高。
        """
        self._load_cross_encoder()

        # 构建 [query, doc] 对
        pairs = [(query, doc.page_content) for doc in candidates]

        # 打分
        scores = self._model.predict(
            pairs,
            show_progress_bar=False,
        )

        # 按分数排序
        ranked: List[Tuple[Document, float]] = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        result = [doc for doc, _ in ranked]
        return result[:top_k] if top_k else result

    def _llm_rerank(
        self,
        query: str,
        candidates: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """使用 LLM 进行重排序。

        用 LLM 判断每个文档与查询的相关性，输出 0-10 的分数。
        适合候选数量少且需要语义理解的场景。
        """
        if len(candidates) == 0:
            return []

        # 构建 prompt
        docs_text = "\n\n".join([
            f"[{i}] {doc.page_content[:500]}"
            for i, doc in enumerate(candidates)
        ])

        prompt = f"""评估以下每篇文档与查询的相关性，给出 0-10 的分数。

查询: {query}

文档:
{docs_text}

请返回 JSON 格式: {{"scores": [分数列表]}}
分数按文档顺序排列，0 表示完全不相关，10 表示高度相关。
只返回 JSON，不要其他内容。"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            import json
            result = json.loads(response.choices[0].message.content)
            scores = result.get("scores", [0] * len(candidates))
        except Exception as e:
            logger.warning("LLM rerank failed, returning original order: %s", e)
            # LLM 调用失败时返回原始顺序
            return candidates[:top_k] if top_k else candidates

        # 确保分数数量匹配
        if len(scores) != len(candidates):
            scores = scores[:len(candidates)] + [0] * (
                len(candidates) - len(scores)
            )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        result = [doc for doc, _ in ranked]
        return result[:top_k] if top_k else result
