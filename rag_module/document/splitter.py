"""文本分块策略 -- 多种分块方式，支持中文。

实现 3 种分块策略并说明各自的适用场景：

1. FixedSizeSplitter    -- 固定大小分块，简单直接，适合通用场景
2. SentenceSplitter     -- 按句子边界分块，保持语义完整性，适合中文
3. SemanticSplitter     -- 基于 embedding 相似度的语义分块，代价高但效果好
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import List, Optional, Protocol

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class ChunkStrategy(str, Enum):
    """分块策略枚举。"""
    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"


class SplitterFunc(Protocol):
    """分块函数签名。"""
    def __call__(
        self, text: str, chunk_size: int, chunk_overlap: int, **kwargs
    ) -> List[str]:
        ...


class TextSplitter:
    """文本分块器 -- 统一接口，多种策略。

    使用方式:
        >>> splitter = TextSplitter(strategy=ChunkStrategy.SENTENCE)
        >>> chunks = splitter.split_documents(docs)
    """

    # 中文常见分隔符，按优先级排列
    CN_SEPARATORS = [
        "\n\n", "\n", "。", "！", "？", "；",
        "，", "、", " ", ""
    ]

    # 英文分隔符
    EN_SEPARATORS = [
        "\n\n", "\n", ". ", "! ", "? ", "; ",
        ", ", " ", ""
    ]

    def __init__(
        self,
        strategy: ChunkStrategy = ChunkStrategy.FIXED_SIZE,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        language: str = "zh",
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.language = language
        self._split_fn = self._get_split_fn()

    def _get_split_fn(self) -> SplitterFunc:
        """根据策略选择分块函数。"""
        if self.strategy == ChunkStrategy.FIXED_SIZE:
            return self._fixed_size_split
        elif self.strategy == ChunkStrategy.SENTENCE:
            return self._sentence_split
        elif self.strategy == ChunkStrategy.SEMANTIC:
            return self._semantic_split
        else:
            raise ValueError(f"未知分块策略: {self.strategy}")

    def _fixed_size_split(
        self, text: str, chunk_size: int, chunk_overlap: int, **kwargs
    ) -> List[str]:
        """固定大小分块 -- 使用 LangChain RecursiveCharacterTextSplitter。

        按分隔符优先级递归切分，确保分块尽量不超过 chunk_size。
        """
        separators = (
            self.CN_SEPARATORS if self.language == "zh" else self.EN_SEPARATORS
        )
        splitter = RecursiveCharacterTextSplitter(
            separators=separators,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        return splitter.split_text(text)

    def _sentence_split(
        self, text: str, chunk_size: int, chunk_overlap: int, **kwargs
    ) -> List[str]:
        """按句子边界分块 -- 手写实现。

        核心思路:
        1. 用正则提取句子列表
        2. 贪心合并句子直到接近 chunk_size
        3. overlap 保留前一个块的末尾句子
        """
        from .parser import DocumentParser

        sentences = DocumentParser.extract_chinese_sentences(text)
        if not sentences:
            return [text] if text else []

        chunks: List[str] = []
        current_chunk: List[str] = []
        current_len = 0

        for sentence in sentences:
            sent_len = len(sentence)

            if current_len + sent_len > chunk_size and current_chunk:
                chunks.append("".join(current_chunk))

                # 计算 overlap: 保留最后几个句子
                overlap_sentences: List[str] = []
                overlap_len = 0
                for s in reversed(current_chunk):
                    if overlap_len + len(s) > chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s)

                current_chunk = overlap_sentences
                current_len = overlap_len

            current_chunk.append(sentence)
            current_len += sent_len

        if current_chunk:
            chunks.append("".join(current_chunk))

        return chunks

    def _semantic_split(
        self, text: str, chunk_size: int, chunk_overlap: int, **kwargs
    ) -> List[str]:
        """语义分块 -- 基于句子 embedding 相似度检测语义边界。

        核心思路:
        1. 将文本拆分为句子
        2. 计算相邻句子的 embedding 余弦相似度
        3. 在相似度显著下降的位置切分

        注意: 这个方法依赖 embedding 模型，适合文档结构不清晰的场景。
        """
        from .parser import DocumentParser

        sentences = DocumentParser.extract_chinese_sentences(text)
        if len(sentences) <= 1:
            return [text] if text else []

        # 尝试获取 embedding 函数
        embed_fn = kwargs.get("embed_fn")
        if embed_fn is None:
            return self._sentence_split(text, chunk_size, chunk_overlap)

        try:
            embeddings = embed_fn(sentences)
        except Exception as e:
            logger.warning("Embedding failed for semantic split, falling back to sentence split: %s", e)
            return self._sentence_split(text, chunk_size, chunk_overlap)

        # 计算相邻句子相似度
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)

        if not similarities:
            return self._sentence_split(text, chunk_size, chunk_overlap)

        # 找语义断点: 相似度低于平均值 - 0.5*标准差的位置
        mean_sim = np.mean(similarities)
        std_sim = np.std(similarities)
        threshold = mean_sim - 0.5 * std_sim

        breakpoints = [
            i + 1 for i, sim in enumerate(similarities) if sim < threshold
        ]

        chunks: List[str] = []
        start = 0
        for bp in breakpoints:
            segment = "".join(sentences[start:bp])
            if segment.strip():
                chunks.append(segment)
            start = bp

        segment = "".join(sentences[start:])
        if segment.strip():
            chunks.append(segment)

        return chunks if chunks else [text]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """计算两个向量的余弦相似度。"""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def split_text(self, text: str, **kwargs) -> List[str]:
        """切分单段文本。"""
        if not text or not text.strip():
            return []
        return self._split_fn(
            text, self.chunk_size, self.chunk_overlap, **kwargs,
        )

    def split_documents(
        self, documents: List[Document], **kwargs,
    ) -> List[Document]:
        """切分文档列表，保留原始 metadata。"""
        from .parser import DocumentParser

        all_chunks: List[Document] = []

        for doc in documents:
            cleaned = DocumentParser.clean_text(doc.page_content)
            chunk_texts = self.split_text(cleaned, **kwargs)

            for i, chunk_text in enumerate(chunk_texts):
                chunk_meta = dict(doc.metadata)
                chunk_meta["chunk_index"] = i
                chunk_meta["chunk_strategy"] = self.strategy.value
                all_chunks.append(
                    Document(page_content=chunk_text, metadata=chunk_meta)
                )

        return all_chunks
