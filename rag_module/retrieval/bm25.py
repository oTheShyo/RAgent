"""BM25 关键词检索 -- 手写实现，展示对经典检索算法的理解。

BM25 (Best Matching 25) 是信息检索领域的经典算法，基于 TF-IDF 的改进版本。

核心公式:
    score(D, Q) = SUM( IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl)) )

其中:
- f(qi, D):  词项 qi 在文档 D 中的词频
- |D|:       文档 D 的长度
- avgdl:     所有文档的平均长度
- k1:       控制词频饱和度的参数 (默认 1.5)
- b:        控制文档长度归一化的参数 (默认 0.75)
- IDF(qi):   逆文档频率

适用场景:
- 关键词明确的查询
- 与向量检索互补：向量捕捉语义，BM25 捕捉精确匹配
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np


class BM25Retriever:
    """BM25 检索器 -- 手写实现。

    使用方式:
        retriever = BM25Retriever()
        retriever.index(documents)
        results = retriever.search("什么是向量检索?", top_k=5)
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        """
        Args:
            k1:      词频饱和度参数，值越大词频影响越大。
            b:       文档长度归一化参数，0=完全忽略长度，1=完全归一化。
            epsilon: 防止除零的小常数。
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        # 内部状态
        self._corpus: List[str] = []
        self._doc_len: List[int] = []
        self._avgdl: float = 0.0

        # 倒排索引: {term: {doc_id: freq}}
        self._inverted_index: Dict[str, Dict[int, int]] = defaultdict(dict)

        # 文档频率: {term: doc_count}
        self._doc_freq: Dict[str, int] = defaultdict(int)

        # 总文档数
        self._num_docs: int = 0

        # 是否已构建索引
        self._indexed = False

    def _tokenize(self, text: str) -> List[str]:
        """简单分词 -- 按字符级 bigram 处理中文，按空格处理英文。

        中文场景: 使用 2-gram 可以有效捕捉中文词组，同时保留单字匹配。
        混合场景: 同时提取中文 bigram 和英文单词，支持中英混排文档。
        """
        tokens = []
        import re

        # 检测是否包含中文
        has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)

        if has_chinese:
            # 中文: 提取连续中文字符，做 bigram
            import re
            chinese_segments = re.findall(r'[\u4e00-\u9fff]+', text.lower())
            for seg in chinese_segments:
                # unigram
                for c in seg:
                    tokens.append(c)
                # bigram
                for i in range(len(seg) - 1):
                    tokens.append(seg[i:i + 2])

            # 同时提取英文单词（处理中英混合文本）
            english_segments = re.findall(r'[a-zA-Z]+', text.lower())
            for seg in english_segments:
                tokens.append(seg)
        else:
            # 英文: 按空格和标点分词
            tokens = re.findall(r'\w+', text.lower())

        return tokens

    def index(self, documents: List[str]) -> None:
        """构建 BM25 索引。

        Args:
            documents: 文档文本列表。
        """
        self._corpus = documents
        self._num_docs = len(documents)
        self._doc_len = [0] * self._num_docs

        # 第一遍: 构建倒排索引
        for doc_id, doc in enumerate(documents):
            tokens = self._tokenize(doc)
            self._doc_len[doc_id] = len(tokens)

            # 统计词频 (文档内)
            term_freq: Dict[str, int] = defaultdict(int)
            for token in tokens:
                term_freq[token] += 1

            # 更新倒排索引和文档频率
            for term, freq in term_freq.items():
                self._inverted_index[term][doc_id] = freq
                self._doc_freq[term] += 1

# 计算平均文档长度
        self._avgdl = (
            sum(self._doc_len) / self._num_docs
            if self._num_docs > 0
            else 0.0
        )

        self._indexed = True

    def add_documents(self, documents: List[str]) -> None:
        """增量添加文档到已有索引。

        Args:
            documents: 新增文档文本列表。
        """
        start = self._num_docs
        self._corpus.extend(documents)
        self._num_docs = len(self._corpus)
        self._doc_len.extend([0] * len(documents))

        for offset, doc in enumerate(documents):
            doc_id = start + offset
            tokens = self._tokenize(doc)
            self._doc_len[doc_id] = len(tokens)

            term_freq: Dict[str, int] = defaultdict(int)
            for token in tokens:
                term_freq[token] += 1

            for term, freq in term_freq.items():
                self._inverted_index[term][doc_id] = freq
                self._doc_freq[term] += 1

        self._avgdl = (
            sum(self._doc_len) / self._num_docs
            if self._num_docs > 0
            else 0.0
        )
        self._indexed = True

    def _idf(self, term: str) -> float:
        """计算逆文档频率 IDF。

        IDF = log((N - df + 0.5) / (df + 0.5) + 1)
        其中 N 是总文档数，df 是包含该词的文档数。
        """
        df = self._doc_freq.get(term, 0)
        if df == 0:
            return 0.0

        return math.log(
            (self._num_docs - df + 0.5) / (df + 0.5) + 1.0
        )

    def _bm25_score(self, query_tokens: List[str], doc_id: int) -> float:
        """计算查询与文档的 BM25 分数。

        Args:
            query_tokens: 查询分词结果。
            doc_id:       文档 ID。

        Returns:
            BM25 分数。
        """
        score = 0.0
        doc_len = self._doc_len[doc_id]

        # 统计查询中的词频
        q_term_freq: Dict[str, int] = defaultdict(int)
        for token in query_tokens:
            q_term_freq[token] += 1

        for term, qf in q_term_freq.items():
            # 词在文档中的频率
            doc_term_freq = self._inverted_index.get(term, {}).get(doc_id, 0)
            if doc_term_freq == 0:
                continue

            idf = self._idf(term)

            # BM25 核心公式
            numerator = doc_term_freq * (self.k1 + 1.0)
            denominator = doc_term_freq + self.k1 * (
                1.0 - self.b + self.b * (doc_len / (self._avgdl + self.epsilon))
            )
            score += idf * (numerator / (denominator + self.epsilon)) * qf

        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Tuple[int, str, float]]:
        """BM25 检索。

        Args:
            query:  查询文本。
            top_k:  返回的文档数量。

        Returns:
            [(doc_id, doc_text, score), ...] 按分数降序排列。
        """
        if not self._indexed:
            raise RuntimeError("索引尚未构建，请先调用 index()")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = []
        for doc_id in range(self._num_docs):
            score = self._bm25_score(query_tokens, doc_id)
            if score > 0:
                scores.append((doc_id, self._corpus[doc_id], score))

# 按分数降序排列，取 top_k
        scores.sort(key=lambda x: x[2], reverse=True)
        return scores[:top_k]

    def get_scores(self, query: str, doc_ids: List[int]) -> List[float]:
        """获取指定文档的 BM25 分数。"""
        if not self._indexed:
            raise RuntimeError("索引尚未构建，请先调用 index()")

        query_tokens = self._tokenize(query)
        return [self._bm25_score(query_tokens, doc_id) for doc_id in doc_ids]

    def get_all_scores(self, query: str) -> List[Tuple[int, str, float]]:
        """获取查询对所有语料文档的 BM25 分数。

        Returns:
            [(doc_id, doc_text, score), ...] 按语料 doc_id 顺序。
        """
        if not self._indexed:
            raise RuntimeError("索引尚未构建，请先调用 index()")

        query_tokens = self._tokenize(query)
        return [
            (doc_id, self._corpus[doc_id], self._bm25_score(query_tokens, doc_id))
            for doc_id in range(self._num_docs)
        ]
