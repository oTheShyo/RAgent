"""文档解析工具 -- 元数据提取、内容清洗。"""
from __future__ import annotations

import re
from typing import List

from langchain_core.documents import Document


class DocumentParser:
    """文档预处理：清洗、元数据提取。"""

    # 中文句子边界模式
    _CN_SENTENCE_PATTERN = re.compile(
        r"[^。！？；\n]+[。！？；]|[^\n]+"
    )

    # 多余空白字符
    _WHITESPACE_PATTERN = re.compile(r"\s{2,}")

    @staticmethod
    def clean_text(text: str) -> str:
        """清洗文本: 合并多余空白、统一换行。"""
        text = DocumentParser._WHITESPACE_PATTERN.sub(" ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def extract_chinese_sentences(text: str) -> List[str]:
        """提取中文句子列表，用于中文分块。"""
        sentences = DocumentParser._CN_SENTENCE_PATTERN.findall(text)
        return [s.strip() for s in sentences if s.strip()]

    @classmethod
    def preprocess_documents(
        cls, documents: List[Document]
    ) -> List[Document]:
        """批量清洗文档内容。"""
        cleaned = []
        for doc in documents:
            cleaned_content = cls.clean_text(doc.page_content)
            if cleaned_content:
                cleaned.append(
                    Document(
                        page_content=cleaned_content,
                        metadata=doc.metadata,
                    )
                )
        return cleaned
