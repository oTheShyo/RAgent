"""
文档加载器 -- 支持 PDF, TXT, Markdown, Word 等格式。

使用 LangChain 的文档加载器作为底层，封装为统一接口。
"""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class DocumentLoader:
    """统一文档加载接口。

    支持的格式:
    - PDF:  .pdf
    - 纯文本: .txt
    - Markdown: .md
    - Word:  .docx
    - CSV:   .csv
    - JSON:  .json
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "txt",
        ".md": "markdown",
        ".docx": "docx",
".csv": "csv",
        ".json": "json",
    }

    @staticmethod
    def _get_loader(file_path: str):
        """根据文件后缀选择对应的 LangChain loader。"""
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            return PyMuPDFLoader(file_path)
        elif ext == ".txt":
            return TextLoader(file_path, encoding="utf-8")
        elif ext == ".md":
            if _has_module("unstructured"):
                from langchain_community.document_loaders import UnstructuredMarkdownLoader
                return UnstructuredMarkdownLoader(file_path, encoding="utf-8")
            logger.warning("unstructured 未安装，.md 文件改用 TextLoader 加载")
            return TextLoader(file_path, encoding="utf-8")
        elif ext == ".docx":
            if _has_module("docx2txt"):
                from langchain_community.document_loaders import Docx2txtLoader
                return Docx2txtLoader(file_path)
            raise ValueError("加载 .docx 需要安装 docx2txt (uv add docx2txt)")
        elif ext == ".csv":
            if _has_module("pandas"):
                from langchain_community.document_loaders import CSVLoader
                return CSVLoader(file_path, encoding="utf-8")
            logger.warning("pandas 未安装，.csv 文件改用 TextLoader 加载")
            return TextLoader(file_path, encoding="utf-8")
        elif ext == ".json":
            if _has_module("jq"):
                from langchain_community.document_loaders import JSONLoader
                return JSONLoader(
                    file_path=file_path,
                    jq_schema=".[]",
                    text_content=False,
                )
            logger.warning("jq 未安装，.json 文件改用 TextLoader 加载")
            return TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(
                f"不支持的文件格式: {ext}。支持的格式: {list(DocumentLoader.SUPPORTED_EXTENSIONS.keys())}"
            )

    @classmethod
    def load_file(cls, file_path: str) -> List[Document]:
        """加载单个文件，返回 LangChain Document 列表。"""
        loader = cls._get_loader(file_path)
        return loader.load()

    @classmethod
    def load_directory(cls, dir_path: str, recursive: bool = True) -> List[Document]:
        """加载目录下所有支持的文件。"""
        all_docs: List[Document] = []
        pattern = "**/*" if recursive else "*"

        for file_path in Path(dir_path).glob(pattern):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext in cls.SUPPORTED_EXTENSIONS:
                try:
                    docs = cls.load_file(str(file_path))
                    all_docs.extend(docs)
                except Exception as e:
                    logger.warning("加载 %s 失败: %s", file_path, e)

        return all_docs

    @classmethod
    def is_supported(cls, file_path: str) -> bool:
        """检查文件格式是否被支持。"""
        return Path(file_path).suffix.lower() in cls.SUPPORTED_EXTENSIONS
