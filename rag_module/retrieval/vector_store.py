"""向量存储抽象层 -- 统一的向量数据库接口。

支持多种后端:
- Chroma:   本地轻量向量数据库，零配置
- FAISS:    Facebook AI 向量检索库，高性能
- Milvus:   分布式向量数据库，适合大规模

设计思路:
- 封装 LangChain VectorStore，但提供更清晰的接口
- 支持自定义 embedding 模型
- 异步检索
"""
from __future__ import annotations

from typing import Any, List, Optional, Protocol

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


# 前向引用: 避免循环导入
class BaseEmbeddingProtocol(Protocol):
    """Embedding 模型接口协议。"""
    dimension: int
    def embed_query(self, query: str) -> List[float]: ...
    def embed(self, texts: List[str]) -> List[List[float]]: ...


class VectorStoreWrapper:
    """向量存储统一封装。

    使用方式:
        store = VectorStoreWrapper.from_documents(
            documents=chunks,
            embedding=embedding_model,
            backend="chroma",
        )
        results = store.search("什么是 RAG?", top_k=5)
    """

    def __init__(
        self,
        store: VectorStore,
        embedding: BaseEmbeddingProtocol,
    ):
        self._store = store
        self._embedding = embedding

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        embedding: BaseEmbeddingProtocol,
        backend: str = "chroma",
        persist_dir: Optional[str] = None,
        collection_name: str = "rag_docs",
        **backend_kwargs: Any,
    ) -> "VectorStoreWrapper":
        """从文档列表构建向量存储。

        Args:
            documents:      已分块的文档列表。
            embedding:      Embedding 模型实例。
            backend:        后端类型 'chroma' / 'faiss' / 'milvus'。
            persist_dir:    持久化目录（Chroma 需要）。
            collection_name: 集合名称（Chroma / Milvus 需要）。

        Returns:
            VectorStoreWrapper 实例。
        """
        if backend == "chroma":
            import chromadb
            from langchain_chroma import Chroma
            # 清除 chromadb 全局客户端缓存，防止 "An instance of Chroma already exists" 错误
            from chromadb.api.shared_system_client import SharedSystemClient
            SharedSystemClient.clear_system_cache()

            if persist_dir:
                import os
                os.makedirs(persist_dir, exist_ok=True)

            # 先删除旧 collection，避免 Chroma "already exists" 冲突
            try:
                _client = chromadb.PersistentClient(
                    path=persist_dir or "./chroma_db",
                    settings=chromadb.config.Settings(
                        anonymized_telemetry=False,
                    ),
                )
                try:
                    _client.delete_collection(collection_name)
                except Exception:
                    pass  # collection 不存在时忽略
            except Exception:
                pass

            client_settings = chromadb.config.Settings(
                anonymized_telemetry=False,
                is_persistent=persist_dir is not None,
            )

            # 创建 LangChain Embeddings 适配器
            lc_embedding = _LangChainEmbeddingAdapter(embedding)

            store = Chroma.from_documents(
                documents=documents,
                embedding=lc_embedding,
                collection_name=collection_name,
                persist_directory=persist_dir or "./chroma_db",
                client_settings=client_settings,
                **backend_kwargs,
            )

        elif backend == "faiss":
            from langchain_community.vectorstores import FAISS

            lc_embedding = _LangChainEmbeddingAdapter(embedding)

            store = FAISS.from_documents(
                documents=documents,
                embedding=lc_embedding,
                **backend_kwargs,
            )

        elif backend == "milvus":
            from langchain_community.vectorstores import Milvus

            lc_embedding = _LangChainEmbeddingAdapter(embedding)

            store = Milvus.from_documents(
                documents=documents,
                embedding=lc_embedding,
                collection_name=collection_name,
                **backend_kwargs,
            )

        else:
            raise ValueError(
                f"不支持的向量存储后端: {backend}。可选: chroma, faiss, milvus"
            )

        return cls(store, embedding)

    @classmethod
    def from_existing(
        cls,
        embedding: BaseEmbeddingProtocol,
        backend: str = "chroma",
        persist_dir: Optional[str] = None,
        collection_name: str = "rag_docs",
        **backend_kwargs: Any,
    ) -> "VectorStoreWrapper":
        """加载已持久化的向量存储。

        Args:
            embedding:      Embedding 模型实例。
            backend:        后端类型。
            persist_dir:    持久化目录。
            collection_name: 集合名称。

        Returns:
            VectorStoreWrapper 实例。
        """
        lc_embedding = _LangChainEmbeddingAdapter(embedding)

        if backend == "chroma":
            from langchain_chroma import Chroma

            store = Chroma(
                collection_name=collection_name,
                embedding_function=lc_embedding,
                persist_directory=persist_dir or "./chroma_db",
                **backend_kwargs,
            )

        elif backend == "faiss":
            from langchain_community.vectorstores import FAISS

            store = FAISS.load_local(
                folder_path=persist_dir or "./faiss_index",
                embeddings=lc_embedding,
                index_name=collection_name,
                **backend_kwargs,
            )

        else:
            raise ValueError(
                f"不支持从已有存储加载的后端: {backend}"
            )

        return cls(store, embedding)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """向量相似度检索。

        Args:
            query:   查询文本。
            top_k:   返回的文档数量。
            filter:  元数据过滤条件。

        Returns:
            最相似的 Document 列表。
        """
        return self._store.similarity_search(
            query=query,
            k=top_k,
            filter=filter,
        )

    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """异步向量相似度检索。"""
        return await self._store.asimilarity_search(
            query=query,
            k=top_k,
            filter=filter,
        )

    def search_with_scores(
        self,
        query: str,
        top_k: int = 5,
        filter: Optional[dict] = None,
    ) -> List[tuple[Document, float]]:
        """带相似度分数的检索。"""
        return self._store.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=filter,
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        """增量添加文档到已有向量存储。

        Args:
            documents: 新增文档列表。

        Returns:
            新文档的 ids。
        """
        return self._store.add_documents(documents=documents)

    def get_all_documents(self) -> List[Document]:
        """取回存储中全部文档（用于重建 BM25 等纯本地索引）。"""
        result = self._store.get(include=["documents", "metadatas"])
        ids = result.get("ids", [])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        out: List[Document] = []
        for i, text in enumerate(docs):
            if text is None:
                continue
            meta = metas[i] if i < len(metas) else {}
            if meta is None:
                meta = {}
            d = Document(page_content=text, metadata=dict(meta))
            if i < len(ids) and ids[i]:
                d.metadata["_id"] = ids[i]
            out.append(d)
        return out

    def delete_by_source(self, source: str) -> int:
        """删除 metadata['source'] 等于指定路径的全部文档。

        Args:
            source: 文档来源路径。

        Returns:
            删除的文档数量。
        """
        result = self._store.get(where={"source": source}, include=["metadatas"])
        ids = result.get("ids", [])
        if not ids:
            return 0
        self._store.delete(ids=ids)
        return len(ids)

    @property
    def raw_store(self) -> VectorStore:
        """获取底层 LangChain VectorStore 实例。"""
        return self._store


class _LangChainEmbeddingAdapter:
    """将我们的 BaseEmbedding 适配为 LangChain Embeddings 接口。"""

    def __init__(self, embedding: BaseEmbeddingProtocol):
        self._embedding = embedding

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embedding.embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embedding.embed_query(text)
