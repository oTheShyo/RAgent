"""RAG Pipeline -- 端到端 RAG 流程编排。

将所有模块串联成完整的 RAG 流水线:
  文档加载 -> 分块 -> Embedding -> 索引 -> 检索 -> 重排 -> 生成

使用方式:
    from rag_module import RAGPipeline

    pipe = RAGPipeline(
        embedding_provider="local",
        llm_client=openai_client,
    )

    # 构建知识库
    pipe.build_knowledge_base("docs/")

    # 问答
    answer = pipe.query("什么是向量检索?")
    print(answer)

    # 流式问答
    for chunk in pipe.query_stream("什么是向量检索?"):
        print(chunk, end="")
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Generator, List, Optional

from langchain_core.documents import Document

from .document import DocumentLoader, DocumentParser, TextSplitter, ChunkStrategy
from .embedding import create_embedding, BaseEmbedding
from .retrieval import (
    VectorStoreWrapper,
    BM25Retriever,
    HybridRetriever,
    Reranker,
)
from .generation import RAGGenerator
from .rewrite import QueryRewriter
from .retrieval.advanced import MultiQueryRetriever
from .graph.knowledge_graph import KnowledgeGraph, GraphRetriever


class RAGPipeline:
    """端到端 RAG Pipeline。

    整合了文档处理、Embedding、检索、重排、生成的全流程。

    使用方式:
        pipe = RAGPipeline(
            embedding_provider="local",  # 或 "openai"
            llm_client=openai_client,
        )
        pipe.build_knowledge_base("docs/")
        answer = pipe.query("什么是 RAG?")
    """

    def __init__(
        self,
        embedding_provider: str = "local",
        embedding_model: Optional[str] = None,
        embedding_device: str = "cpu",
        vector_backend: str = "chroma",
        persist_dir: str = "./rag_data",
        llm_client=None,
        llm_model: Optional[str] = None,
        chunk_strategy: ChunkStrategy = ChunkStrategy.SENTENCE,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        language: str = "zh",
        hybrid_enabled: bool = True,
        rerank_enabled: bool = True,
        query_rewrite_enabled: bool = False,
        multi_query_enabled: bool = False,
        graph_enhance_enabled: bool = False,
    ):
        """
        Args:
            embedding_provider:   Embedding provider: 'openai' / 'local'。
            embedding_model:      Embedding 模型名称。
            embedding_device:     Embedding 设备: 'cpu' / 'cuda'。
            vector_backend:       向量存储后端: 'chroma' / 'faiss'。
            persist_dir:          持久化目录。
            llm_client:           OpenAI 兼容的 LLM 客户端。
            llm_model:            LLM 模型名称。
            chunk_strategy:       分块策略。
            chunk_size:           分块大小。
            chunk_overlap:        分块重叠。
            language:             文档语言。
            hybrid_enabled:       是否启用混合检索。
            rerank_enabled:       是否启用重排序。
            query_rewrite_enabled: 是否启用查询改写。
        """
        self.language = language
        self.persist_dir = persist_dir
        self.hybrid_enabled = hybrid_enabled
        self.rerank_enabled = rerank_enabled
        self.query_rewrite_enabled = query_rewrite_enabled
        self.multi_query_enabled = multi_query_enabled
        self.graph_enhance_enabled = graph_enhance_enabled
        self._knowledge_graph = None  # set via set_knowledge_graph()

        # 确保持久化目录存在
        os.makedirs(persist_dir, exist_ok=True)

        # Embedding
        self.embedding = create_embedding(
            provider=embedding_provider,
            model_name=embedding_model,
            device=embedding_device,
        )

        # 文本分块器
        self.splitter = TextSplitter(
            strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            language=language,
        )

        # 向量存储
        self.vector_backend = vector_backend
        self.vector_store: Optional[VectorStoreWrapper] = None

        # 检索器
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.reranker: Optional[Reranker] = None

        # 生成器
        self.generator: Optional[RAGGenerator] = None
        if llm_client:
            self.generator = RAGGenerator(
                llm_client=llm_client,
                model=llm_model,
            )

        # 查询改写
        self.rewriter: Optional[QueryRewriter] = None
        if llm_client and query_rewrite_enabled:
            self.rewriter = QueryRewriter(llm_client=llm_client)

    # ---- 知识库构建 --------------------------------------------------

    def _reset_knowledge_base(self, collection_name: str = "rag_docs") -> None:
        """Reset in-memory knowledge base state.

        Does NOT delete Chroma persistent data on disk. The VectorStoreWrapper
        handles persistence cleanup internally when rebuilding.
        """
        self.vector_store = None
        self.bm25_retriever = None
        self.hybrid_retriever = None

    def _fingerprint_path(self, collection_name: str) -> Path:
        return Path(self.persist_dir) / f"{collection_name}_fingerprints.json"

    def _load_fingerprints(self, collection_name: str) -> dict:
        fp_path = self._fingerprint_path(collection_name)
        if not fp_path.exists():
            return {}
        try:
            import json
            return json.loads(fp_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_fingerprints(self, collection_name: str, fingerprints: dict) -> None:
        import json
        fp_path = self._fingerprint_path(collection_name)
        fp_path.parent.mkdir(parents=True, exist_ok=True)
        fp_path.write_text(
            json.dumps(fingerprints, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _scan_files(self, source: str) -> dict:
        """扫描目录，返回 {绝对路径: mtime} 指纹映射。"""
        path = Path(source)
        fingerprints: dict = {}
        if path.is_file():
            fingerprints[str(path.resolve())] = path.stat().st_mtime
            return fingerprints
        for file_path in path.glob("**/*"):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() in DocumentLoader.SUPPORTED_EXTENSIONS:
                fingerprints[str(file_path.resolve())] = file_path.stat().st_mtime
        return fingerprints

    def build_knowledge_base(
        self,
        source: str,
        collection_name: str = "rag_docs",
    ) -> int:
        """构建知识库: 加载文档、分块、向量化、建索引。

        增量构建: 按文件 mtime 指纹检测变更，只处理新增/修改的文件，
        未变更的文件跳过（不重复调用 Embedding API）。

        Args:
            source:          文件路径或目录路径。
            collection_name: 索引集合名称。

        Returns:
            索引的文档块数量。
        """
        # 1. 扫描文件指纹，对比上次构建
        fingerprints = self._scan_files(source)
        old_fingerprints = self._load_fingerprints(collection_name)

        changed_files = {
            fp for fp, mtime in fingerprints.items()
            if old_fingerprints.get(fp) != mtime
        }
        removed_files = set(old_fingerprints) - set(fingerprints)

        # 2. 无变更且已有索引: 直接跳过
        if not changed_files and not removed_files and self.vector_store is not None:
            print(f"[Incremental] No file changes, skipping rebuild ({len(fingerprints)} files)")
            return self._count_chunks()

        # 3. 加载变更文件
        documents = []
        for fp in sorted(changed_files):
            try:
                documents.extend(DocumentLoader.load_file(fp))
            except Exception as e:
                print(f"[Incremental] Load failed {fp}: {e}")
        documents = DocumentParser.preprocess_documents(documents)

        # 4. 分块（仅变更文件）
        embed_fn = self.embedding.embed
        new_chunks = self.splitter.split_documents(documents, embed_fn=embed_fn)

        print(f"[Incremental] {len(changed_files)} changed files, {len(new_chunks)} new chunks, {len(removed_files)} removed files")

        # 5. 增量更新向量索引
        if self.vector_store is None:
            # 首次构建: 全量创建
            vector_store = VectorStoreWrapper.from_documents(
                documents=new_chunks,
                embedding=self.embedding,
                backend=self.vector_backend,
                persist_dir=os.path.join(self.persist_dir, collection_name),
                collection_name=collection_name,
            )
        else:
            # 增量: 删除已移除文件 + 添加新 chunk
            vector_store = self.vector_store
            for fp in removed_files:
                removed = vector_store.delete_by_source(fp)
                print(f"[Incremental] Removed {removed} chunks from {fp}")
            if new_chunks:
                vector_store.add_documents(new_chunks)

        # 6. 重建 BM25 索引（纯本地 CPU，不消耗 token）
        bm25_retriever = None
        hybrid_retriever = None
        if self.hybrid_enabled:
            all_docs = vector_store.get_all_documents()
            chunk_texts = [d.page_content for d in all_docs]
            bm25_retriever = BM25Retriever()
            bm25_retriever.index(chunk_texts)

            hybrid_retriever = HybridRetriever(
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
            )

        # 7. 初始化重排序器
        reranker = None
        if self.rerank_enabled:
            reranker = Reranker(method="cross-encoder")

        # 8. 原子替换: 仅当所有步骤成功后才更新实例状态
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

        # 9. 保存指纹
        self._save_fingerprints(collection_name, fingerprints)

        return len(vector_store.get_all_documents())

    def _count_chunks(self) -> int:
        if self.vector_store is None:
            return 0
        return len(self.vector_store.get_all_documents())

    def load_knowledge_base(
        self,
        collection_name: str = "rag_docs",
    ) -> None:
        """加载已有的知识库。"""
        self.vector_store = VectorStoreWrapper.from_existing(
            embedding=self.embedding,
            backend=self.vector_backend,
            persist_dir=os.path.join(self.persist_dir, collection_name),
            collection_name=collection_name,
        )
        print(f"Knowledge base loaded: {collection_name}")

    def set_knowledge_graph(self, kg: KnowledgeGraph) -> None:
        """Attach a knowledge graph for graph-enhanced retrieval."""
        self._knowledge_graph = kg

    # ---- 检索 --------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
    ) -> List[Document]:
        """检索相关文档。

        流程:
        1. (可选) 查询改写
        2. 混合检索（或纯向量检索）
        3. (可选) 重排序

        Args:
            query:        查询文本。
            top_k:        返回的文档数量。
            candidate_k:  初检候选数量（用于重排前扩大召回）。

        Returns:
            相关文档列表。
        """
        if self.vector_store is None:
            raise RuntimeError("知识库尚未构建，请先调用 build_knowledge_base()")

        # 查询改写
        search_query = query
        if self.rewriter:
            search_query = self.rewriter.rewrite(query)
            if search_query != query:
                print(f"查询已改写: {query} -> {search_query[:100]}...")

        # 检索
        if self.multi_query_enabled and self.vector_store is not None:
            # Multi-Query: LLM 生成多个查询变体，多路检索 + 去重合并
            mq = MultiQueryRetriever(
                vector_store=self.vector_store,
                num_queries=4,
            )
            docs = mq.get_relevant_documents(
                search_query,
                top_k=candidate_k or top_k * 3,
            )
        elif self.hybrid_enabled and self.hybrid_retriever:
            docs = self.hybrid_retriever.search(
                search_query,
                top_k=candidate_k or top_k * 3,
            )
        else:
            docs = self.vector_store.search(
                search_query,
                top_k=candidate_k or top_k * 3,
            )

        # 重排序
        if self.rerank_enabled and self.reranker and len(docs) > top_k:
            docs = self.reranker.rerank(search_query, docs, top_k=top_k)

        return docs[:top_k]

    # ---- 生成 --------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int = 5,
    ) -> str:
        """RAG 问答（非流式）。

        Args:
            question: 用户问题。
            top_k:    检索文档数量。

        Returns:
            生成的回答。
        """
        if self.generator is None:
            raise RuntimeError("未配置 LLM 客户端")

        docs = self.retrieve(question, top_k=top_k)
        extra_context = self._get_graph_context(question, docs)
        return self.generator.generate(question, docs, extra_context=extra_context)

    def query_stream(
        self,
        question: str,
        top_k: int = 5,
    ) -> Generator[str, None, None]:
        """RAG 问答（流式）。

        Args:
            question: 用户问题。
            top_k:    检索文档数量。

        Yields:
            生成的文本片段。
        """
        if self.generator is None:
            raise RuntimeError("未配置 LLM 客户端")

        docs = self.retrieve(question, top_k=top_k)

        # 先返回检索到的来源信息
        sources = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "未知来源")
            sources.append(f"[来源 {i}] {source}")
        yield f"**检索到 {len(docs)} 篇相关文档**\n" + "\n".join(sources) + "\n\n---\n\n"

        extra_context = self._get_graph_context(question, docs)
        for chunk in self.generator.generate_stream(question, docs, extra_context=extra_context):
            yield chunk

    # ---- 便捷方法 ----------------------------------------------------

    def _get_graph_context(self, query: str, docs: List[Document]) -> str:
        """If graph enhancement is enabled and a KG is attached, return
        graph-derived context to inject into the generation prompt."""
        if not self.graph_enhance_enabled or self._knowledge_graph is None:
            return ""
        try:
            gr = GraphRetriever(self._knowledge_graph)
            return gr.enhance_retrieval(query, docs)
        except Exception as e:
            print(f"[GraphEnhance] Failed: {e}")
            return ""

    def get_stats(self) -> dict:
        """获取 Pipeline 统计信息。"""
        return {
            "embedding_provider": type(self.embedding).__name__,
            "embedding_dimension": self.embedding.dimension,
            "chunk_strategy": self.splitter.strategy.value,
            "chunk_size": self.splitter.chunk_size,
            "chunk_overlap": self.splitter.chunk_overlap,
            "vector_backend": self.vector_backend,
            "hybrid_enabled": self.hybrid_enabled,
            "rerank_enabled": self.rerank_enabled,
            "query_rewrite_enabled": self.query_rewrite_enabled,
            "multi_query_enabled": self.multi_query_enabled,
            "graph_enhance_enabled": self.graph_enhance_enabled,
            "language": self.language,
        }
