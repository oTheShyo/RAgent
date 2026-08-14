"""
RAG API Routes -- FastAPI Integration

Endpoints:
- POST /rag/chat          -- RAG Q&A (non-streaming)
- POST /rag/chat/stream   -- RAG Q&A (SSE streaming)
- POST /rag/conversation/stream -- Conversational RAG streaming (with memory)
- POST /rag/knowledge     -- Build/rebuild knowledge base
- GET  /rag/stats         -- Get Pipeline status
"""

import asyncio
import logging
import threading
import json
import os
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_module.pipeline import RAGPipeline
from rag_module.document import ChunkStrategy
from rag_module.chains import ConversationalRAG

router = APIRouter(prefix="/rag", tags=["RAG"])

logger = logging.getLogger(__name__)

# Global Pipeline instances (lazy loaded)
_pipeline: Optional[RAGPipeline] = None
_llm_client = None
_conversational_rag: Optional[ConversationalRAG] = None
_kg = None  # module-level KnowledgeGraph instance (persisted across requests)
_kg_error: Optional[str] = None

# Guards all reads/writes of the module-level globals (_kg, _graph_progress,
# _pipeline, _conversational_rag) from background threads and request handlers.
_state_lock = threading.Lock()

# Maximum upload size per file (50 MB).
MAX_UPLOAD_SIZE = 50 * 1024 * 1024


def _get_llm_client():
    """Get or create the OpenAI-compatible LLM client."""
    global _llm_client
    if _llm_client is None:
        from openai import OpenAI
        _llm_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            timeout=120.0,
        )
    return _llm_client


def _get_pipeline() -> RAGPipeline:
    """Get or create the RAG Pipeline instance."""
    global _pipeline
    if _pipeline is None:
        strategy_str = os.getenv("RAG_CHUNK_STRATEGY", "sentence")
        strategy_map = {
            "fixed_size": ChunkStrategy.FIXED_SIZE,
            "sentence": ChunkStrategy.SENTENCE,
            "semantic": ChunkStrategy.SEMANTIC,
        }
        strategy = strategy_map.get(strategy_str, ChunkStrategy.SENTENCE)

        _pipeline = RAGPipeline(
            embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "openai"),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "qwen3.7-text-embedding"),
            llm_client=_get_llm_client(),
            llm_model=os.getenv("RAG_LLM_MODEL", "deepseek-v4-flash-ascend"),
            chunk_strategy=strategy,
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "500")),
            language="zh",
            hybrid_enabled=os.getenv("RAG_HYBRID_ENABLED", "true").lower() == "true",
            rerank_enabled=os.getenv("RAG_RERANK_ENABLED", "false").lower() == "true",
           query_rewrite_enabled=os.getenv("RAG_REWRITE_ENABLED", "false").lower() == "true",
            multi_query_enabled=os.getenv("RAG_MULTI_QUERY_ENABLED", "false").lower() == "true",
            graph_enhance_enabled=os.getenv("RAG_GRAPH_ENHANCE_ENABLED", "false").lower() == "true",
        )
    return _pipeline


def _get_conversational_rag() -> ConversationalRAG:
    """Get or create the ConversationalRAG instance."""
    global _conversational_rag
    if _conversational_rag is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = _get_pipeline()
            _conversational_rag = ConversationalRAG(pipeline=pipe)
    return _conversational_rag


# ---- Request/Response Models ----

def _auto_load_on_startup():
    """Try to auto-load KB on server startup."""
    try:
        pipe = _get_pipeline()
        pipe.load_knowledge_base()
        logger.info("[Startup] Knowledge base auto-loaded successfully")
    except Exception as e:
        logger.warning("[Startup] KB auto-load skipped: %s", e)


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]


class KnowledgeBaseRequest(BaseModel):
    source_dir: Optional[str] = None
    collection_name: str = "rag_docs"


# ---- API Endpoints ----

@router.post("/chat", response_model=ChatResponse)
def rag_chat(req: ChatRequest):
    """RAG Q&A (non-streaming)."""
    try:
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail="Knowledge base not built. Call POST /rag/knowledge first."
                )

        docs = pipe.retrieve(req.question, top_k=req.top_k)
        answer = pipe.generator.generate(req.question, docs)

        sources = [
            {
                "index": i + 1,
                "content": doc.page_content[:300],
                "source": doc.metadata.get("source", "Unknown"),
            }
            for i, doc in enumerate(docs)
        ]

        return ChatResponse(answer=answer, sources=sources)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("POST /rag/chat failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.post("/chat/stream")
def rag_chat_stream(req: ChatRequest):
    """RAG Q&A (SSE streaming)."""
    pipe = _get_pipeline()

    if pipe.vector_store is None:
        try:
            pipe.load_knowledge_base()
        except Exception:
            raise HTTPException(status_code=400, detail="Knowledge base not built.")

    def event_stream():
        # Send retrieved sources first
        docs = pipe.retrieve(req.question, top_k=req.top_k)
        sources = [
            {
                "index": i + 1,
                "content": doc.page_content[:200],
                "source": doc.metadata.get("source", "Unknown"),
            }
            for i, doc in enumerate(docs)
        ]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"

        # Stream generated answer
        for chunk in pipe.generator.generate_stream(req.question, docs):
            yield f"data: {json.dumps({'type': 'chunk', 'data': chunk}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/conversation/stream")
def rag_conversation_stream(req: ChatRequest):
    """Conversational RAG Q&A (SSE streaming with memory).

    Uses LangChain's RunnableWithMessageHistory for multi-turn conversation.
    Each session_id has independent conversation history.
    """
    conversation = _get_conversational_rag()
    pipe = _get_pipeline()

    if pipe.vector_store is None:
        try:
            pipe.load_knowledge_base()
        except Exception:
            raise HTTPException(status_code=400, detail="Knowledge base not built.")

    def event_stream():
        # 预计算上下文化查询，保证检索与生成使用同一个查询
        search_query = conversation._contextualize_question(req.question, req.session_id)
        # Send retrieved sources
        docs = pipe.retrieve(search_query, top_k=req.top_k)
        sources = [
            {
                "index": i + 1,
                "content": doc.page_content[:200],
                "source": doc.metadata.get("source", "Unknown"),
            }
            for i, doc in enumerate(docs)
        ]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"

        # Stream conversational answer
        for chunk in conversation.stream(
            req.question, session_id=req.session_id, search_query=search_query
        ):
            yield f"data: {json.dumps({'type': 'chunk', 'data': chunk}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/conversation/clear")
def clear_conversation(session_id: str = "default"):
    """Clear conversation history for a session."""
    conversation = _get_conversational_rag()
    conversation.clear_history(session_id)
    return {"status": "success", "message": f"Conversation cleared: {session_id}"}


@router.get("/conversation/history")
def get_history(session_id: str = "default"):
    """Get conversation history for a session."""
    conversation = _get_conversational_rag()
    return {"session_id": session_id, "messages": conversation.get_history(session_id)}


@router.post("/knowledge")
def build_knowledge(req: KnowledgeBaseRequest):
    """Build or rebuild the knowledge base from documents."""
    if not req.source_dir:
        req.source_dir = os.getenv("RAG_DOCS_DIR", "./data/docs")

    if not os.path.exists(req.source_dir):
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.source_dir}")

    try:
        global _pipeline, _conversational_rag, _kg
        pipe = _get_pipeline()
        with _state_lock:
            _kg = None  # invalidate old graph when KB changes
        # build_knowledge_base() 内部原子替换检索索引，重建期间旧索引保持可用
        num_chunks = pipe.build_knowledge_base(
            source=req.source_dir,
            collection_name=req.collection_name,
        )
        # Reset conversational RAG after rebuilding knowledge base
        with _state_lock:
            _conversational_rag = None
        return {
            "status": "success",
            "message": f"Knowledge base built: {num_chunks} chunks",
            "num_chunks": num_chunks,
            "collection_name": req.collection_name,
            "pipeline_stats": pipe.get_stats(),
        }
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        logger.exception("POST /rag/knowledge failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")



@router.get("/knowledge")
def get_knowledge_status():
    """Get knowledge base status (browser-friendly GET)."""
    try:
        pipe = _get_pipeline()
        stats = pipe.get_stats()
        stats["knowledge_base_loaded"] = pipe.vector_store is not None
        stats["docs_directory"] = os.getenv("RAG_DOCS_DIR", "./data/docs")
        return stats
    except Exception as e:
        return {"status": "not_initialized", "error": str(e)}

@router.post("/knowledge/upload")
def upload_documents(
    files: List[UploadFile] = File(...),
    collection_name: str = Form("rag_docs"),
):
    """Upload documents to docs directory and build knowledge base."""
    docs_dir = Path("./data/docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for file in files:
        # 防路径穿越: 只取文件名部分，拒绝目录分隔符
        raw_name = Path(file.filename or "").name
        if not raw_name or raw_name in (".", "..") or "/" in raw_name or "\\" in raw_name:
            raise HTTPException(status_code=400, detail=f"非法的文件名: {file.filename}")

        # 限制上传大小，防止内存/磁盘耗尽
        content = file.file.read(MAX_UPLOAD_SIZE + 1)
        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"文件过大: {raw_name} (上限 {MAX_UPLOAD_SIZE // (1024 * 1024)} MB)",
            )

        file_path = docs_dir / raw_name
        # Avoid overwriting: append a unique suffix if file exists
        if file_path.exists():
            stem, ext = file_path.stem, file_path.suffix
            file_path = docs_dir / f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
        with open(file_path, "wb") as f:
            f.write(content)
        saved_files.append(str(file_path))

    try:
        global _pipeline, _conversational_rag, _kg
        pipe = _get_pipeline()
        with _state_lock:
            _kg = None  # invalidate old graph when KB changes
        num_chunks = pipe.build_knowledge_base(
            source=str(docs_dir),
            collection_name=collection_name,
        )
        # Reset conversational RAG so it picks up new KB
        with _state_lock:
            _conversational_rag = None
        return {
            "status": "success",
            "message": f"Uploaded {len(saved_files)} files, indexed {num_chunks} chunks",
            "num_chunks": num_chunks,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("POST /rag/knowledge/upload failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.get("/stats")
def get_stats():
    """Get RAG Pipeline configuration and status."""
    pipe = _get_pipeline()
    stats = pipe.get_stats()
    stats["knowledge_base_loaded"] = pipe.vector_store is not None
    return stats

# ---- Agentic RAG Endpoints ----

@router.post("/agent")
def agent_rag(req: ChatRequest):
    """Agentic RAG: Self-RAG with reflection and multi-hop reasoning."""
    try:
        from rag_module.agent.rag_agent import RAGAgent
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(status_code=400, detail="Knowledge base not built.")
        agent = RAGAgent(pipeline=pipe)
        result = agent.run(req.question, top_k=req.top_k)
        return {
            "answer": result.answer,
            "reflection": result.reflection,
            "iterations": result.iterations,
            "sources": result.sources,
            "steps": [
                {"thought": s.thought, "action": s.action, "observation": s.observation[:200]}
                for s in result.steps
            ],
        }
    except Exception as e:
        logger.exception("POST /rag/agent failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.post("/agent/stream")
def agent_rag_stream(req: ChatRequest):
    """Agentic RAG streaming with reflection steps."""
    try:
        from rag_module.agent.rag_agent import RAGAgent
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(status_code=400, detail="Knowledge base not built.")
        agent = RAGAgent(pipeline=pipe)

        def event_stream():
            for event in agent.run_stream_sync(req.question, top_k=req.top_k):
                yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        logger.exception("POST /rag/agent/stream failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


# ---- Graph RAG Endpoints ----

_graph_building = False
_graph_progress = {"status": "idle", "processed": 0, "total": 0, "entities": 0, "relations": 0}

def _graph_fingerprint_path() -> Path:
    return Path("./rag_data") / "kg_fingerprints.json"

def _load_graph_fingerprints() -> dict:
    fp = _graph_fingerprint_path()
    if not fp.exists():
        return {}
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _save_graph_fingerprints(fingerprints: dict) -> None:
    fp = _graph_fingerprint_path()
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(fingerprints, ensure_ascii=False, indent=2), encoding="utf-8")

def _build_graph_background(max_chunks: int):
    global _kg, _kg_error, _graph_building, _graph_progress
    with _state_lock:
        _graph_building = True
        _graph_progress = {"status": "building", "processed": 0, "total": max_chunks, "entities": 0, "relations": 0}
    try:
        from rag_module.graph.knowledge_graph import KnowledgeGraph
        from rag_module.document import DocumentLoader, DocumentParser
        pipe = _get_pipeline()
        docs_dir = os.getenv("RAG_DOCS_DIR", "./data/docs")

        # 文件级增量: 对比指纹，只对新增/修改文件抽取实体
        fingerprints = {}
        for file_path in Path(docs_dir).glob("**/*"):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() in DocumentLoader.SUPPORTED_EXTENSIONS:
                fingerprints[str(file_path.resolve())] = file_path.stat().st_mtime
        old_fp = _load_graph_fingerprints()
        changed_files = {
            fp for fp, mtime in fingerprints.items()
            if old_fp.get(fp) != mtime
        }
        removed_files = set(old_fp) - set(fingerprints)

        with _state_lock:
            existing_kg = _kg

        if not changed_files and not removed_files and existing_kg is not None:
            with _state_lock:
                _graph_progress = {"status": "done", "processed": 0, "total": 0,
                                   "entities": existing_kg.graph.number_of_nodes(),
                                   "relations": existing_kg.graph.number_of_edges(),
                                   "skipped": True}
                logger.info("[KG] No file changes, graph up-to-date (%d nodes, %d edges)",
                            existing_kg.graph.number_of_nodes(), existing_kg.graph.number_of_edges())
            return

        kg = existing_kg if (existing_kg is not None and not removed_files) else KnowledgeGraph(llm_client=_get_llm_client())

        # 只加载变更文件并分块
        docs = []
        for fp in sorted(changed_files):
            try:
                docs.extend(DocumentLoader.load_file(fp))
            except Exception as e:
                logger.warning("[KG] Load failed %s: %s", fp, e)
        docs = DocumentParser.preprocess_documents(docs)
        chunks = pipe.splitter.split_documents(docs)
        limited = chunks[:max_chunks]

        with _state_lock:
            _graph_progress["total"] = len(limited)
        for i, doc in enumerate(limited):
            kg.add_document(doc)
            with _state_lock:
                _graph_progress["processed"] = i + 1
                _graph_progress["entities"] = kg.graph.number_of_nodes()
                _graph_progress["relations"] = kg.graph.number_of_edges()
        with _state_lock:
            _kg = kg
            _kg_error = None
            _graph_progress["status"] = "done"
            _graph_progress["entities"] = kg.graph.number_of_nodes()
            _graph_progress["relations"] = kg.graph.number_of_edges()
        # Wire the KG into the pipeline for graph-enhanced retrieval
        pipe.set_knowledge_graph(kg)
        logger.info("[KG] Build complete: %d entities, %d relations (incremental: %d changed files)",
                    kg.graph.number_of_nodes(), kg.graph.number_of_edges(), len(changed_files))
        _save_graph_fingerprints(fingerprints)
    except Exception as e:
        with _state_lock:
            _kg_error = str(e)
            _graph_progress["status"] = "error"
            _graph_progress["error"] = str(e)
        logger.exception("[KG] Build failed")
    finally:
        with _state_lock:
            _graph_building = False


@router.post("/graph/build")
def build_graph(max_chunks: int = 8):
    global _graph_building
    with _state_lock:
        if _graph_building:
            return {"status": "already_building", "progress": _graph_progress}
    import threading as _th
    t = _th.Thread(target=_build_graph_background, args=(max_chunks,), daemon=True)
    t.start()
    return {"status": "started", "message": f"Building graph from up to {max_chunks} chunks in background"}


@router.get("/graph/build/progress")
def get_build_progress():
    global _graph_progress
    with _state_lock:
        return dict(_graph_progress)


@router.get("/graph/entity/{entity_name}")
def get_entity(entity_name: str, depth: int = 1):
    """Get entity neighbors from knowledge graph."""
    global _kg
    with _state_lock:
        kg = _kg
    if kg is None:
        raise HTTPException(status_code=400, detail="Knowledge graph not built. Call POST /rag/graph/build first.")
    try:
        return kg.get_entity_neighbors(entity_name, depth=depth)
    except Exception as e:
        logger.exception("GET /rag/graph/entity failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.get("/graph/search")
def search_graph_entities(query: str, top_k: int = 10):
    """Search entities in knowledge graph."""
    global _kg
    with _state_lock:
        kg = _kg
    if kg is None:
        raise HTTPException(status_code=400, detail="Knowledge graph not built. Call POST /rag/graph/build first.")
    try:
        return {"query": query, "results": kg.search_entities(query, top_k=top_k)}
    except Exception as e:
        logger.exception("GET /rag/graph/search failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.get("/graph/stats")
def get_graph_stats():
    """Get knowledge graph statistics."""
    global _kg
    with _state_lock:
        kg = _kg
    if kg is None:
        return {"status": "not_built", "nodes": 0, "edges": 0,
                "hint": "Call POST /rag/graph/build first"}
    try:
        return {"status": "built", **kg.get_stats()}
    except Exception as e:
        logger.exception("GET /rag/graph/stats failed")
        return {"status": "error", "error": "内部错误，请查看服务端日志"}



@router.get("/graph/data")
def get_graph_data(query: str = ""):
    """Export full knowledge graph data in vis-network format.

    If query is provided, returns subgraph around matching entities.
    This is the primary endpoint for the interactive force-directed graph.
    """
    global _kg
    with _state_lock:
        kg = _kg
    if kg is None:
        return {"nodes": [], "edges": [], "node_count": 0, "edge_count": 0,
                "status": "not_built",
                "hint": "Call POST /rag/graph/build first"}
    try:
        return kg.export_vis_data(query=query if query else None)
    except Exception as e:
        logger.exception("GET /rag/graph/data failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.get("/graph/subgraph/{entity_name}")
def get_subgraph(entity_name: str):
    """Get subgraph around a specific entity for interactive exploration.

    Returns vis-network compatible nodes + edges for 1-hop neighborhood.
    """
    global _kg
    with _state_lock:
        kg = _kg
    if kg is None:
        raise HTTPException(status_code=400,
                            detail="Knowledge graph not built. Call POST /rag/graph/build first.")
    try:
        return kg.export_vis_data(query=entity_name)
    except Exception as e:
        logger.exception("GET /rag/graph/subgraph failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")

# ---- Graph-Enhanced RAG Chat ----

@router.post("/graph/chat/stream")
def graph_chat_stream(req: ChatRequest):
    """Graph-enhanced RAG Q&A (SSE streaming).

    Uses the knowledge graph to expand context beyond pure vector retrieval.
    Requires the knowledge graph to be built first (POST /rag/graph/build).
    """
    pipe = _get_pipeline()
    with _state_lock:
        kg = _kg
    if kg is None:
        raise HTTPException(status_code=400, detail="Knowledge graph not built. Call POST /rag/graph/build first.")
    if pipe.vector_store is None:
        try:
            pipe.load_knowledge_base()
        except Exception:
            raise HTTPException(status_code=400, detail="Knowledge base not built.")

    # Ensure the pipeline has the latest KG
    pipe.set_knowledge_graph(kg)

    def event_stream():
        docs = pipe.retrieve(req.question, top_k=req.top_k)
        sources = [
            {
                "index": i + 1,
                "content": doc.page_content[:200],
                "source": doc.metadata.get("source", "Unknown"),
            }
            for i, doc in enumerate(docs)
        ]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"

        extra_context = pipe._get_graph_context(req.question, docs)
        if extra_context:
            yield f"data: {json.dumps({'type': 'graph_context', 'data': extra_context[:500]}, ensure_ascii=False)}\n\n"

        for chunk in pipe.generator.generate_stream(req.question, docs, extra_context=extra_context):
            yield f"data: {json.dumps({'type': 'chunk', 'data': chunk}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

# ---- Evaluation Endpoints ----

class EvalBenchmarkRequest(BaseModel):
    """Request body for running the built-in benchmark."""
    top_k: int = 5
    k_values: List[int] = [1, 3, 5]


class EvalCustomRequest(BaseModel):
    """Custom evaluation with user-provided ground-truth QA pairs."""
    test_cases: List[dict]  # [{"question": "...", "ground_truth": "...", "relevant_keywords": ["kw1", ...]}]
    top_k: int = 5
    k_values: List[int] = [1, 3, 5]


@router.post("/eval/run")
def run_evaluation():
    """Run retrieval evaluation on the loaded knowledge base.

    Generates test queries from document content (first sentence of chunks)
    and measures retrieval latency and result distribution. When ground truth
    annotations are not available, metrics focus on observable characteristics:
    latency, documents-per-query, source diversity, and chunk overlap patterns.
    """
    try:
        import time
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(status_code=400, detail="Knowledge base not built.")

        # 1. Generate test queries from actual document content
        docs_dir = os.getenv("RAG_DOCS_DIR", "./data/docs")
        from rag_module.document import DocumentLoader, DocumentParser
        all_docs = DocumentLoader.load_directory(docs_dir)
        all_docs = DocumentParser.preprocess_documents(all_docs)
        all_chunks = pipe.splitter.split_documents(all_docs)

        # Pick up to 10 diverse queries from different documents
        queries = []
        seen_sources = set()
        for chunk in all_chunks:
            src = chunk.metadata.get("source", "")
            if src not in seen_sources and len(queries) < 10:
                text = chunk.page_content.strip()
                first_sent = text.split("。")[0].split(".")[0][:100]
                if len(first_sent) > 10:
                    queries.append(first_sent)
                    seen_sources.add(src)

        if not queries:
            queries = ["aeronomy", "atmospheric measurement", "particle size distribution"]

        # 2. Run retrieval for each query
        query_results = []
        total_latency = 0.0
        total_docs = 0
        all_sources = set()

        for q in queries:
            t0 = time.time()
            docs = pipe.retrieve(q, top_k=5)
            elapsed = time.time() - t0
            total_latency += elapsed
            total_docs += len(docs)
            for d in docs:
                all_sources.add(d.metadata.get("source", "unknown"))

            query_results.append({
                "query": q,
                "latency_ms": round(elapsed * 1000, 1),
                "docs_returned": len(docs),
                "top_source": docs[0].metadata.get("source", "unknown").split("/")[-1][:60] if docs else "none",
            })

        avg_latency = (total_latency / len(queries)) * 1000 if queries else 0

        return {
            "status": "success",
            "num_queries": len(queries),
            "avg_latency_ms": round(avg_latency, 1),
            "avg_docs_per_query": round(total_docs / len(queries), 1) if queries else 0,
            "unique_sources_touched": len(all_sources),
            "query_results": query_results,
            "note": "For Hit Rate / MRR / NDCG metrics, provide ground-truth "
                    "annotations via RAGEvaluator.evaluate_retrieval().",
        }
    except Exception as e:
        logger.exception("POST /rag/eval/run failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.get("/eval/report")
def get_eval_report():
    """Get evaluation report -- shows KB status and available eval tools."""
    pipe = _get_pipeline()
    kb_loaded = pipe is not None and pipe.vector_store is not None
    return {
        "status": "ready",
        "kb_loaded": kb_loaded,
        "message": "Run POST /rag/eval/run to measure retrieval performance on your documents.",
        "available_metrics": [
            "Retrieval latency (avg ms per query)",
            "Documents per query",
            "Source diversity (unique sources touched)",
            "Hit Rate, MRR, NDCG, Precision, Recall (requires ground truth)",
            "Generation faithfulness & relevance (via RAGEvaluator LLM-as-judge)",
        ],
    }


@router.post("/eval/benchmark")
def run_eval_benchmark(req: EvalBenchmarkRequest):
    """Run the built-in RAG benchmark with real metrics.

    Uses BUILTIN_RAG_QA test cases. For each question:
    - Retrieves top-k documents
    - Computes keyword-based Hit Rate and MRR (answer keywords found in retrieved docs)
    - Generates an answer and scores faithfulness via LLM-as-judge

    Returns Hit Rate@k, MRR@k, avg faithfulness, avg latency.
    """
    import time
    from rag_module.evaluation.evaluator import RAGEvaluator, BUILTIN_RAG_QA
    from rag_module.evaluation.metrics import hit_rate, mrr

    try:
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(status_code=400, detail="Knowledge base not built.")

        llm = _get_llm_client()
        evaluator = RAGEvaluator(pipeline=pipe, llm_client=llm, llm_model=os.getenv("RAG_LLM_MODEL", "deepseek-v4-flash-ascend"))

        # Build test data: extract keywords from ground truth answers
        test_questions = [item["question"] for item in BUILTIN_RAG_QA]
        ground_truths = [item["answer"] for item in BUILTIN_RAG_QA]

        # For keyword-based relevance: split ground truth into key terms
        relevant_keyword_sets = []
        for gt in ground_truths:
            # Extract meaningful keywords (lowercase, length > 3)
            words = [w.lower().strip(".,;()") for w in gt.split()]
            keywords = [w for w in words if len(w) > 3]
            relevant_keyword_sets.append(keywords)

        # Run retrieval for each question
        retrieved_doc_ids = []  # [[doc_content_id, ...], ...]
        per_question = []
        total_retrieval_ms = 0.0

        for i, q in enumerate(test_questions):
            t0 = time.time()
            docs = pipe.retrieve(q, top_k=req.top_k)
            elapsed = (time.time() - t0) * 1000
            total_retrieval_ms += elapsed

            # Use doc content prefix as ID for matching
            doc_ids = [d.page_content[:100] for d in docs]
            retrieved_doc_ids.append(doc_ids)

            # Check keyword hits in retrieved docs
            keywords = relevant_keyword_sets[i]
            doc_text = " ".join(d.page_content.lower() for d in docs)
            keyword_hits = [kw for kw in keywords if kw in doc_text]
            hit = len(keyword_hits) > 0

            # Find rank of first keyword hit
            first_hit_rank = 0
            for rank, d in enumerate(docs, start=1):
                dl = d.page_content.lower()
                if any(kw in dl for kw in keywords):
                    first_hit_rank = rank
                    break

            per_question.append({
                "question": q,
                "ground_truth": ground_truths[i][:200],
                "retrieval_ms": round(elapsed, 1),
                "docs_returned": len(docs),
                "keyword_hit": hit,
                "keywords_found": keyword_hits[:5],
                "first_hit_rank": first_hit_rank,
            })

        # Build relevant_doc_ids for metric computation:
        # A doc is "relevant" if it contains any ground-truth keyword
        relevant_doc_ids = []
        for i, q in enumerate(test_questions):
            keywords = relevant_keyword_sets[i]
            relevant = []
            for doc_id in retrieved_doc_ids[i]:
                if any(kw in doc_id.lower() for kw in keywords):
                    relevant.append(doc_id)
            relevant_doc_ids.append(relevant if relevant else ["__no_match__"])

        # Compute metrics at each k
        metrics = {}
        for k in req.k_values:
            metrics[f"hit_rate@{k}"] = round(hit_rate(retrieved_doc_ids, relevant_doc_ids, k=k), 4)
            metrics[f"mrr@{k}"] = round(mrr(retrieved_doc_ids, relevant_doc_ids, k=k), 4)

        avg_retrieval_ms = total_retrieval_ms / len(test_questions) if test_questions else 0

        # Run generation evaluation (faithfulness) on a subset for speed
        gen_results = {"avg_faithfulness": None, "avg_relevance": None}
        try:
            qa_pairs = [
                {"question": test_questions[i], "ground_truth": ground_truths[i]}
                for i in range(min(3, len(test_questions)))
            ]
            gen_report = evaluator.evaluate_generation(qa_pairs)
            gen_data = gen_report.generation
            if gen_data:
                gen_results = {
                    "avg_faithfulness": round(gen_data.get("faithfulness", 0), 4),
                    "avg_relevance": round(gen_data.get("answer_relevance", 0), 4),
                }
        except Exception as e:
            logger.warning("[Eval] Generation evaluation failed: %s", e)
            gen_results = {"avg_faithfulness": None, "avg_relevance": None, "error": str(e)}

        return {
            "status": "success",
            "num_test_questions": len(test_questions),
            "retrieval_metrics": metrics,
            "avg_retrieval_ms": round(avg_retrieval_ms, 1),
            "generation_quality": gen_results,
            "per_question": per_question,
            "note": "Hit Rate and MRR use keyword overlap between ground-truth answers and retrieved docs. "
                    "Faithfulness scored by LLM-as-judge on 3 samples.",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("POST /rag/eval/benchmark failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")


@router.post("/eval/custom")
def run_eval_custom(req: EvalCustomRequest):
    """Custom evaluation with user-provided ground-truth QA pairs.

    Request body:
        test_cases: [{"question": "...", "ground_truth": "...", "relevant_keywords": ["kw1", ...]}]

    Returns Hit Rate@k, MRR@k, faithfulness, relevance.
    """
    import time
    from rag_module.evaluation.metrics import hit_rate, mrr, evaluate_all

    try:
        pipe = _get_pipeline()
        if pipe.vector_store is None:
            try:
                pipe.load_knowledge_base()
            except Exception:
                raise HTTPException(status_code=400, detail="Knowledge base not built.")

        if not req.test_cases:
            raise HTTPException(status_code=400, detail="test_cases must not be empty")

        llm = _get_llm_client()
        from rag_module.evaluation.evaluator import RAGEvaluator
        evaluator = RAGEvaluator(pipeline=pipe, llm_client=llm, llm_model=os.getenv("RAG_LLM_MODEL", "deepseek-v4-flash-ascend"))

        test_questions = [tc["question"] for tc in req.test_cases]
        ground_truths = [tc.get("ground_truth", "") for tc in req.test_cases]
        keyword_sets = [tc.get("relevant_keywords", []) for tc in req.test_cases]

        retrieved_doc_ids = []
        relevant_doc_ids = []
        per_question = []
        total_ms = 0.0

        for i, q in enumerate(test_questions):
            t0 = time.time()
            docs = pipe.retrieve(q, top_k=req.top_k)
            elapsed = (time.time() - t0) * 1000
            total_ms += elapsed

            doc_ids = [d.page_content[:100] for d in docs]
            retrieved_doc_ids.append(doc_ids)

            keywords = keyword_sets[i] if keyword_sets[i] else ground_truths[i].split()[:5]
            keywords = [kw.lower().strip(".,;()") for kw in keywords if len(kw) > 2]

            relevant = []
            for doc_id in doc_ids:
                if any(kw in doc_id.lower() for kw in keywords):
                    relevant.append(doc_id)
            relevant_doc_ids.append(relevant if relevant else ["__no_match__"])

            first_hit_rank = 0
            for rank, d in enumerate(docs, start=1):
                if any(kw in d.page_content.lower() for kw in keywords):
                    first_hit_rank = rank
                    break

            per_question.append({
                "question": q,
                "retrieval_ms": round(elapsed, 1),
                "first_hit_rank": first_hit_rank,
                "docs_returned": len(docs),
            })

        # Compute metrics
        results = {}
        for k in req.k_values:
            results[f"hit_rate@{k}"] = round(hit_rate(retrieved_doc_ids, relevant_doc_ids, k=k), 4)
            results[f"mrr@{k}"] = round(mrr(retrieved_doc_ids, relevant_doc_ids, k=k), 4)

        # Generation evaluation
        gen_results = {}
        try:
            qa_pairs = [
                {"question": test_questions[i], "ground_truth": ground_truths[i]}
                for i in range(len(test_questions))
            ]
            gen_report = evaluator.evaluate_generation(qa_pairs)
            gen_data = gen_report.generation
            if gen_data:
                gen_results = {
                    "avg_faithfulness": round(gen_data.get("faithfulness", 0), 4),
                    "avg_relevance": round(gen_data.get("answer_relevance", 0), 4),
                }
        except Exception as e:
            gen_results = {"error": str(e)}

        return {
            "status": "success",
            "num_test_cases": len(test_questions),
            "retrieval_metrics": results,
            "avg_retrieval_ms": round(total_ms / len(test_questions), 1) if test_questions else 0,
            "generation_quality": gen_results,
            "per_question": per_question,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("POST /rag/eval/custom failed")
        raise HTTPException(status_code=500, detail="内部错误，请查看服务端日志")
