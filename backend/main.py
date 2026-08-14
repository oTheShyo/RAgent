"""
RAgent -- RAG Knowledge Assistant FastAPI Server

Start: uv run uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
# Reload trigger: 1786539135.4088144
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("data/docs", exist_ok=True)
    os.makedirs("rag_data", exist_ok=True)
    # Auto-load KB on startup
    try:
        from backend.server.rag_routes import _auto_load_on_startup
        _auto_load_on_startup()
    except Exception:
        logger.exception("Startup KB auto-load failed")
    yield


app = FastAPI(
    title="RAgent - RAG Knowledge Assistant",
    description="Enterprise RAG system: LCEL chain, hybrid retrieval (vector + BM25), conversational RAG, streaming generation",
    version="0.1.0",
    lifespan=lifespan,
)

# 前端与 API 同源部署，无需跨域；仅对本地开发端口放开 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from backend.server.rag_routes import router as rag_router
app.include_router(rag_router)

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="frontend_static")

@app.get("/", response_class=HTMLResponse)
async def serve_chat():
    index_path = frontend_dir / "rag_chat" / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h2>Frontend index.html not found</h2>", status_code=404)
    return HTMLResponse(
        index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "RAgent"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
