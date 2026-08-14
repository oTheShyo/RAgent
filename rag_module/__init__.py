"""
RAG Module -- 模块化 RAG 系统

本模块提供完整的 RAG (Retrieval-Augmented Generation) 能力:
- document/    文档加载与分块
- embedding/   嵌入模型抽象
- retrieval/   检索策略（向量、BM25、混合、重排序）
- generation/  流式生成
- graph/       知识图谱构建与检索
- chains/      LCEL RAG 链与会话记忆
- agent/       自反思 RAG Agent
- evaluation/  检索与生成质量评估

设计原则:
1. 每个子模块可独立使用和测试
2. 检索融合算法手写展示底层理解
3. 中文文档优先支持
4. API 通过 FastAPI 暴露，前端为 SPA 单页应用
"""
__version__ = "0.1.0"
