"""Agentic RAG -- Self-reflective agent with tool use and answer verification.

面试亮点:
- ReAct (Reasoning + Acting) 模式实现
- 自反思 (Self-Reflection): Agent 对检索结果评分、对答案自我批评
- 多跳推理 (Multi-hop): 复杂问题自动拆解为多步检索
- 工具使用 (Tool Use): 搜索引擎、计算器、数据库查询
"""
from .rag_agent import RAGAgent, create_rag_agent

__all__ = ["RAGAgent", "create_rag_agent"]
