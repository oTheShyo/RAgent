"""Graph RAG -- Knowledge graph construction and graph-enhanced retrieval.

面试亮点:
- 实体关系抽取 (Entity and Relation Extraction)
- 知识图谱构建 (Knowledge Graph Construction)
- 图增强检索 (Graph-enhanced Retrieval): 向量检索 + 图谱遍历
- 使用 NetworkX 构建和查询图

参考:
- Microsoft GraphRAG
- NebulaGraph + LLM 方案
"""
from .knowledge_graph import KnowledgeGraph, GraphRetriever

__all__ = ["KnowledgeGraph", "GraphRetriever"]
