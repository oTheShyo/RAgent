"""Knowledge Graph -- Entity-relation extraction and graph-based retrieval.

Aligned with LightRAG / GraphRAG patterns:
1. LLM-driven entity & relation extraction from documents
2. NetworkX graph construction with typed nodes and edges
3. Graph-enhanced retrieval: vector search + graph neighbor expansion
4. Vis-network export for interactive force-directed visualization
5. Subgraph exploration around entities

Architecture:
    Documents -> LLM Entity Extraction -> Knowledge Graph (NetworkX)
                                               |
    User Query -> Entity Search -> Graph -> Vis-Network Visualization
                                               |
    Vector Search -> Entities -> Graph Expansion -> Enhanced Context
"""
from __future__ import annotations

import html
import json
import os
import logging
import json
import os
import re
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)



# ---- Entity type definitions (aligned with LightRAG / scientific domain) ----

ENTITY_TYPES = [
    "INSTRUMENT",    # measurement devices, spectrometers, sensors
    "METHOD",        # techniques, algorithms, procedures
    "PARAMETER",     # physical quantities, variables, settings
    "MATERIAL",      # substances, samples, compounds
    "CONCEPT",       # abstract ideas, theories, frameworks
    "METRIC",        # measurements, units, performance indicators
    "PHENOMENON",    # observable effects, behaviors
    "ORGANIZATION",  # institutions, labs, companies
    "PERSON",        # authors, researchers
    "OTHER",
]

# Color palette for vis-network (aligned with entity types)
ENTITY_COLORS = {
    "INSTRUMENT":    "#e6194b",
    "METHOD":        "#3cb44b",
    "PARAMETER":     "#ffe119",
    "MATERIAL":      "#4363d8",
    "CONCEPT":       "#f58231",
    "METRIC":        "#911eb4",
    "PHENOMENON":    "#42d4f4",
    "ORGANIZATION":  "#f032e6",
    "PERSON":        "#bfef45",
    "OTHER":         "#a9a9a9",
}

# ---- Improved extraction prompt (bilingual, domain-aware) ----

ENTITY_EXTRACTION_PROMPT = """你是一个科学文献知识抽取专家。从以下文本中提取关键实体和它们之间的关系。
严格只返回 JSON, 不要包含任何 markdown 标记、代码块或解释文字。

文本:
%s

规则:
1. 提取有科学意义的实体: 仪器/设备(INSTRUMENT), 方法/技术(METHOD), 参数/变量(PARAMETER),
   材料/物质(MATERIAL), 概念/理论(CONCEPT), 度量/单位(METRIC),
   现象/效应(PHENOMENON), 机构(ORGANIZATION), 人物(PERSON), 其他(OTHER).
2. 每个实体必须包含 "name"(使用原文语言,简短规范形式)和 "type"(上述类型之一).
3. 关系以三元组形式提取: {{"subject", "predicate", "object"}}.
   谓语使用简洁动词: measures(测量), uses(使用), contains(包含), depends_on(依赖),
   produces(产生), consists_of(由...组成), is_a(是一种), part_of(是...的一部分), relates_to(相关).
4. 只提取文本中明确出现的实体和关系, 不要编造.
5. 最多提取 15 个实体和 15 个关系.
6. 实体名称保持原文语言, 英文实体保留英文, 中文实体保留中文.

返回 JSON 格式(严格只返回 JSON):
{{"entities": [{{"name": "实体名称", "type": "实体类型"}}], "relations": [{{"subject": "主体", "predicate": "关系", "object": "客体"}}]}}

现在开始提取, 只返回 JSON:"""


class KnowledgeGraph:
    """Knowledge graph manager -- entity extraction, graph construction, vis-network export."""

    def __init__(self, llm_client=None, llm_model=None):
        self.llm_client = llm_client
        self.llm_model = llm_model or os.getenv("RAG_LLM_MODEL", "deepseek-v4-flash-ascend")
        self.graph = nx.DiGraph()
        self._entity_index: Dict[str, Set[str]] = defaultdict(set)
        self._entity_descriptions: Dict[str, str] = {}
        self._num_docs_processed = 0

    # ---- Document processing ----

    def add_document(self, document: Document) -> dict:
        """Extract entities and relations from a single document chunk."""
        text = document.page_content[:4000]
        source = document.metadata.get("source", "unknown")
        entities, relations = self._extract_entities_relations(text)

        for ent in entities:
            ent_name = ent.get("name", "").strip()
            ent_type = ent.get("type", "OTHER")
            if ent_name and len(ent_name) >= 2:
                self.graph.add_node(ent_name, type=ent_type, source=source)
                self._entity_index[ent_name.lower()].add(ent_name)
                if ent_name not in self._entity_descriptions:
                    ctx = text[:300].replace("\n", " ")
                    self._entity_descriptions[ent_name] = ctx

        for rel in relations:
            subj = rel.get("subject", "").strip()
            pred = rel.get("predicate", "").strip()
            obj = rel.get("object", "").strip()
            if subj and pred and obj:
                # Ensure both entities exist as nodes (add placeholder if missing)
                for name in [subj, obj]:
                    if name not in self.graph:
                        self.graph.add_node(name, type="OTHER", source=source)
                        self._entity_index[name.lower()].add(name)
                self.graph.add_edge(subj, obj, predicate=pred, source=source)

        self._num_docs_processed += 1
        return {
            "entities": entities, "relations": relations,
            "entity_count": len(entities), "relation_count": len(relations),
        }

    def add_documents(self, documents: List[Document]) -> dict:
        """Batch-add documents to the graph."""
        total_e, total_r = 0, 0
        for i, doc in enumerate(documents):
            r = self.add_document(doc)
            total_e += r["entity_count"]
            total_r += r["relation_count"]
        return {
            "documents_processed": len(documents),
            "total_entities": total_e,
            "total_relations": total_r,
            "graph_nodes": self.graph.number_of_nodes(),
            "graph_edges": self.graph.number_of_edges(),
        }

    # ---- Graph query ----

    def get_entity_neighbors(self, entity_name: str, depth: int = 1, max_depth: int = 3) -> dict:
        """Get neighbors of an entity up to given depth (BFS)."""
        depth = max(1, min(depth, max_depth))
        matched = self._find_entity(entity_name)
        if not matched:
            return {"entity": entity_name, "neighbors": [], "subgraph_size": 0, "error": "Entity not found"}

        visited: Set[str] = set()
        neighbors: List[dict] = []
        queue = deque([(matched, 0)])
        visited.add(matched)

        while queue:
            current, d = queue.popleft()
            if d >= depth:
                continue
            for successor in self.graph.successors(current):
                edge_data = self.graph.get_edge_data(current, successor) or {}
                pred = edge_data.get("predicate", "related_to")
                node_data = self.graph.nodes.get(successor, {})
                neighbors.append({
                    "name": successor,
                    "type": node_data.get("type", "OTHER"),
                    "relation": f"{current} -[{pred}]-> {successor}",
                })
                if successor not in visited:
                    visited.add(successor)
                    queue.append((successor, d + 1))
            for predecessor in self.graph.predecessors(current):
                edge_data = self.graph.get_edge_data(predecessor, current) or {}
                pred = edge_data.get("predicate", "related_to")
                node_data = self.graph.nodes.get(predecessor, {})
                neighbors.append({
                    "name": predecessor,
                    "type": node_data.get("type", "OTHER"),
                    "relation": f"{predecessor} -[{pred}]-> {current}",
                })
                if predecessor not in visited:
                    visited.add(predecessor)
                    queue.append((predecessor, d + 1))

        return {"entity": matched, "neighbors": neighbors[:20], "subgraph_size": len(visited)}

    def search_entities(self, query: str, top_k: int = 10) -> List[dict]:
        """Fuzzy search entities by name substring match."""
        results = []
        ql = query.lower()
        for node in self.graph.nodes():
            nl = node.lower()
            if ql in nl or nl in ql:
                nd = self.graph.nodes[node]
                results.append({
                    "name": node,
                    "type": nd.get("type", "OTHER"),
                    "degree": self.graph.degree(node),
                    "source": nd.get("source", "unknown"),
                })
        results.sort(key=lambda x: x["degree"], reverse=True)
        return results[:top_k]

    def get_stats(self) -> dict:
        """Get graph statistics for display."""
        type_counts: Dict[str, int] = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            type_counts[data.get("type", "OTHER")] += 1
        degrees = sorted(self.graph.degree(), key=lambda x: x[1], reverse=True)[:5]
        top = [
            {"name": node, "degree": deg, "type": self.graph.nodes[node].get("type", "OTHER")}
            for node, deg in degrees
        ]
        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "documents_processed": self._num_docs_processed,
            "entity_types": dict(type_counts),
            "top_entities": top,
        }

    # ---- Persistence ----

    def save(self, filepath: str) -> None:
        """Persist graph to JSON file."""
        data = {
            "nodes": [{"id": n, **self.graph.nodes[n]} for n in self.graph.nodes()],
            "edges": [
                {"source": u, "target": v, **self.graph.edges[u, v]}
                for u, v in self.graph.edges()
            ],
            "descriptions": self._entity_descriptions,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str) -> None:
        """Load graph from JSON file."""
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        self.graph.clear()
        self._entity_index.clear()
        for node in data.get("nodes", []):
            nid = node.pop("id")
            self.graph.add_node(nid, **node)
            self._entity_index[nid.lower()].add(nid)
        for edge in data.get("edges", []):
            src = edge.pop("source")
            tgt = edge.pop("target")
            self.graph.add_edge(src, tgt, **edge)
        self._entity_descriptions = data.get("descriptions", {})

    # ---- Vis-Network export ----

    def export_vis_data(self, query: Optional[str] = None) -> dict:
        """Export graph in vis-network compatible format.

        Returns {nodes: [{id, label, group, color, title, value, font}],
                 edges: [{from, to, label, arrows, title}]}

        If query is provided, returns subgraph around matching entities.
        """
        if query:
            return self._export_subgraph_vis(query)
        return self._export_full_vis()

    def _export_full_vis(self) -> dict:
        """Export entire graph for vis-network force-directed layout."""
        nodes = []
        edges = []

        for node in self.graph.nodes():
            nd = self.graph.nodes[node]
            etype = nd.get("type", "OTHER")
            color = ENTITY_COLORS.get(etype, ENTITY_COLORS["OTHER"])
            desc = self._entity_descriptions.get(node, "")[:120]
            degree = self.graph.degree(node)
            size = min(15 + degree * 3, 40)

            nodes.append({
                "id": node,
                "label": node[:50],
                "group": etype,
                "color": {"background": color, "border": "#333333"},
                "title": f"<b>{html.escape(node)}</b>\nType: {html.escape(etype)}\nDegree: {degree}\n{html.escape(desc)}",
                "value": size,
                "font": {"size": max(11, min(14 - len(node) // 12, 14))},
            })

        for u, v, data in self.graph.edges(data=True):
            pred = data.get("predicate", "related_to")
            edges.append({
                "from": u,
                "to": v,
                "label": pred[:25],
                "arrows": "to",
                "title": f"{html.escape(u)} &rarr; {html.escape(pred)} &rarr; {html.escape(v)}",
            })

        return {
            "nodes": nodes, "edges": edges,
            "node_count": len(nodes), "edge_count": len(edges),
        }

    def _export_subgraph_vis(self, query: str) -> dict:
        """Export subgraph around entities matching query."""
        matched = self.search_entities(query, top_k=5)
        if not matched:
            return {"nodes": [], "edges": [], "node_count": 0, "edge_count": 0, "query": query}

        seed_names = {m["name"] for m in matched}
        sub_nodes: Set[str] = set()

        for name in seed_names:
            sub_nodes.add(name)
            for succ in self.graph.successors(name):
                sub_nodes.add(succ)
            for pred in self.graph.predecessors(name):
                sub_nodes.add(pred)

        nodes = []
        edges = []
        visited_edges = set()

        for node in sub_nodes:
            if node not in self.graph:
                continue
            nd = self.graph.nodes[node]
            etype = nd.get("type", "OTHER")
            color = ENTITY_COLORS.get(etype, ENTITY_COLORS["OTHER"])
            is_seed = node in seed_names
            desc = self._entity_descriptions.get(node, "")[:100]
            degree = self.graph.degree(node)

            nodes.append({
                "id": node,
                "label": node[:50],
                "group": etype,
                "color": {
                    "background": color,
                    "border": "#ff6600" if is_seed else "#333333",
                },
                "borderWidth": 3 if is_seed else 1,
                "title": f"<b>{html.escape(node)}</b>\nType: {html.escape(etype)}\nDegree: {degree}\n{html.escape(desc)}",
                "value": 30 if is_seed else 18,
                "font": {"size": 13 if is_seed else 11},
            })

        for u, v, data in self.graph.edges(data=True):
            if u in sub_nodes and v in sub_nodes:
                ek = (u, v)
                if ek in visited_edges:
                    continue
                visited_edges.add(ek)
                pred = data.get("predicate", "related_to")
                edges.append({
                    "from": u,
                    "to": v,
                    "label": pred[:25],
                    "arrows": "to",
                    "title": f"{html.escape(u)} &rarr; {html.escape(pred)} &rarr; {html.escape(v)}",
                })

        return {
            "nodes": nodes, "edges": edges,
            "node_count": len(nodes), "edge_count": len(edges),
            "query": query,
            "matched_entities": list(seed_names),
        }

    # ---- Internal helpers ----

    def _extract_entities_relations(self, text: str) -> Tuple[List, List]:
        """Call LLM to extract entities and relations from text."""
        if not self.llm_client:
            return [], []
        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": ENTITY_EXTRACTION_PROMPT % (text,)}],
                temperature=0,
                max_tokens=2000,
                timeout=60,
            )
            raw = resp.choices[0].message.content.strip()
            if not raw:
                logger.warning("LLM returned empty response")
                return [], []
            # Strip markdown code fences
            if "```" in raw:
                parts = raw.split("```")
                raw = parts[1] if len(parts) >= 2 else parts[0]
                if raw.startswith("json"):
                    raw = raw[4:]
            # Extract JSON object if wrapped in other text
            if not raw.strip().startswith("{"):
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    raw = match.group(0)
            data = json.loads(raw)
            logger.info("Extracted %d entities, %d relations", len(data.get('entities', [])), len(data.get('relations', [])))
            return data.get("entities", []), data.get("relations", [])
        except Exception as e:
            logger.warning("Entity extraction failed: %s", e, exc_info=True)
            return [], []

    def _find_entity(self, name: str) -> Optional[str]:
        """Find entity by exact or fuzzy name match."""
        nl = name.lower()
        if name in self.graph:
            return name
        if nl in self._entity_index:
            return next(iter(self._entity_index[nl]))
        for node in self.graph.nodes():
            if nl in node.lower():
                return node
        return None


class GraphRetriever:
    """Graph-enhanced retriever -- vector search + knowledge graph expansion.

    Aligned with LightRAG''s graph retrieval pattern:
    1. Extract query entities from vector search results
    2. Expand via graph neighbors
    3. Format as structured context for LLM generation
    """

    def __init__(self, knowledge_graph: KnowledgeGraph, llm_client=None, max_graph_context: int = 1000):
        self.kg = knowledge_graph
        self.llm_client = llm_client or knowledge_graph.llm_client
        self.max_graph_context = max_graph_context

    def enhance_retrieval(self, query: str, vector_docs: List[Document], top_k_graph: int = 5) -> str:
        """Enhance vector retrieval results with graph context."""
        related_entities = self._extract_query_entities(query, vector_docs)
        all_neighbors: List[dict] = []
        for entity in related_entities[:top_k_graph]:
            result = self.kg.get_entity_neighbors(entity, depth=1)
            all_neighbors.extend(result.get("neighbors", [])[:3])

        seen = set()
        unique = []
        for n in all_neighbors:
            key = n["relation"]
            if key not in seen:
                seen.add(key)
                unique.append(n)

        if not unique:
            return ""

        elines = []
        rlines = []
        for n in unique[:10]:
            elines.append(f"- {n['name']} (type: {n['type']})")
            rlines.append(f"- {n['relation']}")

        ctx = (
            "\n\n## Knowledge Graph Context\n\n"
            "Related entities:\n" + "\n".join(elines) +
            "\n\nRelations:\n" + "\n".join(rlines) + "\n"
        )
        return ctx[:self.max_graph_context]

    def _extract_query_entities(self, query: str, docs: List[Document]) -> List[str]:
        """Find graph entities relevant to the query and retrieved docs."""
        candidates: Set[str] = set()
        for entity in self.kg.search_entities(query, top_k=3):
            candidates.add(entity["name"])
        for doc in docs[:3]:
            dt = doc.page_content
            for node in list(self.kg.graph.nodes())[:200]:
                if node in dt and len(node) > 1:
                    candidates.add(node)
                if len(candidates) >= 10:
                    break
            if len(candidates) >= 10:
                break
        return list(candidates)[:10]
