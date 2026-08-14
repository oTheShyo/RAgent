"""RAG Evaluator -- Multi-dimensional quality assessment for RAG systems.

Interview value:
1. RAGAS-style multi-metric evaluation: faithfulness, relevance, context precision
2. Dual assessment: retrieval quality + generation quality
3. Automated benchmark: pre-defined QA pairs for auto-evaluation
4. Evaluation report: printable, comparable

References:
- RAGAS (https://github.com/explodinggradients/ragas)
- LangSmith Evaluation
- TruLens
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from .metrics import hit_rate, mrr, ndcg, precision_at_k, recall_at_k, evaluate_all


@dataclass
class EvalReport:
    """Evaluation report data class."""
    retrieval: Dict[str, Any] = field(default_factory=dict)
    generation: Dict[str, Any] = field(default_factory=dict)
    latency: Dict[str, float] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "retrieval": self.retrieval,
            "generation": self.generation,
            "latency": self.latency,
            "summary": self.summary,
        }

    def print_summary(self):
        print("=" * 60)
        print("  RAG Evaluation Report")
        print("=" * 60)
        if self.retrieval:
            print("\nRetrieval Metrics:")
            for metric, values in self.retrieval.items():
                if isinstance(values, dict):
                    for k, v in values.items():
                        print(f"  {metric}@{k}: {v:.4f}")
                else:
                    print(f"  {metric}: {values:.4f}")
        if self.generation:
            print("\nGeneration Metrics:")
            for k, v in self.generation.items():
                print(f"  {k}: {v:.4f}")
        if self.latency:
            print("\nLatency:")
            for k, v in self.latency.items():
                print(f"  {k}: {v*1000:.1f}ms")


class RAGEvaluator:
    """RAG system evaluator for retrieval quality, generation quality, and latency."""

    def __init__(
        self,
        pipeline=None,
        llm_client=None,
        llm_model: Optional[str] = None,
    ):
        self.pipeline = pipeline
        self.llm_client = llm_client
        self.llm_model = llm_model or "gpt-3.5-turbo"

    def evaluate_retrieval(
        self,
        test_questions: List[str],
        relevant_doc_ids: Optional[List[List[str]]] = None,
        relevance_scores: Optional[List[Dict[str, float]]] = None,
        top_k: int = 5,
        k_values: List[int] = [1, 3, 5],
    ) -> EvalReport:
        """Evaluate retrieval quality with Hit Rate, MRR, NDCG, Precision, Recall."""
        if self.pipeline is None:
            return EvalReport(summary="Pipeline not configured")

        retrieved_ids: List[List[str]] = []
        latencies: List[float] = []

        for q in test_questions:
            t0 = time.time()
            docs = self.pipeline.retrieve(q, top_k=top_k)
            latencies.append(time.time() - t0)
            retrieved_ids.append([d.page_content[:100] for d in docs])

        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        if relevant_doc_ids is None:
            return EvalReport(
                retrieval={
                    "num_questions": len(test_questions),
                    "avg_docs_retrieved": sum(len(r) for r in retrieved_ids) / len(retrieved_ids),
                    "questions": [
                        {"question": test_questions[i], "docs_returned": len(retrieved_ids[i])}
                        for i in range(len(test_questions))
                    ],
                },
                latency={"avg_retrieval": avg_latency},
                summary=f"Retrieved docs for {len(test_questions)} questions, avg latency={avg_latency*1000:.1f}ms",
            )

        metrics = evaluate_all(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_doc_ids,
            relevance_scores=relevance_scores,
            k_values=k_values,
        )

        return EvalReport(
            retrieval=metrics,
            latency={"avg_retrieval": avg_latency},
            summary=f"Evaluated {len(test_questions)} questions @ top_k={top_k}",
        )

    def evaluate_generation(
        self,
        qa_pairs: List[Dict[str, Any]],
    ) -> EvalReport:
        """Evaluate generation quality: faithfulness and answer relevance."""
        if not self.llm_client:
            return EvalReport(summary="LLM client not configured for generation eval")

        faithfulness_scores = []
        relevance_scores = []
        latencies = []

        for pair in qa_pairs:
            question = pair["question"]
            ground_truth = pair.get("ground_truth", "")
            context = pair.get("context", [])

            t0 = time.time()
            if self.pipeline and self.pipeline.generator:
                if isinstance(context, list) and context:
                    docs = [Document(page_content=c) for c in context]
                else:
                    docs = self.pipeline.retrieve(question, top_k=3)
                generated = self.pipeline.generator.generate(question, docs)
            else:
                generated = self._llm_generate(question, context)
            latencies.append(time.time() - t0)

            faith = self._evaluate_faithfulness(generated, context) if ground_truth else 0.5
            faithfulness_scores.append(faith)

            if ground_truth:
                rel = self._evaluate_relevance(question, generated, ground_truth)
                relevance_scores.append(rel)

        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0

        return EvalReport(
            generation={
                "faithfulness": avg_faithfulness,
                "answer_relevance": avg_relevance,
                "num_samples": len(qa_pairs),
                "per_sample": [
                    {"faithfulness": faithfulness_scores[i], "answer_relevance": relevance_scores[i] if i < len(relevance_scores) else None}
                    for i in range(len(qa_pairs))
                ],
            },
            latency={"avg_generation": avg_latency},
            summary=f"Faithfulness={avg_faithfulness:.3f}, Relevance={avg_relevance:.3f}",
        )

    def evaluate_end_to_end(
        self,
        test_questions: List[str],
        ground_truths: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> EvalReport:
        """End-to-end evaluation: retrieval + generation + latency."""
        retrieval_report = self.evaluate_retrieval(test_questions, top_k=top_k)

        if ground_truths:
            qa_pairs = [
                {"question": test_questions[i], "ground_truth": ground_truths[i]}
                for i in range(len(test_questions))
            ]
            gen_report = self.evaluate_generation(qa_pairs)
        else:
            qa_pairs = [{"question": q} for q in test_questions]
            gen_report = self.evaluate_generation(qa_pairs)

        combined_latency = {
            **retrieval_report.latency,
            **gen_report.latency,
        }

        return EvalReport(
            retrieval=retrieval_report.retrieval,
            generation=gen_report.generation,
            latency=combined_latency,
            summary=f"Retrieval: {retrieval_report.summary} | Generation: {gen_report.summary}",
        )

    def run_benchmark(
        self,
        test_suite: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> EvalReport:
        """Run full benchmark with pre-defined QA pairs."""
        questions = [item["question"] for item in test_suite]
        ground_truths = [item["answer"] for item in test_suite]
        return self.evaluate_end_to_end(questions, ground_truths, top_k)

    def compare_strategies(
        self,
        questions: List[str],
        strategy_configs: List[Dict[str, Any]],
    ) -> Dict[str, EvalReport]:
        """Compare different retrieval strategies.

        Each config may override pipeline settings (e.g. hybrid_enabled,
        rerank_enabled, query_rewrite_enabled, top_k). Pipeline state is
        restored after each strategy run.
        """
        if self.pipeline is None:
            return {"unknown": EvalReport(summary="Pipeline not configured")}

        results = {}
        for config in strategy_configs:
            cfg = dict(config)
            name = cfg.pop("name", "unknown")

            saved = {
                key: getattr(self.pipeline, key)
                for key in cfg
                if hasattr(self.pipeline, key)
            }
            try:
                for key, value in cfg.items():
                    if hasattr(self.pipeline, key):
                        setattr(self.pipeline, key, value)
                report = self.evaluate_retrieval(questions)
                report.summary = f"{name}: {report.summary}"
                results[name] = report
            finally:
                for key, value in saved.items():
                    setattr(self.pipeline, key, value)
        return results

    def _evaluate_faithfulness(
        self, generated: str, context: List[str]
    ) -> float:
        """LLM judges whether every statement in the answer is supported by context."""
        if not self.llm_client or not context:
            return 0.5

        ctx_text = "\n".join([f"[{i+1}] {c[:500]}" for i, c in enumerate(context[:5])])

        prompt = f"""Evaluate whether the AI-generated answer is faithful to the provided documents.

Reference Documents:
{ctx_text}

AI Answer:
{generated[:1000]}

Scoring:
1.0: All statements have document support
0.7: Mostly supported, minor reasonable inferences
0.5: Half supported, significant inferences
0.3: Little support, mostly inferred
0.0: Completely fabricated

Return only a number between 0 and 1."""

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            score = float(resp.choices[0].message.content.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5

    def _evaluate_relevance(
        self, question: str, generated: str, ground_truth: str
    ) -> float:
        """Evaluate semantic similarity between generated answer and ground truth."""
        if not self.llm_client:
            return 0.5

        prompt = f"""Evaluate the semantic similarity between the generated answer and the reference answer.

Question: {question}

Reference Answer:
{ground_truth[:500]}

Generated Answer:
{generated[:500]}

Scoring:
1.0: Identical, covers all key points
0.7: Main points match, minor detail differences
0.5: Partial match, missing important info
0.3: Weak relevance
0.0: Completely irrelevant

Return only a number between 0 and 1."""

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            score = float(resp.choices[0].message.content.strip())
            return max(0.0, min(1.0, score))
        except Exception:
            return 0.5

    def _llm_generate(
        self, question: str, context: List[str]
    ) -> str:
        """Direct LLM generation without pipeline."""
        ctx = "\n".join([c[:300] for c in context[:3]]) if context else "(no context)"
        prompt = f"Reference:\n{ctx}\n\nQuestion: {question}"
        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return resp.choices[0].message.content or ""
        except Exception:
            return ""


def create_evaluator(pipeline=None, llm_client=None, **kwargs) -> RAGEvaluator:
    return RAGEvaluator(pipeline=pipeline, llm_client=llm_client, **kwargs)


BUILTIN_RAG_QA = [
    {
        "question": "What is RAG?",
        "answer": "RAG (Retrieval-Augmented Generation) combines information retrieval with text generation, using retrieved documents as context for LLMs to improve answer accuracy and factuality.",
    },
    {
        "question": "What are the core steps of RAG?",
        "answer": "Core steps include: document loading, text chunking, embedding/vectorization, index building, retrieval, and augmented generation.",
    },
    {
        "question": "What are common vector database choices?",
        "answer": "Common choices include Chroma (lightweight local), FAISS (high performance), Milvus (distributed), Pinecone (cloud-hosted), Weaviate, and Qdrant.",
    },
    {
        "question": "What should be noted for Chinese RAG?",
        "answer": "Chinese RAG needs attention to: word segmentation accuracy, Chinese-optimized embedding models (like BGE series), handling Chinese semantic ambiguity, and maintaining contextual completeness.",
    },
    {
        "question": "What is hybrid retrieval?",
        "answer": "Hybrid retrieval combines vector search (semantic matching) with BM25 keyword search (exact matching), merging results via RRF or weighted fusion to improve recall and precision.",
    },
]

BUILTIN_RAG_RETRIEVAL_TESTS = [
    "What is RAG?",
    "How does RAG work?",
    "How to choose a vector database?",
    "How to optimize RAG retrieval?",
    "What are the advantages of hybrid retrieval?",
    "What issues should Chinese RAG systems pay attention to?",
    "What is the difference between RAG and traditional search engines?",
    "What are the characteristics of Chroma and FAISS?",
    "Which is better: semantic chunking or fixed-size chunking?",
    "What role does BM25 play in RAG?",
]
