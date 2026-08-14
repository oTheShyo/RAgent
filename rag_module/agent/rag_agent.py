"""RAG Agent -- Self-reflective agent with tool use.

面试核心价值:
1. ReAct 模式: 思考 -> 行动 -> 观察 -> 反思 的循环
2. 文档相关性评分: 检索后对每篇文档打分，低分则重新检索
3. 答案自我验证: 生成答案后，由 Agent 审查答案的事实准确性
4. 多跳推理: 复杂问题自动拆解为多步检索

参考实现:
- LangChain ReAct Agent
- Self-RAG (Asai et al., 2024)
- Corrective RAG (Yan et al., 2024)

使用方式:
    agent = RAGAgent(pipeline)
    result = agent.run("深度学习在推荐系统中的应用有哪些?")
    # result = {"answer": "...", "reflection": "...", "iterations": 2, "sources": [...]}
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class AgentStep:
    """Agent 单步执行记录."""
    thought: str
    action: str
    observation: str
    confidence: float = 0.0


@dataclass
class AgentResult:
    """Agent 执行结果."""
    answer: str
    reflection: str = ""
    steps: List[AgentStep] = field(default_factory=list)
    iterations: int = 0
    sources: List[dict] = field(default_factory=list)


class RAGAgent:
    """自反思 RAG Agent.

    核心流程:
    1. 理解问题 → 判断是否需要检索或多跳推理
    2. 检索 → 对文档相关性评分
    3. 如果文档不相关 → 改写查询重新检索 (最多 N 轮)
    4. 生成答案 → 自我验证事实准确性
    5. 如果验证不通过 → 补充检索后重新生成

    面试话术:
    "实现了 Self-RAG 论文的核心思想: 按需检索 + 自我反思。
    Agent 不是盲目检索而是评估检索质量，不是直接输出而是自我审查。
    这比标准的 RAG 多了两层质量控制: 检索质量和生成质量。"
    """

    # 相关性评分 Prompt (use %s to avoid .format() crash on user text with {})
    _RELEVANCE_PROMPT = """评估以下文档与用户问题的相关性，给出 0-10 的分数。

用户问题: %s

文档内容 (截取):
%s

请只返回一个 JSON: {"score": 分数, "reason": "简短理由(中文)"}
评分标准: 0=完全不相关, 5=部分相关, 10=高度相关"""

    # 答案验证 Prompt (use %s to avoid .format() crash on user text with {})
    _VERIFY_PROMPT = """你是一个严格的事实核查员。请检查以下回答是否完全基于提供的参考文档。

参考文档:
%s

待验证回答:
%s

请评估:
1. 回答中的每个事实陈述是否都能在文档中找到支持?
2. 是否有编造或推测的内容?
3. 是否有遗漏的关键信息?

返回 JSON:
{"is_factual": true/false, "issues": ["问题1", ...], "needs_retrieval": true/false, "suggested_query": "如需重新检索的建议查询"}

只返回 JSON."""

    # 多跳问题检测 Prompt (use %s to avoid .format() crash on user text with {})
    _DECOMPOSE_PROMPT = """分析以下问题是否需要多步推理才能回答。

问题: %s

如果需要多步推理，将问题分解为 2-3 个子问题，每行一个。
如果是单步问题，回复 "SINGLE_STEP"。

只返回分解后的子问题列表或 "SINGLE_STEP"。"""

    def __init__(
        self,
        pipeline=None,
        llm_client=None,
        llm_model: Optional[str] = None,
        max_iterations: int = 3,
        relevance_threshold: float = 5.0,
        enable_self_reflection: bool = True,
    ):
        """
        Args:
            pipeline:              RAGPipeline 实例
            llm_client:            LLM 客户端
            llm_model:             LLM 模型名
            max_iterations:        最大反思轮数
            relevance_threshold:   文档相关性阈值 (0-10)
            enable_self_reflection: 是否启用自我反思
        """
        self.pipeline = pipeline
        self.llm_client = llm_client or (
            pipeline.generator.llm_client if pipeline else None
        )
        self.llm_model = llm_model or os.getenv("RAG_LLM_MODEL", "deepseek-v4-flash-ascend")
        self.max_iterations = max_iterations
        self.relevance_threshold = relevance_threshold
        self.enable_self_reflection = enable_self_reflection

    def run(
        self,
        question: str,
        top_k: int = 5,
    ) -> AgentResult:
        """运行 RAG Agent.

        Args:
            question: 用户问题
            top_k:    检索文档数

        Returns:
            AgentResult 包含答案、反思、步骤、来源
        """
        steps: List[AgentStep] = []
        iteration = 0
        current_query = question
        all_docs: List[Document] = []

        # Step 0: 检测是否需要多跳推理
        sub_questions = self._decompose_question(question)
        if len(sub_questions) > 1:
            steps.append(AgentStep(
                thought=f"检测到复杂问题，拆解为 {len(sub_questions)} 个子问题",
                action="decompose",
                observation="\n".join([f"  - {q}" for q in sub_questions]),
            ))

        queries_to_search = sub_questions if len(sub_questions) > 1 else [question]

        # 多轮检索
        for sub_q in queries_to_search:
            iteration += 1

            # Step 1: 检索
            thought = f"检索子问题: {sub_q}"
            steps.append(AgentStep(thought=thought, action="retrieve", observation=""))

            docs = self.pipeline.retrieve(sub_q, top_k=top_k)

            # Step 2: 文档相关性评分
            if self.enable_self_reflection:
                scored_docs = self._score_relevance(sub_q, docs)
                relevant_docs = [
                    (d, s) for d, s in scored_docs if s >= self.relevance_threshold
                ]

                observation = (
                    f"检索到 {len(docs)} 篇文档, "
                    f"{len(relevant_docs)} 篇相关 (阈值={self.relevance_threshold})"
                )
                steps[-1].observation = observation

                # 如果相关文档太少，尝试改写查询重新检索
                if len(relevant_docs) < 2 and iteration < self.max_iterations:
                    rewritten = self._rewrite_query(sub_q)
                    steps.append(AgentStep(
                        thought=f"相关文档不足({len(relevant_docs)}篇)，改写查询重新检索",
                        action=f"rewrite -> retrieve: {rewritten}",
                        observation="",
                    ))
                    docs = self.pipeline.retrieve(rewritten, top_k=top_k)
                    scored_docs = self._score_relevance(sub_q, docs)
                    relevant_docs = [
                        (d, s) for d, s in scored_docs if s >= self.relevance_threshold
                    ]
                    steps[-1].observation = (
                        f"重新检索到 {len(docs)} 篇文档, "
                        f"{len(relevant_docs)} 篇相关"
                    )
                    iteration += 1

                all_docs.extend([d for d, _ in relevant_docs])
            else:
                all_docs.extend(docs)

        # 去重文档
        seen = set()
        unique_docs = []
        for d in all_docs:
            key = d.page_content[:200]
            if key not in seen:
                seen.add(key)
                unique_docs.append(d)
        all_docs = unique_docs[:top_k * 3]

        # Step 3: 生成答案
        steps.append(AgentStep(
            thought=f"基于 {len(all_docs)} 篇相关文档生成答案",
            action="generate",
            observation="",
        ))

        answer = self._generate_answer(question, all_docs)

        # Step 4: 自我验证
        reflection = ""
        if self.enable_self_reflection and self.llm_client:
            verify_result = self._verify_answer(question, all_docs, answer)
            steps.append(AgentStep(
                thought="验证答案事实准确性",
                action="verify",
                observation=json.dumps(verify_result, ensure_ascii=False),
            ))

            if not verify_result.get("is_factual", True):
                reflection = (
                    f"验证发现问题: {'; '.join(verify_result.get('issues', []))}。"
                )
                # 如果需要重新检索
                if verify_result.get("needs_retrieval") and iteration < self.max_iterations:
                    extra_query = verify_result.get("suggested_query", question)
                    steps.append(AgentStep(
                        thought="答案存在事实问题，补充检索",
                        action=f"supplement_retrieve: {extra_query}",
                        observation="",
                    ))
                    extra_docs = self.pipeline.retrieve(extra_query, top_k=top_k)
                    all_docs.extend(extra_docs)
                    answer = self._generate_answer(question, all_docs)
                    steps[-1].observation = f"补充 {len(extra_docs)} 篇文档，重新生成答案"
                    reflection += "已补充检索并重新生成。"
        else:
            reflection = "（未启用自我验证）"

        # 构建来源信息
        sources = []
        for i, doc in enumerate(all_docs[:top_k], start=1):
            sources.append({
                "index": i,
                "source": doc.metadata.get("source", "未知"),
                "preview": doc.page_content[:150],
            })

        return AgentResult(
            answer=answer,
            reflection=reflection,
            steps=steps,
            iterations=iteration,
            sources=sources,
        )

    async def run_stream(
        self,
        question: str,
        top_k: int = 5,
    ):
        """流式运行 RAG Agent (异步生成器，包装同步实现)。

        Yields:
            {"type": "step", "data": AgentStep}
            {"type": "chunk", "data": "文本"}
            {"type": "reflection", "data": "反思"}
            {"type": "done", "data": AgentResult}
        """
        for event in self.run_stream_sync(question, top_k):
            yield event

    # ---- Internal Methods ----

    def run_stream_sync(
        self,
        question: str,
        top_k: int = 5,
    ):
        """同步流式运行 RAG Agent.

        Yields:
            {"type": "step", "data": {...}}
            {"type": "reflection", "data": "..."}
            {"type": "chunk", "data": "..."}
            {"type": "done", "data": {...}}
        """
        result = self.run(question, top_k)

        for step in result.steps:
            yield {"type": "step", "data": {
                "thought": step.thought,
                "action": step.action,
                "observation": step.observation,
            }}

        if result.reflection:
            yield {"type": "reflection", "data": result.reflection}

        for char in result.answer:
            yield {"type": "chunk", "data": char}

        yield {"type": "done", "data": {
            "answer": result.answer,
            "iterations": result.iterations,
            "sources": result.sources,
        }}


    def _score_relevance(
        self, question: str, docs: List[Document]
    ) -> List[tuple]:
        """对检索到的文档进行相关性评分。"""
        if not self.llm_client:
            return [(d, 5.0) for d in docs]

        scored = []
        for doc in docs:
            try:
                prompt = self._RELEVANCE_PROMPT % (question, doc.page_content[:800])
                resp = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=100,
                )
                raw = resp.choices[0].message.content.strip()
                if "```" in raw:
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                result = json.loads(raw)
                score = float(result.get("score", 5))
            except Exception as e:
                logger.warning("Relevance scoring failed, using default score 5.0: %%s", e)
                score = 5.0

            scored.append((doc, score))

        return scored

    def _verify_answer(
        self, question: str, docs: List[Document], answer: str
    ) -> dict:
        """验证答案的事实准确性。"""
        if not self.llm_client or not docs:
            return {"is_factual": True, "issues": [], "needs_retrieval": False}

        context = "\n\n".join([
            f"[{i+1}] {d.page_content[:500]}" for i, d in enumerate(docs[:5])
        ])

        prompt = self._VERIFY_PROMPT % (context, answer)

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300,
            )
            raw = resp.choices[0].message.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            result = json.loads(raw)
            if isinstance(result, dict):
                return result
            return {"is_factual": True, "issues": [], "needs_retrieval": False}
        except Exception as e:
            logger.warning("Answer verification failed, assuming factual: %%s", e)
            return {"is_factual": True, "issues": [], "needs_retrieval": False}

    def _decompose_question(self, question: str) -> List[str]:
        """检测并拆解多跳问题。"""
        if not self.llm_client:
            return [question]

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{
                    "role": "user",
                    "content": self._DECOMPOSE_PROMPT % (question,),
                }],
                temperature=0,
                max_tokens=200,
            )
            raw = resp.choices[0].message.content.strip()
            if "SINGLE_STEP" in raw:
                return [question]

            # 解析子问题列表
            sub_questions = []
            for line in raw.split("\n"):
                line = line.strip()
                import re
                line = re.sub(r'^[\d]+[\.\)、]\s*', '', line).strip()
                if line and len(line) > 3:
                    sub_questions.append(line)
            return sub_questions[:3] if sub_questions else [question]
        except Exception as e:
            logger.warning("Question decomposition failed, treating as single-step: %%s", e)
            return [question]

    def _rewrite_query(self, query: str) -> str:
        """改写查询以提升召回率。"""
        if not self.llm_client:
            return query

        try:
            prompt = f"""请将以下搜索查询改写为 1-2 个更可能匹配到相关文档的表达方式。
使用不同的术语和角度，保留核心意图。只返回改写后的查询文本。

原始查询: {query}
改写查询:"""

            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100,
            )
            rewritten = resp.choices[0].message.content.strip()
            return rewritten or query
        except Exception as e:
            logger.warning("Query rewrite failed, using original: %%s", e)
            return query

    def _generate_answer(
        self, question: str, docs: List[Document]
    ) -> str:
        """基于检索文档生成答案。"""
        if self.pipeline and self.pipeline.generator:
            return self.pipeline.generator.generate(question, docs)

        # Fallback: 直接调用 LLM
        if not self.llm_client:
            return "（无法生成答案: LLM 客户端未配置）"

        context = "\n\n".join([
            f"[来源 {i+1}] {d.page_content[:600]}"
            for i, d in enumerate(docs[:5])
        ])

        prompt = f"""根据参考文档回答问题。引用来源标注 [来源 N]。

参考文档:
{context}

问题: {question}"""

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "你是专业的知识问答助手，请基于提供的文档回答。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            logger.exception("Agent 生成答案失败: %s", e)
            return "生成失败: 服务暂时不可用，请稍后重试"


def create_rag_agent(
    pipeline=None,
    llm_client=None,
    **kwargs,
) -> RAGAgent:
    """工厂函数: 创建 RAG Agent。"""
    return RAGAgent(
        pipeline=pipeline,
        llm_client=llm_client,
        **kwargs,
    )


# ---- Demo ----
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    from openai import OpenAI
    from rag_module.pipeline import RAGPipeline

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    pipe = RAGPipeline(
        embedding_provider=os.getenv("RAG_EMBEDDING_PROVIDER", "openai"),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL"),
        llm_client=client,
        llm_model=os.getenv("RAG_LLM_MODEL"),
        language="zh",
        hybrid_enabled=True,
    )

    docs_dir = os.getenv("RAG_DOCS_DIR", "./data/docs")
    try:
        pipe.load_knowledge_base()
    except Exception:
        pipe.build_knowledge_base(docs_dir)

    agent = RAGAgent(pipeline=pipe)
    result = agent.run("什么是 RAG? 它有哪些优缺点?")

    print(f"\n{'='*60}")
    print(f"问题: 什么是 RAG? 它有哪些优缺点?")
    print(f"{'='*60}")
    print(f"\n思考过程:")
    for step in result.steps:
        print(f"  [{step.action}] {step.thought}")
        if step.observation:
            print(f"    -> {step.observation[:200]}")
    print(f"\n反思: {result.reflection}")
    print(f"\n迭代次数: {result.iterations}")
    print(f"\n最终答案:\n{result.answer[:500]}")
