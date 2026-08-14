# RAgent -- RAG 知识库问答系统

基于 FastAPI + LangChain + ChromaDB 的检索增强生成（RAG）系统。
支持混合检索（向量 + BM25）、多轮对话记忆、流式输出、Self-RAG Agent、
知识图谱构建、检索质量评估。

## 快速开始

**环境要求**: Python >= 3.10, [uv](https://docs.astral.sh/uv/)

### 1. 安装依赖

```bash
cd RAgent
uv sync
```

### 2. 配置 .env

需要两组 API 密钥：一组给 LLM（生成回答），一组给 Embedding（向量检索）。

| 变量 | 说明 | 示例 |
|------|------|------|
| `OPENAI_API_KEY` | LLM 的 API Key | `sk-xxx` |
| `OPENAI_BASE_URL` | LLM 的 API 地址 | `https://api.llm.ustc.edu.cn/v1` |
| `RAG_LLM_MODEL` | 使用的 LLM 模型 | `deepseek-v4-flash-ascend` |
| `RAG_EMBEDDING_API_KEY` | Embedding 的 API Key | `sk-xxx` |
| `RAG_EMBEDDING_BASE_URL` | Embedding 的 API 地址 | `https://xxx.aliyuncs.com/compatible-mode/v1` |
| `RAG_EMBEDDING_MODEL` | Embedding 模型 | `qwen3.7-text-embedding` |
| `RAG_CHUNK_SIZE` | 文档分块大小 | `500` |
| `RAG_HYBRID_ENABLED` | 启用混合检索 | `true` |

### 3. 放入文档

将 PDF、TXT、MD、DOCX 文件放入 `data/docs/` 目录。

### 4. 启动服务

```bash
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

浏览器打开 [http://localhost:8000](http://localhost:8000)，先点击侧边栏 **Build / Reload KB** 构建知识库，然后就可以提问了。

---

## 四个功能模块

页面顶部有 4 个标签页，分别对应不同功能。

### 1. Chat -- RAG 问答（默认页）

**用途**: 基于你的文档进行问答。系统会从文档中检索相关内容，注入到提示词中，再由 LLM 生成回答。

**用法**:
1. 先点击 **Build / Reload KB** 构建知识库（或 **Upload Documents** 上传文件）
2. 在输入框输入问题，回车发送
3. 回答是**流式输出**的，会逐字显示

**侧边栏选项**:
- **Conversation Memory**: 开启后支持多轮对话，后续问题会自动关联上下文
- **Agentic RAG**: 开启后使用 Self-RAG Agent，会做文档相关性评分、答案自我验证，质量更高但**速度更慢**

> **为什么回答慢？** 每次提问需要两步：检索（调 Embedding API）+ 生成（调 LLM API）。Agent 模式会额外对每篇文档打分（多 N 次 LLM 调用）。速度取决于你的 API 延迟，通常 2-10 秒。

### 2. Agent -- Self-RAG 自反思 Agent

**用途**: 处理需要多步推理的复杂问题。Agent 会：
1. 拆解问题为子问题
2. 多轮检索 + 文档相关性评分
3. 生成答案后自我验证事实准确性
4. 如果验证不通过，补充检索后重新生成

**用法**: 切换到 Agent 标签页，输入复杂问题，观察每一步的推理过程。

> 每个推理步骤都会在回答区域展示（思考 → 行动 → 观察）。Agent 调用 LLM 次数较多，可能较慢。

### 3. Knowledge Graph -- 知识图谱

**用途**: 从文档中抽取实体和关系，构建知识图谱，可视化文档中的概念关联。

**用法**:
1. 点击 **Build Knowledge Graph**，系统会用 LLM 从文档前 8 个分块中抽取实体和关系
2. 构建完成后显示节点数和边数
3. 在搜索框输入实体名称（如 "particle"、"spectrometer"）搜索相关概念
4. 每个实体卡片显示其类型、关联度

> **注意**: 知识图谱存储在服务器内存中。重启服务器后需要重新构建。重建知识库也会使图谱失效。默认只处理 8 个分块以保持速度。

### 4. Evaluation -- 检索评估

**用途**: 测试检索系统在真实文档上的表现，查看检索延迟和结果分布。

**用法**:
1. 点击 **Run Evaluation**
2. 系统会自动从文档中抽取测试查询
3. 返回指标：查询数量、平均延迟、平均返回文档数、覆盖的文档源数量
4. 下方列表展示每个查询的详细结果

> 目前是轻量级评估（延迟、覆盖度）。如需标准的 Hit Rate / MRR / NDCG 指标，需要提供标注数据，通过 `RAGEvaluator` 类实现。

---

## 项目结构

```
RAgent/
  backend/               FastAPI 服务
    main.py                入口
    server/rag_routes.py   所有 API 端点
  rag_module/            RAG 核心库
    document/              文档加载、解析、分块
    embedding/             Embedding（OpenAI API）
    retrieval/             向量检索、BM25、混合检索、重排序
    generation/            LLM 生成（流式 + 非流式）
    chains/                LCEL RAG 链、多轮对话 RAG
    agent/                 Self-RAG Agent
    graph/                 知识图谱（LLM 实体抽取 + NetworkX）
    evaluation/            检索评估
    pipeline.py            端到端流水线编排
    rewrite.py             查询改写
  frontend/rag_chat/     前端 SPA（4 标签页）
  data/docs/             源文档目录
  rag_data/              ChromaDB 持久化存储
```

## 技术栈

## Docker 部署

```bash
docker compose up --build
```

`data/docs` 通过 bind mount 挂载，`rag_data` 使用命名卷持久化。

## 测试

```bash
uv run pytest tests/ -v
```

覆盖 BM25 检索、混合融合（RRF/加权）、评估指标（Hit Rate/MRR/NDCG/Precision/Recall）、分块策略，共 73 个测试。

| 层次 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| RAG 编排 | LangChain（LCEL、RunnableWithMessageHistory） |
| 向量数据库 | ChromaDB |
| Embedding | OpenAI 兼容 API |
| 稀疏检索 | 手写 BM25（Jieba 分词） |
| 混合检索 | 手写 RRF 融合 |
| 知识图谱 | NetworkX + LLM 实体抽取 |
| LLM | OpenAI 兼容 API |
| 前端 | 原生 HTML/CSS/JS |

## 常见问题

**知识库构建失败（500 错误）**
: 检查 `data/docs/` 目录是否存在且包含支持的文件。确认 `.env` 中 Embedding API 配置正确。

**Chat 提问报错**
: 确保知识库已构建（侧边栏显示绿色 "KB Ready"）。如果之前构建过，服务器启动时会自动加载。

**Agent / Knowledge Graph / Evaluation 没反应**
: Agent 需要先构建知识库。Knowledge Graph 需要点击 **Build Knowledge Graph** 按钮才会构建（不会自动构建）。Evaluation 需要知识库已加载。另外这些功能都依赖 LLM API，如果 API 不可用或超时则会失败。

**回答很慢**
: 每次问答需要两次 API 调用（检索 + 生成）。Agent 模式需要额外的文档打分调用。速度完全取决于 LLM API 的响应时间。

**流式输出看不到**
: Chat 标签页默认就是流式输出。回答会逐字出现。如果感觉慢，可能是 LLM API 延迟高，而非没有流式。

**知识图谱为空**
: 图谱不会自动构建，需要切换到 Knowledge Graph 标签页点击 Build 按钮。图谱在内存中，重启服务器后需要重建。
