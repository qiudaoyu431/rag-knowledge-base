# 企业私有知识库与 RAG 智能问答系统

面向企业内部制度、产品手册、IT 规范等私有文档的智能问答系统：上传文档后自动解析、分块、建索引，提问时通过**混合检索（向量 + BM25）+ 重排**召回相关片段，生成带**引用溯源**的答案。

**核心特点：无需任何付费 API Key 即可完整演示。** 离线模式下用 TF-IDF 向量检索 + 抽取式回答；配置 OpenAI-compatible 接口（OpenAI / 通义 / DeepSeek 等）后，生成环节自动切换为大模型，调用失败自动降级回抽取式，保证可用性。

## 架构

```mermaid
flowchart LR
    U[Vue 3 管理界面] -->|上传 txt/md/pdf| API[FastAPI]
    API --> P[文档解析 pypdf]
    P --> C[句子感知分块<br/>chunk_size / overlap 可调]
    C --> DB[(SQLite<br/>文档与分块)]
    DB --> IDX[内存混合索引]
    U -->|提问| API
    API --> V[TF-IDF 向量检索]
    API --> B[BM25 关键词检索]
    V --> F[加权融合 alpha]
    B --> F
    F --> R[交叉特征重排<br/>覆盖率/短语/标题]
    R --> G{生成}
    G -->|有 LLM 配置| LLM[OpenAI-compatible 大模型]
    G -->|无配置/失败降级| EX[抽取式回答]
    LLM --> A[答案 + 引用溯源]
    EX --> A
```

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python 3.12、FastAPI、Uvicorn |
| 存储 | SQLite（文档/分块），内存索引 |
| 检索 | scikit-learn TF-IDF（中文字符二元组）、自研 BM25、混合融合、特征重排 |
| 文档解析 | pypdf（PDF）、UTF-8/GB18030（txt/md） |
| 前端 | Vue 3（本地 vendored，无构建依赖、无 CDN 依赖） |
| 部署 | Docker / docker-compose |
| 测试 | pytest（6 个用例）+ 离线评测脚本 |

## 快速启动

### 方式一：Docker（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

### 方式二：本地运行

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# 打开 http://localhost:8000，上传 data/sample_docs 下的 3 篇示例文档即可提问
```

### 可选：接入大模型生成

复制 `.env.example` 为 `.env` 并填写（或直接设置环境变量）：

```bash
export LLM_BASE_URL=https://api.openai.com/v1   # 任意 OpenAI-compatible 服务
export LLM_API_KEY=你的密钥                      # 切勿提交到仓库
export LLM_MODEL=gpt-4o-mini
```

## API 说明

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查：文档数、分块数、生成模式 |
| POST | `/api/documents?chunk_size=500&overlap=80` | 上传文档（multipart），自动解析分块建索引 |
| GET | `/api/documents` | 文档列表 |
| DELETE | `/api/documents/{id}` | 删除文档并重建索引 |
| POST | `/api/search` | 检索调试：返回各路分数（向量/BM25/融合/重排） |
| POST | `/api/ask` | 问答：`{question, top_k, alpha}`，返回答案与引用片段 |

## 评测结果（真实运行）

用 3 篇示例文档 + 12 条人工标注问题离线评测（`python scripts/evaluate.py`，报告见 `docs/评测报告.md`）：

- **Recall@1：100%**
- **Recall@5：100%**
- **引用命中率：100%**

说明：示例语料规模小（3 篇文档、6 个分块），指标主要验证链路正确性；扩大语料后应补充更难的问题（同义改写、跨文档、拒答）再看真实水平。

## 设计取舍

1. **为什么不用现成向量数据库？** MVP 阶段语料规模小，SQLite + 内存索引零运维、开箱即跑；索引层已抽象为 `HybridIndex`，规模上来后可替换为 Milvus/pgvector 而不动上层接口。
2. **为什么离线用 TF-IDF 而不是 Embedding 模型？** 无需下载模型、无需 API Key、中文字符二元组对制度类文档的关键词匹配效果稳定；代价是语义泛化弱于真 Embedding，生产环境应切换 bge/m3e 等模型，接口已预留。
3. **为什么混合检索？** 向量检索擅长语义相近，BM25 擅长精确术语（如编号、专有名词），两者融合（alpha 可调）比单路更稳；重排再用覆盖率、短语命中等交叉特征纠偏。
4. **幻觉治理**：答案只来自召回片段并强制标注引用编号；LLM 模式下提示词约束“只能依据资料、不足就说不知道”；无召回时直接拒答；抽取式模式天然不编造。

## 目录结构

```
app/            后端：main.py 接口 / rag.py 检索核心 / store.py 存储 / llm.py 生成
static/         Vue 3 单页界面（vendor 为本地 Vue 运行时）
data/           示例文档与评测问题集
scripts/        离线评测脚本
tests/          pytest 测试
docs/           评测报告、面试讲解
```

## 面试问答要点

见 [docs/面试讲解.md](docs/面试讲解.md)：3 分钟讲稿 + 高频追问（混合检索、chunk 选择、幻觉治理、评测方法、规模扩展）。
