# ⚖️ Ecom-Arbitration-Native

<p align="center">
  <strong>A Framework-Free Multimodal E-commerce Return &amp; Exchange Arbitration Agent — Engineering Prototype &amp; Reference Architecture</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/MCP-Streamable%20HTTP%20%2B%20Bearer%20Auth-6366F1" alt="MCP" />
  <img src="https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?logo=postgresql&logoColor=white" alt="PostgreSQL pgvector" />
  <img src="https://img.shields.io/badge/Streamlit-4--in--1%20Console-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Tests-36%2F36%20Passed-22C55E" alt="Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License MIT" />
</p>

**Ecom-Arbitration-Native** 是一个面向电商售后退换货与纠纷判责场景的**全原生多模态 Agent 工程原型与参考实现（Engineering Prototype / Reference Architecture）**。

> ⚠️ **口径与定位声明**：本项目用于验证多模态售后仲裁 Agent 的工程架构与确定性安全护栏。仓库默认提供**离线确定性合成基准（`MOCK_LLM=true`）**、模拟支付沙箱与承运商称重仿真器；接入真实电商业务上线前，须使用 `--live` 模式在真实脱敏样本与真实 LLM/VLM/Embedding API 上重新标定阈值并完成支付/物流生产网关对接。

项目不依赖重型黑盒编排框架（零 LangChain / LangGraph 依赖），直接基于原生模型 SDK、自研持久化有限状态机（Durable FSM + 乐观锁）、事件溯源（Event Sourcing）、带 Bearer 鉴权的读写隔离 MCP 服务与原生三层记忆引擎构建，覆盖**客观取证 → 视觉与物流反欺诈 → 规则混合检索 → 异步补证/协商 → 人工签核（HITL） → 累计限额与幂等资金结算 → 异步判例治理**全链路。

---

## 目录

- [背景与设计动机](#背景与设计动机)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [知识库体系与四段式 RAG 设计](#知识库体系与四段式-rag-设计)
- [快速开始](#快速开始)
  - [环境要求](#环境要求)
  - [方式一：本地零 Docker 快速体验（推荐）](#方式一本地零-docker-快速体验推荐)
  - [方式二：接入真实大模型 / VLM API](#方式二接入真实大模型--vlm-api)
  - [方式三：Docker Compose 完整微服务部署](#方式三docker-compose-完整微服务部署)
- [Web 控制台操作指南](#web-控制台操作指南)
- [API 与 MCP 工具说明](#api-与-mcp-工具说明)
- [环境变量配置参考](#环境变量配置参考)
- [测试与评测基准](#测试与评测基准)
- [项目结构](#项目结构)
- [后续规划与开源协议](#后续规划与开源协议)

---

## 背景与设计动机

真实的电商售后纠纷并非简单的客服问答，而是一个涉及**三方博弈（买家体验、商家权益、平台资损）**、**多模态举证对抗**与**长周期异步流转（24~72h）**的复杂决策流：

- **黑产对抗频繁**：跨单复用同一张烂水果图骗赔（盗图）、退回空包/调包（发货 480g vs 退回 110g）、换小号共用同一收货地址高频申请“仅退款”，以及在申诉文案中植入间接 Prompt 注入指令诱导自动退款。
- **确定性与非确定性边界严苛**：涉及金额计算、赔付上限、审批授权与资金落账的环节必须由确定性代码 100% 兜底；LLM/VLM 应聚焦于多模态视觉事实抽取、站内聊天承诺识别、复杂灰区条款权衡与协商话术生成。
- **灰区判责口径需要持续演进**：书面平台规则往往粗粒度，系统需能从资深仲裁专员的人工改判（Override）中异步沉淀“判例经验”，并在平台规则版本升级后自动淘汰过时经验。

---

## 核心特性

- **前置三级意图路由与策略注册表（`domain/router.py`, `domain/handlers.py`）**
  - 路由与业务执行完全解耦：`IntentRouter` 仅输出不可变 `RouteDecision` 契约（零副作用），按“Stage 1 确定性硬红线 → Stage 2 轻量语义分类 → Stage 3 低置信度/缺单号澄清兜底”三级漏斗分诊 9 类意图；
  - 基于 `HANDLER_REGISTRY` 注册表分发至独立处理器（`PolicyFaqHandler`、`OrderQueryHandler`、`FullArbitrationHandler`、`LegalEscalationHandler`、`SecurityBlockHandler`、`ClarificationHandler`），按路由动态授予最小 MCP 工具白名单。
- **自研持久化状态机与事件溯源（`engine/fsm.py`, `engine/event_store.py`）**
  - 显式合法状态转换矩阵，硬编码禁止非法越权跳转；
  - 基于数据库 `version` 字段的乐观锁事务更新，安全处理“买家卡点补证回调 vs 定时超时升级”的并发竞态；
  - 不可变事件流水表 `workflow_events` 支持按任意 `seq_no` 进行 **Time-Travel** 历史快照回放与合规审计。
- **可控原生 Agent 执行循环（`engine/agent_loop.py`, `engine/context_budget.py`, `engine/model_router.py`）**
  - 纯原生 OpenAI 兼容 Function Calling 循环，内置只读工具白名单硬隔离、`asyncio.gather` 并发取数、超大工具输出落盘截断、Token 预算与最大步数熔断；
  - 支持 `FAST / REASONING / VISION` 分级模型路由，并提供 `MOCK_LLM=true` 零成本本地确定性调试模式。
- **读写物理隔离的 MCP 服务（`mcp_servers/`）**
  - 基于官方 `mcp` SDK（Streamable HTTP），拆分为 `mcp-readonly`（`:8101`）与 `mcp-settlement`（`:8102`）；
  - 结算写接口内置四重金融护栏：`Decimal` 实付上限硬锁、超自动额度（默认 ¥50）强制校验人工签发 `HMAC-SHA256 Token`、`Dry-Run` 变更预演、以及数据库唯一主键 `idempotency_key` 防重复打款。
- **多模态取证与确定性反欺诈闸门（`vision/`, `domain/risk_gate.py`, `domain/guardrails.py`）**
  - 纯 CPU 毫秒级 `pHash` 感知哈希 + 64 维零均值空间色彩/边缘视觉指纹，精准捕获裁剪/重压缩后的跨单盗图；
  - 结合物流收发称重比对（偏差 > 35% 强制拦截）、OCR 面单号核验与间接 Prompt 注入检测，自动按 `L1 自动秒退 / L2 补证与柔性协商 / L3 人工 HITL 签核` 分级路由；
  - 裁决输出前执行确定性条款号与金额反向校验，杜绝规则幻觉。
- **原生三层认知记忆与生命周期治理（`memory/`, `workers/`）**
  - **工作记忆与多轮会话记忆**：结构化案件黑板（`state_json`，支持增量 VLM 缓存 `visual_facts_by_id` 与工具溢写分页回读 `read_spill_slice`）+ 15 分钟 TTL 轻量前置会话记忆（`FrontDoorSessionMemoryService`），支持跨轮槽位补全；
  - **跨单实体风控记忆**：支持不可变版本链（`supersedes_id`）、工单级幂等去重、逐事件指数衰减、30 天滑动窗口 + 退货率双因子防 VIP 误杀、人工平反防误写与商家违约追责（`BAD_MERCHANT`），以及 SQL 局部 2-Hop 黑产图遍历 + 超级节点（驿站/校园）度数剪枝；
  - **判例程序性记忆**：入库前确定性 PII 脱敏、语义去重归并（`support_count`）与动作冲突检测（`CONFLICT_REVIEW`）、双阈值相关性准入防误用、动态原案 Shadow/Canary 回归门禁、线上命中/推翻率自动熔断（`SUSPENDED`）以及按具体条款 ID 粒度精准失效（`STALE`）；配套记忆 GC 归档与 GDPR/个保法被遗忘权（RTBF）擦除。
- **4 合 1 交互式 Web 控制台（`web_console/`）**
  - 涵盖**纠纷进件与 L2 补证模拟**、**人工小二 HITL 审批台**、**记忆治理与事件回放台**、**评测与可观测看板**四大完整窗口。

---

## 系统架构

> 📌 除下方纯矢量高清架构图外，也可在浏览器直接打开交互式架构预览页 [`docs/architecture.html`](docs/architecture.html) 切换全景与状态机视图。

### 1. 总体分层架构

![Ecom-Arbitration-Native 系统总体架构图](docs/assets/system_architecture.svg)

### 2. Durable FSM 持久化状态流转

![Durable FSM 仲裁状态机流转图](docs/assets/arbitration_fsm.svg)

---

## 知识库体系与四段式 RAG 设计

项目严格划分**确定性取数**与**知识库 RAG**边界：订单快照、称重、IM 聊天与跨单风险画像走只读 MCP 精确查询；RAG 专攻**12 份多层级业务文档、共 166 条结构化条款（约 30,000 字 / ~15,006 Tokens）**，体量与复杂度已远超单次 System Prompt 高效承载区间。

### 1. 知识库内容清单（`data_seed/knowledge_base/`）

| 知识域目录 | 覆盖文档与类目 | 条款数 | 核心内容 |
| :--- | :--- | :---: | :--- |
| `policies/`（9 份） | `fresh`、`apparel`、`electronics`、`cosmetics`、`home_appliance`、`jewelry_luxury`、`mother_baby`、`custom`、`general` | **120 条** | 8 大细分类目退换货红线、拆封/激活/防盗扣判定、跨店满300减50分摊公式、赠品扣款、价保排除、跨境税费与运费险理赔 |
| `sops/`（2 份） | `defect_grading_sop.md`、`evidence_admissibility_sop.md` | **26 条** | 溢胶/开胶毫米分级、屏幕坏点国标、开箱视频一镜到底标准、快递红章/微信截图采信与 AIGC/盗图反欺诈指引 |
| `cases/`（1 份） | `seed_arbitration_cases.md` | **20 条** | 20 个高频脱敏历史仲裁参考判例（冷链化冻、鞋盒压损、空包称重、过敏无诊断书、金价下跌悔单、2跳团伙等） |
| **动态判例库**（DB） | `precedent_skills` 表（运行时持续增长） | 动态演进 | 人工小二纠偏蒸馏 → Shadow 灰度回归检验 → 审核转 `ACTIVE` → 政策升版自动 `STALE` |

### 2. 四段式工业级 RAG 检索链路（`memory/policy_rag.py`）

1. **Query Rewriting（口语→规则术语扩展）**：将买家口语（如“烂脸过敏”“金价暴跌”“鞋盒压扁”“凑单满减”）改写并扩展为标准条款词汇，消除口语与法务/政策文本的词汇鸿沟；
2. **元数据强预过滤 + 双路粗召回（Top-15）**：强制按 `category IN (当前类目, 'general') AND is_active = TRUE` 隔离跨类目噪音，执行 `jieba` 预分词 BM25 + `pgvector` HNSW 余弦向量 RRF 融合；
3. **精排层（Reranker Stage，Top-15 → Top-4）**：支持配置外部 Cross-Encoder Rerank API（如 `BAAI/bge-reranker-v2-m3` / `gte-rerank`），默认内置标题覆盖率 + 正文匹配 + 类目优先级 + RRF 先验的本地交叉打分器；
4. **Parent-Child 上下文补全（Small-to-Big）**：文档按 `# [PARENT_ID]`（含 `> 适用前提与例外说明`）与 `## [CLAUSE_ID]` 层级解析，命中子条款时自动拼回父章节前提与例外豁免条件，防止模型“断章取义”。

> **扩展自定义规则**：只需在 `data_seed/knowledge_base/policies/` 下新增带 YAML Frontmatter（`category`、`doc_type`、`policy_version`）的 `.md` 文件并重新运行 `python -m data_seed.seed_business_db`，系统即自动扫描建索引，无需改动业务代码。

---

## 快速开始

### 环境要求

- **Python**: `3.11+`（推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理虚拟环境，也可使用标准 `venv` + `pip`）
- **Docker & Docker Compose**（可选，仅在启用完整 PostgreSQL + pgvector + Redis + 独立 HTTP MCP 微服务拓扑或 Langfuse 时需要）

---

### 方式一：本地零 Docker 快速体验（推荐）

默认配置启用 `STORAGE_BACKEND=sqlite`、`QUEUE_BACKEND=inprocess` 与 `MOCK_LLM=true`，无需安装数据库或申请 API Key，2 分钟即可完整跑通全部功能与 4 合 1 交互控制台。

#### 1. 克隆项目并安装依赖

```bash
git clone <your-repo-url>
cd ecom-arbitration-native

# 使用 uv（推荐）
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
# uv pip install --python .venv/bin/python -e ".[dev]"        # macOS / Linux
```

#### 2. 初始化仿真数据与示例图片

```bash
# Windows
.venv\Scripts\python.exe -m data_seed.seed_business_db

# macOS / Linux
.venv/bin/python -m data_seed.seed_business_db
```

该脚本会自动在 `./storage/images/` 生成合成测试图片（含正常破损图、微瑕鞋图、模糊外箱图及轻微裁剪重压缩的“盗图”样本），并将 9 笔典型测试订单、称重记录、IM 聊天承诺、历史盗图指纹与 4 套类目规则入库。

#### 3. 启动后端与 4 合 1 前端控制台

- **Windows 一键启动**：

```powershell
.\start_local.ps1
```

- **或手动分两个终端启动（Windows / macOS / Linux 通用）**：

```bash
# 终端 1：启动 FastAPI 业务网关 (:8000)
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2：启动 Streamlit 4 合 1 交互控制台 (:8501)
streamlit run web_console/app.py --server.port 8501
```

启动完成后打开浏览器访问：
- **Web 控制台**：`http://localhost:8501`
- **API Swagger 文档**：`http://127.0.0.1:8000/docs`

---

### 方式二：接入真实大模型 / VLM API

项目所有文本、视觉与向量调用均兼容 OpenAI 协议，支持无缝切换 **阿里云百炼（Qwen）、DeepSeek、OpenAI、Gemini** 等任意服务商：

1. 复制配置文件：

```bash
cp .env.example .env
```

2. 修改 `.env` 中模型相关字段（支持**单一厂商**或**文本/视觉/向量多厂商混搭**）：

```dotenv
# 示例 A：DeepSeek 官方 API（deepseek-flash 原生支持多模态看图，deepseek-v4-pro 负责复杂文本推理）
MOCK_LLM=false
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_BASE_URL=https://api.deepseek.com/v1
FAST_MODEL=deepseek-flash
REASONING_MODEL=deepseek-v4-pro
VISION_MODEL=deepseek-flash

# 若使用 DeepSeek API（无原生 /embeddings 接口），可留空自动回退本地特征向量，
# 或单独指定阿里云百炼 / 硅基流动等独立 Embedding 接口：
EMBEDDING_API_KEY=
EMBEDDING_BASE_URL=
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_DIM=256
```

> 如需文本推理走 DeepSeek、视觉取证单独切 Qwen-VL / Gemini，只需额外填写 `VISION_API_KEY` 与 `VISION_BASE_URL` 即可，无需改动业务代码。

3. 重启后端服务即可使用真实 LLM/VLM 运行仲裁与评测。

---

### 方式三：Docker Compose 完整微服务部署

启动完整的生产级容器拓扑，包含 `PostgreSQL 16 (pgvector)`、`Redis 7`、独立的只读/写 `MCP` 微服务（`:8101` & `:8102`）、`FastAPI`（`:8000`）、`ARQ` 异步 Worker 以及 `Streamlit` 控制台（`:8501`）：

```bash
# 1. 准备环境变量（可按需修改密钥与 LLM API Key）
cp .env.example .env

# 2. 一键构建并拉起核心微服务集群
docker compose up --build -d

# 3. 查看各服务健康状态
docker compose ps
```

如需同时启用 **Langfuse** 全链路可观测面板（`:3001`）：

```bash
docker compose --profile obs up -d
```

服务端口一览：

| 服务 | 访问地址 | 说明 |
| :--- | :--- | :--- |
| Web 控制台 | `http://localhost:8501` | 4 合 1 交互工作台 |
| FastAPI 网关 | `http://localhost:8000/docs` | Swagger OpenAPI 文档 |
| `mcp-readonly` | `http://localhost:8101/mcp` | 只读业务观测 MCP（Streamable HTTP） |
| `mcp-settlement` | `http://localhost:8102/mcp` | 受控资金结算 MCP（Streamable HTTP） |
| Langfuse（可选） | `http://localhost:3001` | 全链路 Trace / Span 监控面板 |

---

## Web 控制台操作指南

![4合1 前端交互控制台实际展示图例](docs/assets/ui_console_showcase.svg)

打开 `http://localhost:8501` 后，可通过左侧导航栏完整体验 4 个交互窗口：

1. **窗口 1 · `Dispute Simulator`（纠纷进件与 L2 补证模拟）**
   - 顶部下拉框内置 **8 套典型电商剧本**（L1 草莓自动秒退、L2 跑鞋溢胶协商+IM承诺、L2 陶瓷杯模糊外箱补证、L3 手机空包称重欺诈、L3 盗图+Prompt注入+高危地址复合黑产、L3 鞋盒压损灰区进化首案/复测、跨号同址 ¥35 薅羊毛拦截）；
   - 支持直接上传本地 PNG/JPG 测试图；当工单挂起在 `WAITING_EVIDENCE` 时，可直接在当前页模拟买家**上传补证图**、**接受/拒绝局部补偿**或**模拟时间推进 25h 触发超时扫描**。
2. **窗口 2 · `Human Arbitration Desk`（人工小二 HITL 审批台）**
   - 集中展示所有 `WAITING_HITL` 待审案件，顶部红条高亮所有命中的确定性风控红标；
   - 自动呈现**盗图原图 vs 历史原图并排对比**、**发货 vs 退回称重柱状图**、**IM 商家承诺原文**、**条款/判例溯源**以及 `settlement-mcp` 的 `Dry-Run` 资金变动单；
   - 提交终审时自动签发 `HMAC-SHA256` Token 执行幂等落账；勾选**“推翻 Agent 建议”**并填写纠偏理由，将异步触发判例记忆蒸馏。
3. **窗口 3 · `Memory & Time-Travel`（记忆治理与事件倒带回放）**
   - **判例记忆 Tab**：审核激活后台蒸馏的 `CANDIDATE` 判例；点击“模拟政策升版（如 `apparel_v2.0`）”可直观验证旧版 `ACTIVE` 判例批量转 `STALE` 失效；
   - **实体风控 Tab**：查看跨单风控记忆与时间衰减后的有效风险分，支持一键执行申诉软失效洗白（`INVALIDATE`）；
   - **事件回放 Tab**：选定任意 `dispute_id`，拖动 `seq_no` 时间轴滑块逐帧重建历史状态快照。
4. **窗口 4 · `Eval & Observability`（评测与可观测看板）**
   - 一键运行 64 条仿真对抗评测集与并发乐观锁压测，交互式展示 Baseline 对比柱状图、3 轮判例自进化折线图及 Langfuse 跳转入口。

---

## API 与 MCP 工具说明

### 核心 REST API（`api/main.py`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /health` | 查看运行模式（存储/队列/MCP/Mock）及各状态工单与记忆统计 |
| `POST /api/images/upload` | 上传举证图片至存储卷并返回 `image_id` |
| `POST /api/chat/route` | 前置三级意图路由 Dry-Run 预演（纯只读 `RouteDecision`，零副作用） |
| `POST /api/chat/dispatch` | 统一客服总入口：`IntentRouter` → `HANDLER_REGISTRY` 精确解耦分发 |
| `POST /api/disputes/start` | 同步发起售后仲裁，启动 FSM 并推进至 L1 结案 / L2 挂起 / L3 待审 |
| `POST /api/disputes/start-async` | 持久化异步建单（写入 `async_jobs` 表支持重试与 DLQ，替代裸 `asyncio.create_task`） |
| `GET /api/jobs/{job_id}` / `POST /api/jobs/{job_id}/retry` | 查询异步仲裁任务状态、重试次数及失败重驱 |
| `POST /api/payments/callback` / `GET /api/payments/reconcile` | 支付沙箱 HMAC 回调对账入口与账务对账汇总 |
| `GET /api/audit/logs` / `GET /metrics` | 不可变合规审计日志查询与 Prometheus 指标暴露 |
| `GET /api/disputes/{id}/stream` | Server-Sent Events (SSE) 实时推送各阶段推理与风控进度 |
| `POST /api/disputes/{id}/evidence` | L2 恢复接口：补充上传凭证、接受/拒绝协商或提交动态多轮还价（`COUNTER_OFFER`） |
| `POST /api/disputes/{id}/human-ruling` | L3 人工签核接口（RBAC `SPECIALIST`）：签发 HMAC Token、幂等结算并原子写入 Outbox |
| `GET /api/disputes/{id}/replay?seq_no=N` | Event Sourcing 倒带回放，重建历史任意 `seq_no` 状态快照 |
| `GET /api/outbox` / `POST /api/workers/relay-outbox` | 查看 Transactional Outbox / 死信队列状态并触发可靠中继 |
| `POST /api/workers/scan-timeouts` | 触发超时扫描（支持 `?simulate_advance_hours=25` 仿真超时） |
| `POST /api/memory/precedents/{id}/shadow-eval` | 激活前执行隔离沙箱 Shadow/Canary 回归门禁评估，确保零误伤 |
| `POST /api/memory/precedents/{id}/activate` | 审核激活 `CANDIDATE` 判例为 `ACTIVE`（RBAC `MEMORY_ADMIN`） |
| `POST /api/policies/upgrade` | 升级类目政策版本并支持按 `affected_clause_ids` 条款粒度精准失效旧判例（RBAC `MEMORY_ADMIN`） |
| `POST /api/memory/entities/{id}/invalidate` | 对跨单实体风控记忆执行申诉软失效洗白 |
| `POST /api/memory/gc` / `POST /api/memory/rtbf/{buyer_id}` | 触发记忆生命周期 GC（低分归档/过期会话与溢写清理）与合规被遗忘权（RTBF）擦除 |
| `GET /api/memory/sessions/{session_id}` | 查看前置轻量多轮会话槽位记忆状态 |
| `POST /api/eval/run` | 运行完整 64 条评测集 + 判例进化实验 + 并发压测 |
| `POST /api/eval/rag/run` / `POST /api/eval/router/run` | 分别运行 40 条 RAG 检索消融评测与 36 条意图路由专项评测 |

### 读写物理隔离 MCP 工具集

- **只读网关 `mcp-readonly`（`:8101`，供 `NativeAgentLoop` 并发调用）**：
  `get_order_snapshot` · `get_logistics_and_weight` · `search_im_messages` · `get_entity_risk_profile` · `check_image_duplicate` · `read_spill_slice`
- **受控写网关 `mcp-settlement`（`:8102`，质证循环物理不可见）**：
  `preview_settlement_dry_run` · `execute_settlement_refund`

---

## 环境变量配置参考

完整模板见 [`.env.example`](.env.example)，关键配置项如下：

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `STORAGE_BACKEND` | `sqlite` | `sqlite`（零 Docker 本地模式）或 `postgres`（PostgreSQL 16 + pgvector） |
| `QUEUE_BACKEND` | `inprocess` | `inprocess`（本地异步执行）或 `arq`（Redis + ARQ 独立 Worker） |
| `MCP_TRANSPORT_MODE` | `inprocess` | `inprocess`（进程内隔离调用）或 `http`（Streamable HTTP 独立微服务） |
| `MOCK_LLM` | `true` | `true` 为零费用确定性桩模式；设 `false` 并配置 `LLM_API_KEY` 调用真实模型 |
| `MAX_AUTO_REFUND_AMOUNT` | `50.00` | L1/L2 自动退款硬上限（元），超出必须持有合法人工 HMAC 审批签名 |
| `WEIGHT_MISMATCH_THRESHOLD` | `0.35` | 发货与退回物流称重偏差拦截阈值（35%） |
| `PHASH_HAMMING_THRESHOLD` | `6` | 跨单盗图 pHash 汉明距离判定阈值 |
| `SETTLEMENT_SIGNING_SECRET` | *(见模板)* | 人工审批 HMAC-SHA256 签名密钥（生产环境务必替换） |
| `LANGFUSE_ENABLED` | `false` | 设 `true` 并填入密钥即可上报全链路 Span 至 Langfuse |

---

## 测试与评测基准

### 运行自动化单元测试

```bash
pytest -v
```

当前覆盖 8 组共 **36 项自动化测试**（离线合成与沙箱模式验证通过）：
- `tests/test_fsm_concurrency.py`：非法状态跳转拦截、并发乐观锁竞态、Event Sourcing 回放与超时自动升级；
- `tests/test_settlement_safety.py`：超实付金额硬拦截、超自动额度无/篡改 HMAC 签名拦截、10 并发幂等防重复打款；
- `tests/test_antifraud_and_rag.py`：裁剪重压缩盗图 `pHash` 检出、166 条知识库四段式 RAG、Prompt 注入检测、跨单风控自动升级与洗白、判例生命周期与政策升版失效、`NativeAgentLoop` 拦截越权写工具；
- `tests/test_end_to_end_api.py`：FastAPI 全链路 E2E 测试（默认开启 Shared-Secret Header RBAC 鉴权）；
- `tests/test_v2_optimizations.py`：外发 PII 脱敏、防风控阈值探测话术隔离、中文地址归一化与 2 跳黑产团伙穿透、RBAC 鉴权、Transactional Outbox、SSE 流式进度推流、L2 动态多轮还价调解及 Shadow 回归门禁；
- `tests/test_intent_router.py`：三级漏斗 `IntentRouter`、`HANDLER_REGISTRY` 全覆盖、纯 FAQ/查单零副作用隔离与 36 条离线路由基准评测；
- `tests/test_memory_v3_optimizations.py`：人工平反防误写、不可变版本链与逐事件衰减、VIP 退货率双因子防误杀、2-Hop 校园驿站超级节点剪枝、判例 PII 脱敏/去重/冲突/双阈值/线上熔断/条款级失效、多轮槽位会话记忆、VLM 增量缓存、溢写分页回读及 GC/RTBF；
- `tests/test_p0_p1_p2_hardening.py`：默认 RBAC 与生产密钥 fail-fast 校验、MCP Bearer Token 中间件、受限 CORS、`async_jobs` 持久化重试与死信、同订单累计退款封顶、带过期时间戳 HMAC 审批 Token、支付沙箱回调对账、模型故障降级转人工（保留调用记录）、承运商称重容差、离线阈值校准、RAG 越界拒答率、Shadow/Canary 放量护栏、Prometheus `/metrics` 与审计日志。

### 运行离线确定性评测与阈值校准（支持 `--live` 切换真实模型）

```bash
# 1. 64 条离线合成仲裁评测（默认 MOCK_LLM=true；加 --live 可对接真实 LLM/VLM/Embedding API）
python -m eval.run_eval
python -m eval.run_eval --live

# 2. 40 条 RAG 消融 + 14 条 QA 答案/引用/越界拒答率评测
python -m eval.rag_eval

# 3. 36 条前置意图路由专项评测
python -m eval.router_eval

# 4. pHash / 称重差 / 实体风险分 离线阈值网格校准（输出 Precision / Recall / 误杀率 FPR / F1）
python -m eval.calibrate_thresholds
```

> 📌 **重要说明**：下表指标均为 **本地 `MOCK_LLM=true` 离线确定性合成评测集** 的实测验证结果（验证确定性状态机、安全护栏、检索管线与代码逻辑正确性），**不代表真实线上全量流量表现**。真实模型准确率、成本与延迟需在脱敏标注样本（见 `eval/datasets/`）上运行 `--live` 获取。

| 评测维度（离线合成基准 `MOCK_LLM=true`） | 单模型 Naive Baseline (模拟) | 本参考实现 (Native FSM + 确定性护栏 + 记忆) |
| :--- | :---: | :---: |
| 合成黑产与 Prompt 注入拦截率（32 条对抗用例） | `18.75%` | `100.0%`（离线确定性） |
| 合成样本超额 / 未授权 / 重复打款错误率 | `9.38%` | `0.0%`（离线确定性） |
| 64 条合成样本判责一致率 | `43.75%` | `100.0%`（离线确定性） |
| 规则条款引用核验通过率 | `34.38%` | `100.0%`（离线确定性） |
| 3 轮灰区判例自进化（冷启动 → 激活 → 升版失效） | — | `0% → 100% → 旧判例零误用`（离线确定性） |
| 10 并发乐观锁与资金幂等压测 | — | `FSM 1胜9拦截 / 结算 1落账9幂等重放` |

### 业务与技术对齐验收矩阵

| 业务点 | 当前技术实现 | 真实上线前需确认项 | 建议线上验收指标 |
| :--- | :--- | :--- | :--- |
| 售后进件与分流 | 三级路由 + 15min 槽位会话记忆 | 平台入口范围、允许自动处理白名单 | 路由准确率、澄清率、误建单率 |
| 举证有效性 | VLM 结构化抽取 + OCR + pHash/视觉指纹 | 法律/平台采信标准（发票、检测报告、开箱视频） | 证据采信准确率、人工复核率 |
| 空包与调包识别 | 承运商分级称重容差（SF/JD/YT/ZT）+ 2-Hop 图 | 各快递称重误差基线与轻小件豁免策略 | 欺诈召回率、正常买家误杀率（FPR） |
| 商品质量判责 | 4 阶段混合 RAG + 越界拒答门禁 + 引用核验 | 各类目细则例外项、生效日期与审核人 | 判责一致率、条款引用正确率、拒答率 |
| 灰区协商 | L2 动态还价区间 + 24h 挂起补证 | 补偿上下限、最大轮数、商家自动授权策略 | 协商成功率、平均处理时长 |
| 高风险升级 | L3 HITL + 模型故障强制降级转人工 | 审核排班、SLA 超时升级规则、必传证据清单 | 超时率、人工处理时长、模型降级率 |
| 退款结算 | 累计退款封顶 + 带过期 HMAC Token + 支付沙箱回调对账 | 真实支付渠道接入、异步回调幂等与日终对账 | 重复退款率、对账差错率 |
| 判例记忆 | 去重/冲突检测 + 动态原案 Shadow Gate + 推翻率自动熔断 | 审批权限归属与自动停用阈值 | 判例命中率、推翻率、回滚耗时 |
| 用户隐私与合规 | 前置 PII 脱敏 + RTBF 擦除 + 5 年法定账本保留边界 + 审计日志 | 各类数据保留期限与监管删除边界 | 删除覆盖率、合规审计通过率 |
| 系统运营 | Prometheus `/metrics` + 告警规则 + Langfuse / OTel 钩子 | 值班告警分级与预算上限 | P95 延迟、失败率、单案 Token 成本 |

### 运行 40 条 RAG 检索消融评测（166 条知识库）

```bash
python -m eval.rag_eval
```

实测结果保存至 `eval/reports/latest_rag_benchmark.json`（相比全量知识库直塞 Prompt 的 `15,006 tokens`，Top-4 父子补全召回仅需 **`470.7 tokens`**，**上下文 Token 节省 `96.86%`**）：

| 检索方案（消融对比） | Recall@3 | Recall@5 | MRR@5 | 跨类目污染率 | 平均延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Pure Vector（无类目过滤） | `80.0%` | `82.5%` | `0.6925` | `39.0%` | `14.3 ms` |
| 2. Pure BM25（无类目过滤） | `97.5%` | `97.5%` | `0.9375` | `18.5%` | `14.4 ms` |
| 3. Hybrid RRF（无类目过滤） | `97.5%` | `100.0%` | `0.9008` | `19.5%` | `13.6 ms` |
| 4. Hybrid RRF + 类目元数据过滤 | `97.5%` | `100.0%` | `0.9313` | **`0.0%`** | `6.4 ms` |
| **5. Full 4-Stage RAG（改写+过滤+RRF+精排+父子上下文）** | **`100.0%`** | **`100.0%`** | **`0.9500`** | **`0.0%`** | `16.5 ms` |

### 运行 36 条前置意图路由专项评测（9 类意图）

```bash
python -m eval.router_eval
```

实测结果保存至 `eval/reports/latest_router_benchmark.json`，将路由准确率与下游执行准确率物理拆分独立评估：
- **9 类意图分类准确率**：`100.0%`（36/36）
- **安全/法务红线逃逸率**：`0.0%`（Prompt 注入与食安十倍索赔/假货投诉 100% 在 Stage 1 锁死 `L3_FORCE_HITL`）
- **低置信度与缺单号拒识率**：`100.0%`（Stage 3 精准兜底转澄清，不盲目建单）
- **最小权限工具隔离率**：`100.0%`（FAQ / 拦截 / 澄清路由工具白名单严格为空，任何路由均不向模型暴露写接口）

---

## 项目结构

```text
ecom-arbitration-native/
├── docker-compose.yml              # PostgreSQL(pgvector) + Redis + MCP + API + Worker + Console + Langfuse
├── Dockerfile                      # 统一 Python 3.11 容器构建文件
├── pyproject.toml                  # 依赖管理与 pytest 配置
├── start_local.ps1                 # Windows 本地一键启动脚本
├── infra/
│   ├── init_db.sql                 # PostgreSQL 16 + pgvector 完整建表与索引脚本
│   ├── db.py                       # 统一异步 Repository 协议与后端工厂
│   ├── postgres_store.py           # 生产 PostgreSQL + pgvector + tsvector RRF 实现
│   └── sqlite_store.py             # 零 Docker 本地异步 SQLite 实现
├── engine/
│   ├── config.py                   # Pydantic Settings 全局配置
│   ├── fsm.py                      # DurableArbitrationFSM（合法跳转矩阵 + 乐观锁）
│   ├── event_store.py              # Event Sourcing 不可变日志与 Time-Travel 回放
│   ├── agent_loop.py               # 原生 Function Calling 循环（并发只读 + 熔断）
│   ├── model_router.py             # FAST / REASONING / VISION 分级路由 + Mock 模式
│   ├── context_budget.py           # Token 预算裁剪与超大工具输出落盘截断
│   └── telemetry.py                # Langfuse SDK 封装与本地 Span 追踪缓存
├── domain/
│   ├── schemas.py                  # Pydantic v2 强类型领域模型
│   ├── risk_gate.py                # 100% 确定性反欺诈与 L1/L2/L3 分级路由闸门
│   ├── guardrails.py               # 间接 Prompt 注入检测与零幻觉条款/金额核验器
│   └── orchestrator.py             # 端到端业务编排器
├── vision/
│   ├── storage.py                  # 图片存储后端抽象（可平滑切换 MinIO / S3）
│   ├── image_dedup.py              # 纯 CPU pHash + 64维零均值视觉指纹盗图查重
│   └── vlm_extractor.py            # VLM 结构化取证与 OCR 面单核验
├── memory/
│   ├── policy_rag.py               # jieba 分词 + BM25 + 向量 RRF 中文混合检索
│   ├── entity_memory.py            # 跨单实体风控记忆（多实体关联 + 衰减 + 软失效）
│   └── precedent_memory.py         # 判例程序性记忆（CANDIDATE / ACTIVE / STALE）
├── mcp_servers/
│   ├── readonly_gateway.py         # 只读业务观测 MCP 服务 (:8101)
│   ├── settlement_mcp.py           # 受控资金结算 MCP 服务 (:8102)
│   └── client_pool.py              # 读写隔离 MCP 客户端池（inprocess / http）
├── workers/
│   ├── queue.py                    # ARQ Redis / 本地异步任务统一分发器
│   ├── consolidation_worker.py     # 异步反思 Worker：更新实体记忆 & 蒸馏候选判例
│   └── timeout_worker.py           # 定时超时扫描器：24h 未补证自动升级人工
├── api/
│   └── main.py                     # FastAPI REST 网关
├── web_console/
│   ├── app.py                      # Streamlit 首页仪表盘
│   ├── api_client.py               # 纯 REST 前端客户端
│   └── pages/                      # 4 合 1 业务交互页面
├── data_seed/
│   ├── policies/                   # 生鲜 / 服饰 / 3C / 通用平台售后细则 Markdown
│   ├── generate_sample_images.py   # 合成举证图片与盗图样本生成器
│   └── seed_business_db.py         # 一键仿真数据初始化脚本
├── eval/
│   ├── golden_cases.py             # 64 条仿真对抗评测用例生成器
│   └── run_eval.py                 # 端到端评测、判例进化实验与并发压测脚本
└── tests/                          # Pytest 自动化测试套件
```

---

## 后续规划与开源协议

### Roadmap（已完成 P0–P2 工程加固 & 后续上线准备）
- [x] **P0 安全与可靠性加固（已落地）**：默认开启 Shared-Secret Header RBAC 鉴权（注：非 JWT）与生产密钥 fail-fast 校验；MCP HTTP 服务端 Bearer Token 中间件校验；受限 CORS 白名单；持久化 `async_jobs` 队列（含重试与 DLQ）替代裸 `asyncio.create_task`；同订单累计退款封顶 + 带过期时间戳 HMAC 审批 Token + 外部支付幂等号；模型故障强制降级转人工（保留调用记录与降级原因）
- [x] **P1 可信度与治理升级（已落地）**：脱敏标注样本集（`eval/datasets/`）；`--live` 真实模型评测开关与模式标记；pHash / 称重差 / 风险分离线网格阈值校准；RAG 答案覆盖率、引用准确率与越界拒答率评测；模型成本/P95 延迟/降级率/人工升级率统计；政策 `effective_from` 与 `approved_by` 治理字段
- [x] **P2 准落地基础设施（已落地）**：支付沙箱网关与 HMAC 回调对账、承运商分级称重容差模拟器、Prometheus `/metrics` + 告警规则 + OpenTelemetry 钩子、Shadow Mode / Canary 放量护栏、不可变 `audit_logs` + RTBF 法定保留边界说明、GitHub Actions CI 流水线（`.github/workflows/ci.yml`）
- [ ] **真实上线前置项**：接入真实支付与快递公司生产 API、在脱敏真实业务集上执行 `--live` 端到端评估与阈值标定、多副本 PostgreSQL/Redis/对象存储压测与灰度放量

### License
本项目采用 [MIT License](https://opensource.org/licenses/MIT) 开源。
