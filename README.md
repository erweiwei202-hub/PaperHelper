# PaperHelper · 科研论文多轮问答与评测

用中文追问 20 篇英文论文，核对每条论断的原文出处。PaperHelper 是一个 Python 命令行项目，支持跨篇比较、条件更正、定向补检和会话恢复。评测程序复用同一套问答逻辑，能从一次失分回查当时的查询、模型看到的证据和逐项判分。

[快速开始](#快速开始) · [系统架构](#系统架构) · [检索结果](#检索结果) · [问答与记忆评测](#问答与记忆评测) · [Wiki 与策略改进](#wiki-与策略改进) · [项目进度](进度.md)

**当前规格**：[Wiki 检索与策略改进一次性实验规格](.scratch/paper-agent-wiki-strategy/spec.md)。先完成既有 Agent 模块实验，依据成绩选定并冻结基线，再比较 Wiki 与策略改进，最后汇总结果并交付项目简历。

> **当前进展 · 2026-12-24**　默认检索方案 P1-DR 在 60 道验证题中有 **40 道**找齐了回答所需的原文。真实多轮问答已进入开发评测，基线仍有失败轮次和待审项。Wiki 检索与自动策略改进已完成实验设计，等待基线收尾和分阶段验证。

## 从一道跨论文问题看项目

> WebArena 的网站导航任务和 SWE-bench 的补丁修复任务，各自检查什么来判定任务成功？

这道开发题有三个必要证据点。WebArena 用程序检查执行轨迹中的网站状态是否符合目标。SWE-bench 要求 **FAIL TO PASS** 和 **PASS TO PASS** 两组测试都能找到并全部通过。两处原句分别在 WebArena 第 517–522 行、SWE-bench 第 2195–2198 行。[DEV-012 原题、摘录和块 ID](data/retrieval/dev/DEV-012.json)

实际运行中，P1-DR 的前 20 个候选只覆盖 SWE-bench 的两个要点，重排后这两项都进入前五。要点召回为 **2/3**，完整命中记 **0**。WebArena 的证据在召回阶段就已缺失，重排只能调整已有候选的顺序。读者可以在逐题结果中搜索 `p1-dense-rerank-8487f0e762ed` 和 `DEV-012`，比较 `covered_facets_at_20` 与 `covered_facets_at_5`。[原始排名](data/retrieval/formal-dev-v1/runs/retrieval/p1-dense-rerank-8487f0e762ed/questions/DEV-012.json) · [逐题计分](data/retrieval/formal-dev-v1/reports/report-bdc8768dc6657e57/question-results.json)

同一个问题交给 Agent，还要看它能否发现缺少 WebArena 的依据、定向补检，并给两篇论文的结论分别附上正确引用。

## 快速开始

以下命令在仓库根目录用 PowerShell 执行，实测环境为 Windows、uv 和 Python 3.11.15。首次克隆时创建项目环境，已有 `.venv` 时从第二行开始。

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt
./.venv/Scripts/python.exe -X utf8 -m myagent --help
```

### 用仓库里的证据包复算检索成绩

首次体验可以直接运行这两条命令。程序读取已归档的排名和冻结标注，重新计算逐题分数与报告摘要。模型权重、原始论文 TXT 和 API 密钥均可省去。

```powershell
./.venv/Scripts/python.exe -X utf8 -m myagent formal-evidence replay data/retrieval/formal-dev-v1
./.venv/Scripts/python.exe -X utf8 -m myagent formal-evidence replay data/retrieval/validation-v3
```

| 证据包 | 预期终端输出 | 归档报告 |
|---|---|---|
| T11 开发集 | 配置 12，逐题 720，报告 ID 以 `bdc8768d` 开头 | [汇总](data/retrieval/formal-dev-v1/reports/report-bdc8768dc6657e57/report.json) · [同题配对](data/retrieval/formal-dev-v1/reports/report-bdc8768dc6657e57/pair-comparisons.json) |
| T13 验证集 v3 | 配置 4，逐题 240，报告 ID 以 `0504946d` 开头 | [汇总](data/retrieval/validation-v3/reports/report-0504946d8988f914/report.json) · [逐题结果](data/retrieval/validation-v3/reports/report-0504946d8988f914/question-results.json) |

### 在本地跑一组离线问答

仓库包含分块和清单。核验引文还需要本机的原始论文，将与元数据版本匹配的 20 份 TXT 放到 `reference/corpus/papers/text/<paper_id>.txt`。遇到“来源 TXT 不存在”时，按报错路径补齐文件，核对 `text_sha256` 后重试。[论文清单](reference/corpus/selected_papers.md) · [版本和校验值](reference/corpus/papers_meta.jsonl)

```powershell
./.venv/Scripts/python.exe -X utf8 -m myagent chunks check
./.venv/Scripts/python.exe -X utf8 -m myagent.evaluation.agent_eval run --card QA-pilot --dataset data/agent_eval/pilot-qa-draft-v3.json --mode offline --run-id readme-qa
./.venv/Scripts/python.exe -X utf8 -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/QA-pilot/readme-qa
```

预期块库校验通过，共 20 篇、2,858 块。离线模式用固定模型响应、本地检索替身和固定裁判跑完 4 组四轮会话，最后输出 `status: ok`、`units: 16`。同一版本中断后在原 `run` 命令末尾加 `--resume`。重新独立运行时换一个 `--run-id`。

### 用真实模型连续追问

在上述语料基础上，准备 BGE-M3 和 BGE reranker v2-m3 的 ONNX INT8 权重及分词器，分别放入 `models/bge-m3/` 和 `models/bge-reranker-v2-m3/`。设置 OpenAI 兼容服务的环境变量 `PAPERHELPER_BASE_URL`、`PAPERHELPER_API_KEY` 和 `PAPERHELPER_MODEL`。首次构建 Dense 索引后可复用 `.cache/dense/`。[向量模型文件](myagent/retrieval/bge.py) · [重排模型文件](myagent/retrieval/rerank.py) · [模型客户端](myagent/llm/client.py)

```powershell
./.venv/Scripts/python.exe -X utf8 -m myagent index --method dense
./.venv/Scripts/python.exe -X utf8 -m myagent paper-agent chat --session-id reading-01
```

试着依次输入“Self-RAG 每一步都会检索吗？”和“它怎样评价取回的段落？请给出论文原句。” 用相同的会话 ID 继续追问。会话和追踪默认写入 `runs/paper-agent/local/` 下的 `sessions/` 和 `traces/`。

## 系统架构

```mermaid
flowchart TD
    P[20 篇论文与元数据] --> K[2858 个带原文位置的证据块]
    K --> I[BM25 与 Dense 索引]
    U[原问与本会话历史] --> C[组装上下文与有效条件]
    C --> A{模型选择动作}
    A -->|search_papers| R[检索前 20 块并重排]
    I --> R
    R -->|最多 5 块| V[本轮可见原文]
    A -->|retrieve_chunk| H[核对来源与版本后回查]
    K --> H
    H --> V
    V -->|按调用 ID 回填| A
    A -->|结束本轮| O[校验引用并输出回答、澄清或证据缺口]
    O --> S[会话、逐次尝试与工具追踪]
    S --> E[规则检查与匿名评审]
    G[独立保存的评分要点和标准证据] --> E
    E --> T[逐轮结果、配对和离线复算]
```

| 模块 | 关键输入与输出 | 代码入口 |
|---|---|---|
| 语料与索引 | 1,000 字符滑窗、重叠 200 字符。用 `chunk_id` 关联论文、章节、行号、正文和版本 | [分块](myagent/corpus/chunking.py) · [块库](myagent/corpus/chunk_store.py) |
| 检索 | 记录有效查询、候选与最终名次。默认 P1-DR 用 BGE-M3 生成 1,024 维归一化向量，FAISS 精确内积搜索后用交叉编码器重排 | [检索策略](myagent/retrieval/strategy.py) · [向量索引](myagent/retrieval/vector_store.py) · [重排](myagent/retrieval/rerank.py) |
| Agent 工具循环 | `run`、`chat`、`batch` 共用 `run_agent_turn`。一次输入对应一轮，分别记录模型请求、工具调用与重试。`recover` 封存中断尝试并列出已选轮次 | [命令行](myagent/cli/agent.py) · [执行器](myagent/agent/runner.py) · [会话存档](myagent/agent/store.py) |
| 记忆与引用 | 请求按预算装入近期对话和有效条件。输出含 `action`、`answer`、`claims`、`citations`、`gaps` 与终止原因。只有本轮可见且能回查原文的证据可供引用 | [上下文](myagent/agent/context.py) · [记忆写入](myagent/agent/memory.py) |
| 评测 | 执行端只接收原问、允许的历史和配置。评分端独立读取目标动作、必要项和标准证据，输出严格成功、失分原因和配对差 | [评测 CLI](myagent/evaluation/agent_eval.py) · [运行编排](myagent/experiments/agent_evaluation.py) · [评分](myagent/evaluation/agent_scoring.py) |

`paper-agent` 适配 nano-cc 的消息状态和工具注册机制，模型决定何时拆题、补检或澄清。程序只开放上图两个论文工具，默认每轮最多搜索 2 次、调用工具 5 次、请求模型 6 次，限时 90 秒。顶层 `chat` 保留早期的 NLU → Retrieve → Generate 基线。[Agent Harness 规格](.scratch/paper-agent-harness/spec.md) · [上游版本与改动](docs/nano-cc适配记录.md) · [Apache 2.0 许可](THIRD_PARTY_LICENSES/nano-cc-LICENSE.txt)

## 检索结果

**Complete Evidence Hit@5** 统计前五块合起来覆盖全部必要要点的题数。每题每块在所有配置间共用一份标注，成功返回空结果的题计零分。试验阶段用 12 题校准，正式开发用 60 题比较 12 个配置，再冻结其中 4 个配置进入 60 题验证。两侧目标论文各 10 篇，检索范围始终为全部 20 篇。

| 配置 | 查询与候选来源 | 开发集 T11 | 验证集 T13 v3 |
|---|---|---:|---:|
| P1-B | 中文独立查询 → BM25 | 13/60 | 16/60 |
| **P1-DR** | 中文独立查询 → Dense → 重排 | 38/60 | **40/60** |
| P2-H | 自动英文改写 → BM25 与 Dense 融合 | 33/60 | 32/60 |
| P2-HR | 自动英文改写 → 融合 → 重排 | **39/60** | 36/60 |

P2 为每题保存并复用一份英文查询。混合检索两路各取前 20，按等权 RRF（`k=60`）融合到前 20。验证集上单看 P2-H → P2-HR，开启重排后新增 5 题、持平 54 题、丢失 1 题。P1-DR 与 P2-HR 同时改变查询和候选来源，适合比较整套方案。[检索评测规格](.scratch/paper-retrieval-evaluation/spec.md) · [十二个配置与命令](docs/T11正式实验方案.md#十二个配置与准确入口)

检索与重排使用真实模型。开发和验证分别由 AI 逐项复核 2,761 和 2,242 个题块对，独立人工盲审均为 0。验证题首次使用后修订到 v3，成绩仅描述当前题面和冻结标注下的证据覆盖。T14 接入演示的理解与生成采用固定响应。[T11 开发报告](docs/T11正式实验报告.md) · [T12 选型冻结](docs/T12选型与验证冻结.md) · [T13 验证报告](docs/T13独立验证报告.md) · [T14 接入报告](docs/T14最终实验报告.md)

## 问答与记忆评测

自然会话沿用本配置前轮的实际回答。**严格任务成功**要求动作合适、必要项完整、条件与事实正确、引用有效、预算与追踪合规。例如离线样例 `qa-dev-01-r1` 的回答提到检索与自我反思，引文有效，却漏了按需检索和反思标记的评价对象，因此覆盖 1/3，严格失败。[逐项判例](docs/paper-agent评测验收-v2.md) · [评测与记忆规格 v2](.scratch/paper-agent-evaluation/spec.md)

### 离线验收

| 任务 | 怎么比较 | 固定响应与固定裁判结果 |
|---|---|---|
| QA-pilot | 4 组连续对话，含 10 轮应答和 6 轮其他动作 | 严格成功 13/16，四轮全对 2/4 组 |
| M1 | 固定末问和最近三轮，只改变窗口外的关键条件。比较共享键 `shared` 与分字段写入 `slot` | 两侧都正确才得分，配对成功 0/6 → 6/6。另有 4 道控制题，两组各通过 4/4 |

M1 的例子是把 Self-RAG 的任务条件从多数任务改为 ALCE。即使后面只追问“阈值是多少”，也要区分 0.2 与 0。离线结果用于验证状态更新、计分和恢复，人工抽查 0，服务端 Token 与费用未知。以下命令重新执行两个配置并核验 32 个目标轮。[M1 实验卡](docs/Agent记忆实验卡-M1.md) · [固定历史与原文](docs/记忆更新实验方案.md)

```powershell
./.venv/Scripts/python.exe -X utf8 -m myagent.evaluation.agent_eval run --card M1 --dataset data/agent_eval/m1-draft-v1.json --mode offline --run-id readme-m1
./.venv/Scripts/python.exe -X utf8 -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/M1/readme-m1
```

### 真实模型开发评测

通用题库规划开发、封存验证各 130 个单元。当前开发稿含 130 条待复核记录，验证侧为模板。下表给出每侧配额，M1 独立计分。[开发稿](data/agent_eval/development-draft-v1.json) · [评测集设计](docs/Agent评测集设计.md) · [全量开发实验卡与运行命令](docs/Agent全量开发实验卡-v2.md)

| 实验 | 计分单位 | 固定条件下考察的选择 |
|---|---:|---|
| Q 主问答 | 15 组 × 4 轮 | 每轮最多搜索 1 次（`zq1`）或 2 次（`zq2`），看严格成功和四轮全对 |
| D 决策 | 20 例 | 固定决策前状态，看首个动作是否属于允许集合 |
| F 故障 | 18 例 | 自然返回与单次故障注入配对，记录实际触发、恢复和正确停止 |
| C 上下文 | 32 轮 | 8K、16K 各比较 A 的近期窗口、裁剪与去重，以及 B 增加的结构化记忆、证据目录和按需回查。N 复用这批题，另测预算触发的模型摘要 |

本地运行 `q-live-20261224-001` 的初始汇总中，`zq2` 完成 36/60 轮，两配置合计 7 项待审。这里的 36 是执行完成数。收尾时核对计划和尝试记录，某轮修复若改变后续可见历史，从该轮续跑受影响的会话分支。[当前进度](进度.md) · [基线复用条件](.scratch/paper-agent-wiki-strategy/spec.md)

**如何复查一次失分**　打开本机 `runs/paper-agent/<卡名>/<运行号>/`，在 `reports/units.jsonl` 搜题号，沿 `evidence_links` 查看 `raw/` 的请求、工具返回与引文，再到 `reviews/` 查匿名判分理由。`reports/summary.json` 汇总分母与异常，`reports/pairs.json` 列出配对得失。首个完成且合规的尝试计分，所有失败尝试和成本保留。`score` 根据存档另存重算版本，`verify` 核对摘要、逐题与汇总。

## Wiki 与策略改进

**以下是待验证的设计。** 两条实验线共用选定并复核后的 60 轮 Agent 基线，分别切换检索候选来源和一条冻结的行动规则。模型、会话起点、记忆、工具预算和评分口径固定。净增按处理组独自成功数减去对照组独自成功数计算。[一次性实验规格](.scratch/paper-agent-wiki-strategy/spec.md) · [任务书](.scratch/paper-agent-wiki-strategy/任务书.md)

**Wiki 召回**　先用 Self-RAG、Self-Refine 和 Reflexion 核对事实条目到原文块的映射。Markdown 供 Obsidian 阅读，SQLite 保存可重建的链接和来源。用 BGE-M3 匹配事实条目，映射回原文块后与 Dense 各取至多 20 块，等权 RRF 融合，再交给同一个重排器。Agent 最终看到的仍是至多五块论文原文。

**自动策略**　从与计分会话隔离、经过复核的行为失误中提炼一条规则，写明触发条件、行动和停止条件。历史材料不足时最多补采 4 组四轮会话。仍缺有效案例时停止该分支。策略组继续使用原始 P1-DR。

| 阶段 | 进入下一阶段或判定改善的条件 |
|---|---|
| Wiki 检索 | 60 道开发题完整命中净增至少 3 题，再在预先封存的 30 道同库新题上净增至少 2 题。每阶段 10 道跨篇题的完整命中数均须持平或增加 |
| Wiki 问答与策略问答 | Wiki 通过两次检索对照后进入问答。策略分支可独立开展。两者各自对比原始基线，60 轮中严格成功净增至少 3 轮，误拒数持平或减少 |
| 条件式递归改进 | 仅在策略问答达标后，更新一次策略生成提示词。原版和新版用相同反馈各生成一条规则，在封存的 8 组四轮新对话上比较，目标为 32 轮中净增至少 2 轮，误拒数持平或减少 |

## 开发与复现资料

- **读代码**　[模块边界](docs/architecture/代码目录与模块边界.md) · [架构决策](docs/adr/) · [四轮问答样例](docs/ClaudeCode论文问答设计.md) · [上下文压缩](docs/上下文压缩策略.md) · [开发验收](docs/paper-agent开发验收.md)
- **查检索实验**　[12 题探索](docs/试验矩阵验收.md) · [候选池盲审](docs/候选池盲审.md) · [标注修正](docs/标注修正重算.md) · [证据复核](docs/证据复核报告.md) · [冻结与统一重算](docs/标注冻结与统一重算.md)
- **复核问答**　[首批题面与证据](docs/Agent首批通用题复核.md) · [QA-pilot 实验卡](docs/Agent通用探索卡-QA-pilot.md) · [代码审查与回归](docs/Agent代码审查与下一阶段规划.md)
- **继续项目**　[进度与交接](进度.md) · [复现计划](复现计划.md) · [实验手册](实验手册.md) · [术语表](GLOSSARY.md) · [协作约定](AGENTS.md)

正式实验逐卡确认问题、唯一处理、固定条件、同题分母、预算和允许结论。运行后在同一张卡补入原始记录、配对得失、失败与复核量。

全量测试还需要匹配的 PDF，放在 `reference/corpus/papers/pdf/` 下。执行 `./.venv/Scripts/python.exe -m pytest -q -rs` 可查看通过数和模型相关用例的跳过原因。
