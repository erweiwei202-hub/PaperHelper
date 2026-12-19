# 科研论文问答 Agent 基线设计（2026-12-16）

## 目的

为后续实现和实验准备可执行的工程设计。基线先打通模型服务、现有 BM25、论文引用、完整会话和 CLI 的胶水流程。检索策略、提示词效果和简历指标留待固定数据集实验验证，不预先写成已取得的效果。

## 已有基础

- 项目语料位于 reference/corpus，包括 20 篇论文。
- corpus/chunks.jsonl 有 2,858 个包含论文、章节、原文行号和稳定 ID 的分块。
- myagent.bm25.search_bm25 提供 SQLite FTS5 BM25 排名、分数和块来源。
- myagent.chunk_store.lookup_chunk 可根据块 ID 回查块文本和原文位置。
- myagent CLI 已有 search、index、chunks、eval、validate 等入口。
- data/demo.jsonl 有多轮示例和边界样例。R100 与 D03 检索实验继续作为现存评测材料使用。

## 基线范围

基线主流程为 **NLU → Retrieve → Generate**。

NLU 调用 OpenAI 兼容模型服务，输入当前消息及完整对话历史，返回结构化字段 standalone_query、retrieval_query、intent 和 entities。

- standalone_query 是补全指代后可独立理解的问题。
- retrieval_query 是传给 BM25 的查询文本。
- intent 首版至少区分论文问答、澄清和越界请求。
- entities 保存相关论文、方法等关键对象。

Retrieve 接入现有 FTS5 BM25，首版 Top-5。搜索输出映射为统一证据记录，保留 chunk_id、paper_id、标题、章节、原文行号、正文、名次和分数。

Generate 使用同一个模型客户端，接收用户问题、独立问题、检索查询和 Top-5 证据，生成带引用 ID 的结构化回答。程序检查引用 ID 是否属于本轮 BM25 结果，再根据 chunk_id 回查并展示论文名与行号。

完整保存每轮原始用户消息、模型回答、意图与改写、检索结果、引用和时间信息。暂不做对话摘要或压缩。

## 系统数据流

    用户消息 + 完整会话历史
                 ↓
    NLU → standalone_query、retrieval_query、intent、entities
                 ↓
    BM25 Retrieve → Top-5 Evidence
                 ↓
    Generate → 结构化回答 + chunk_id 引用
                 ↓
    引用 ID 校验与来源回查
                 ↓
    完整轮次存档 + 阶段 Trace、usage、耗时和错误

## 计划代码边界

下列模块是逻辑边界。实现时优先复用现有模块和 CLI 入口，不为匹配目录而搬动旧代码。

    myagent/agent/
      models.py       Evidence、NLUResult、Answer、Message、Session、TurnTrace
      client.py       OpenAI 兼容请求、JSON 解析、错误与用量
      retrieval.py    现有 BM25 到 Evidence 的适配
      pipeline.py     NLU → Retrieve → Generate 编排
      memory.py       完整轮次会话保存与恢复，不做压缩
      trace.py        逐轮 JSONL 运行记录

从 python -m myagent 注册 chat 入口，提供单条 --message 与交互模式，并支持指定 --session 恢复会话。保留现有搜索、索引、分块和评测命令。

会话 JSON 计划保存至 data/sessions/<session_id>.json。逐轮 Trace 保存至 runs/chat/<session_id>.jsonl。运行数据遵从现有 runs/ 忽略规则，不把个人会话、密钥或临时输出提交入库。

## 模型服务配置

- API Base URL 由 PAPERHELPER_BASE_URL 环境变量提供。
- API 密钥由 PAPERHELPER_API_KEY 环境变量提供。
- 模型名默认为 deepseek-v4.1-flash-1214，允许 PAPERHELPER_MODEL 覆盖。
- 基线优先用 Python 标准库 urllib 调用兼容接口，减少单一 HTTP 调用的依赖。若 SDK 对结构化输出或重试确有必要，再单独记录依赖选择。
- NLU 和 Generate 请求都记录模型名、服务返回用量、耗时和状态。不把密钥写入配置、命令参数或 Trace。
- 超时、HTTP 错误、JSON 解析失败、缺必需字段均产生可读错误。缺密钥时指出环境变量名并停止请求。

已通过兼容接口查询到模型标识 deepseek-v4.1-flash-1214，模型信息给出的输入上限为 129,024 token、输出上限为 8,192 token。接口目录没有返回计价信息。该查询未验证项目请求格式、JSON 模式兼容性和实际费用。

## 数据契约

Evidence 包含 chunk_id、paper_id、title、section、line_start、line_end、text、rank、score。

NLUResult 包含 standalone_query、retrieval_query、intent、entities。结构解析后校验必需字符串非空、entities 为字符串数组，intent 属于允许值。响应无效时记录错误并停止本轮，不送入 BM25。

Answer 包含 answer、citations 和 insufficient_evidence。每条 citation 至少包含 chunk_id 和 claim。程序仅校验引用块是否属于本轮检索候选，不声称已校验引用的语义支持关系。无效 ID 的回答标记为校验失败，不作为已核实回答展示，同时写入 Trace。

Session 保存稳定 session_id、创建与更新时间、完整 Message 列表、轮次计数和 schema 版本。Message 保存 role、content、created_at、turn_id。TurnTrace 保存原始输入、NLU 输出、检索查询和命中、生成结果、引用校验、阶段耗时、模型 usage、状态和错误。

持久化带 schema 版本。损坏 JSON 或未知版本明确报错，不能静默创建空会话覆盖旧文件。状态先写同目录临时文件，完成后原子替换。每轮向 JSONL Trace 追加完整记录。

## 错误处理

| 情况 | 行为 |
|---|---|
| 空消息 | CLI 提示输入问题，不调用模型 |
| NLU 服务或结构错误 | 记录失败 Trace，不检索、不生成 |
| BM25 索引过期或不可用 | 提示检查或重建索引，不生成无证据回答 |
| BM25 零命中 | 将空证据交给 Generate 按结构化契约回答证据不足，并记录用量 |
| Generate 服务或结构错误 | 保存检索证据和错误阶段，允许用户修改问题后重试 |
| 引用 ID 不属于本轮候选 | 标记校验失败，不显示为已核实回答 |
| 会话状态损坏 | 显示文件路径与解析错误，不覆盖损坏文件 |

失败不删除此前保存的成功轮次。Trace 不含 Authorization header 或密钥。

## 实施顺序

1. 核对 BM25、块回查和 CLI 的函数接口与依赖状态。
2. 定义兼容客户端、结构化 JSON 解析和结果校验。
3. 适配 BM25 Evidence，并接入 lookup_chunk 来源回查。
4. 实现 NLU → Retrieve → Generate 单轮编排。
5. 实现完整会话状态原子存取。
6. 将各段结果、usage 和错误写入 JSONL Trace。
7. 注册 CLI 单轮与交互入口。
8. 以少量 demo 人工检查四轮对话，记录调用量、引用回查及失败表现。

## 基线功能验收

1. python -m myagent --help 同时显示既有命令和 chat。
2. 设置环境变量后，固定论文问题能完成两次模型请求。Trace 分开显示 NLU、Generate 调用及服务返回 usage。
3. 第二轮包含“它”的追问会把历史提供给 NLU，记录原问、standalone_query 和 retrieval_query。改写质量留给之后评测。
4. BM25 每轮最多返回五条 Evidence，每条有分数、块 ID 和原文位置。
5. Generate 返回结构化回答与引用 ID。合法引用可回查论文和行号，虚构或非候选引用被拒绝展示并记录 Trace。
6. 相同 session_id 重启后恢复完整消息，不同会话互相隔离。原始用户和助手消息均可从 JSON 回查。
7. 超时、HTTP 错误、JSON 格式错误、空检索和坏引用都产生可诊断结果。
8. 原有 search、index、chunks、D03 检索评测仍能运行。

验收只确认工程流程，不代表 Intent Accuracy、Query Rewrite Accuracy、Recall、引用准确率、拒答准确率或端到端成功率达到任何成绩。

## 后续实验边界

- 固定开发查询比较原始中文查询、独立查询和加入英文术语的检索查询。
- 首版保留 Retriever 接口。后续实现 BGE-M3、FAISS 和 RRF，以同题配对方式对照检索结果。
- 有候选与金标证据池后再接 Cross-Encoder，记录重排前后排名。
- 主流程可测后再判断是否拆 Reflect 并比较补检策略。
- 依据来源、人工核验、数据划分和指标语义设计新评测集。不能用规则客户端成绩替代模型实验。
- 当前不做会话压缩。先保存完整轮次，长会话成本与记忆一致性实验确认需求后再设计。
- Token 成本采用真实接口 usage 和核实过的计价计算。模型目录元数据不等于价格表。

## D06 上游评估：nano-cc

复现计划指定的两个 GitHub 地址需要分别记录。检查时 tyronnescott/nano-cc 仍是独立仓库，Apache-2.0，当前 main HEAD 为 567e557286b760ce74cf61bd97787fed9e637b66。SafeRL-Lab/nano-claude-code 的 GitHub 仓库页当前将 canonical repository 指向 SAIL-Research-Lab/cheetahclaws；其当前 main HEAD 为 4810d3271b786a094ee8ab10995fc0a73450ebe7，也采用 Apache-2.0。仓库名、分支和提交会变化，实际决定接入时必须记录锁定的 commit 和许可证文件。

上游 agent.py 展示了适合参考的最小核心循环：把用户消息加入 provider-neutral history，调用 provider，遇到模型 tool call 时分发工具并将工具结果加回 history，再次调用模型，直到模型返回最终文本。核心对象包括会话状态、ToolStart/ToolEnd/TurnDone 事件和 run(...) 生成器。配套 tool_registry.py 将工具 schema 与执行分发集中管理；较新仓库另有 provider 适配、session store、usage 统计和压缩模块。新版仓库的架构文档明确其已经扩展成大型编程 Agent，集成权限、文件/终端工具、多 provider、预算、压缩、MCP、插件和其他扩展。

| 路线 | 当前项目需新增或维护 | 适合当前基线的程度 |
|---|---|---|
| 直接复用 nano-cc/cheetahclaws 整个 Agent runtime | 需对齐其 AgentState 和 provider-neutral message schema，接入 tool registry，再排除或配置隔离其编码工具、权限、配置、session store、compaction 及扩展依赖；需跟随上游变化与兼容性 | 可获得完整模型工具调用循环，但明显超出当前仅需三段串行调用和两个受限论文工具的范围 |
| 从零建立本地 NLU → Retrieve → Generate | 需要自写请求、history、工具分发和事件追踪胶水 | 与已选主流程直接匹配，但容易重新实现上游已有的循环、消息格式与事件模式 |
| 参考最小循环，适配本地模型/工具接口 | 复用中性消息历史、tool call 往返、事件生成器和注册表思路；只实现 search_papers(query, top_k)、retrieve_chunk(chunk_id)，会话与领域 Trace 沿用本项目数据结构 | 当前建议方案，保留 D06 的上游学习价值，同时限制接入边界和额外依赖 |

**当前建议**　基线先按三段流程交付，参考 tyronnescott/nano-cc 当前最小 agent.py 的调用循环与工具结果回填，不直接安装或复制整个 Nano Claude Code/cheetahclaws 项目。原因是两个受限的只读论文工具与固定的 NLU → Retrieve → Generate 步骤暂时不需要通用编码 Agent 的全部权限、工具集和扩展系统。以后如果问题变成“模型需要在多种工具之间自主决策并多次调用”，再以单独的 D06 复盘比较完整 runtime 的复用成本。

该建议不代表已决定上游接入实现；如果选择整库复用，开发前需在隔离分支 pin commit，实测模型调用、DeepSeek tool-call 往返、工具错误回填、session 恢复、原有 CLI 回归及实际依赖，再决定集成范围。两仓均为 Apache-2.0，复用或复制代码仍应随源文件保留许可与版权声明，并检查依赖的各自许可证。

**模型决定与程序控制**　按上面建议的胶水循环，程序固定先请求 NLU、执行 BM25、请求 Generate；程序校验 JSON 字段、限制可调用工具及引用候选、保存状态和错误。模型只决定 NLU 结构化文本，以及基于候选证据组织答案和提出引用。后续若改成自主工具循环，模型选择工具及参数，程序控制 schema 校验、工具白名单、执行、超时、轮数上限、异常回填与终止条件。

**Trace 的定位路径**　每轮使用稳定 turn_id。阶段记录携带开始/结束时间、输入摘要、输出摘要、model、usage、query、Top-5 chunk IDs、工具参数、状态和错误。总耗时用于找到最慢阶段，模型调用耗时和本地 BM25/回查耗时分别记录；阶段内部可再细分请求与解析用时。复现计划提到的 /trace、/corpus、/new、/exit 是 D06 完整交互阶段的候选命令。基线先确定非交互 CLI、会话恢复与 trace 查看入口，交互 slash-command 外观留到 D06 接入时决定。

## 待真实调用核实

服务对 response_format=json_object 的支持、真实 usage 字段、超时和错误行为，都需用小样请求验证。首次连通性调用不纳入质量指标。实际服务地址由环境变量传入，模型名以最终配置为准。

实现后把真实命令、代码入口、Trace 路径、阶段调用数、usage、人工引用核对结果和未覆盖项补入进度记录。若实现与设计有差异，应同步修订本文档。
