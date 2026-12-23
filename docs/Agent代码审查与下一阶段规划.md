# Agent 代码审查与下一阶段规划

2026-12-23 · 当前工作区审查 v1 · [项目入口](../README.md) · [开发验收](paper-agent开发验收.md) · [正式规格](../.scratch/paper-agent-harness/spec.md)

## 修复状态 v2

2026-12-23 已完成下述 12 项修复并增加回归。下文保留审查 v1 的反例和判断，作为修复前记录。源码随后按业务职责归入子包，当前入口为 [Agent 运行器](../myagent/agent/runner.py)、[存档与锁](../myagent/agent/store.py)、[上下文渲染](../myagent/agent/context.py)、[用量聚合](../myagent/agent/usage.py)、[模型协议客户端](../myagent/llm/client.py)、[CLI 边界](../myagent/cli/agent.py)及[评测校验](../myagent/evaluation/agent_eval.py)。

| 编号 | 修复结果与验收方式 |
|---|---|
| S1 | 会话读改写在进程内线程锁和文件锁内串行。并发写入测试确认双方轮次均保留 |
| S2 | 重试前校验并采用归档原问，问题不一致时在模型调用前拒绝 |
| S3 | 已计分轮拒绝启动新尝试。计分前并发启动的尝试完成后都封存，后完成者不替换首个计分选择 |
| S4 | batch 按 `unit_id` 或输入文件行生成稳定身份，续跑直接复用已完成归档。显式新 `turn_id` 可创建轮次 |
| S5 | Agent CLI 捕获存档错误，输出含 kind、会话和路径的 JSON 诊断并返回 2 |
| S6 | 模型客户端网络边界转换扁平工具调用为标准 Chat Completions 字段，严格 HTTP 桩完成工具后正常终止 |
| S7 | 模型和工具采用剩余时限。模型返回后复核截止时间，迟到响应保留，尝试以超时失败封存 |
| S8 | 运行器与存档共用用量聚合。完整总量与字段级已知小计分开，缺失总量保持 `null` |
| R1 | 条件按对象、范围、指标和输出分别保存。更新只替换同字段，撤销、对象切换与歧义保留来源 |
| R2 | validate、manifest、freeze、load 共用来源继承检查，并保存、复核论文划分元数据与摘要 |
| R3 | 在最终上下文渲染处对同版本块去重，原始工具结果完整保留，最终模型请求只含一份正文 |
| R4 | `validate --complete` 接入配额完整校验，缺项时非零退出 |

修复后 Agent、评测与模型客户端聚焦测试为 **90 passed**，项目全套为 **445 passed，2 skipped**。两项跳过为既有本地模型权重缺失。验证使用离线固定响应及本地 HTTP 桩，真实模型、人工裁决和盲审调用均为 0。复现命令为 `./.venv/Scripts/python.exe -X utf8 -m pytest tests/agent tests/evaluation/test_agent_eval.py tests/llm -q` 和 `./.venv/Scripts/python.exe -X utf8 -m pytest -q`，结果记录在[进度](../进度.md)。

## 做出了什么

现有 Harness 已具备工具循环、证据回查、上下文 A/B、尝试存档和评测契约，本轮离线审查复现了 12 项边界问题。下一阶段建议先修复执行与记录的一致性，再开展共同审题及模型实验。

审查基准为 `HEAD=2a8cc8d17699cb7dedfa7fd25114e7e055543732`，同时纳入当前工作区已修改及未跟踪的 Harness 文件。范围包括新增 Agent 的正常入口、上下文、持久化、评测冻结及其调用的模型客户端。本次实际修改范围为文档。

| 检查 | 实测结果 | 来源与范围 |
|---|---|---|
| Agent 聚焦回归 | 73 passed，3.32 秒 | 已有六个测试文件，固定响应及玩具检索资源 |
| 项目全套回归 | 426 passed，2 skipped，229.28 秒 | 当前工作区，既有两项本地模型权重缺失跳过 |
| Standards 工程边界审查 | 8 项，5 项 P1、3 项 P2 | 临时存档、固定响应、本地 HTTP 桩、合成用量 |
| Spec 规格符合性审查 | 4 项，2 项 P1、2 项 P2 | 固定历史、重叠检索结果、合成评测记录和 CLI |
| 本轮真实模型调用／正式实验 | 0／0 | 所有复现均为离线诊断 |
| 本轮人工题目裁决／盲审 | 0／0 | 代码审查与反例由 AI 完成 |

P1 表示会影响执行、原始记录或后续实验有效性，应在依赖它的运行前修复。P2 表示局部契约、成本统计或可恢复性问题，仍需纳入下一阶段验收。

一个具体例子是 `original question` 的失败轮次被传入 `different question` 重试。实际模型回答第二道题，存档轮次仍保留第一道题，并选中第二次尝试计分。从题面回查答案时就会配错。现有成功用例未覆盖该输入组合，因此 426 项回归通过与这项错误能够同时出现。

## Standards

本轴依据仓库 AGENTS.md 的原始记录、跨窗口续跑及可追溯要求，结合工程边界和代码职责审查。下列问题均已通过离线反例复现，代码异味判断另放在架构部分。

| 编号 | 级别 | 位置 | 触发及实际影响 | 修复验收 |
|---|---|---|---|---|
| S1 | P1 | [存档写事务](../myagent/agent/store.py)、[保存](../myagent/agent/store.py) | 两个写入者各自加载会话，B 完成并计分后，A 用旧快照覆盖，B 整轮静默消失 | 读改写具备跨进程互斥或版本冲突检查。完成和计分记录在确定性交错测试中保留 |
| S2 | P1 | [运行器](../myagent/agent/runner.py)、[重试查找](../myagent/agent/store.py) | 重试已有 turn_id 时未校验 message，另一问题的答案可被计入原轮 | 模型调用前核实原问，采用存档原问或拒绝不一致输入 |
| S3 | P1 | [运行器](../myagent/agent/runner.py)、[计分选择](../myagent/agent/store.py) | 已计分轮再次成功，封存时抛 scoring_attempt_already_selected，新尝试留在 running，recover 会误标 interrupted | 执行前拒绝重复运行，或封存新尝试并保留原计分选择。终态与选择规则分别校验 |
| S4 | P2 | [Agent CLI](../myagent/cli/agent.py)、[begin_attempt](../myagent/agent/store.py) | 新 batch 显式指定 turn_id 会 turn_not_found，省略后两次提交同一行生成两个计分轮次 | 区分创建与重试，保存计划单位到 turn 的稳定映射，续跑能核实已完成单位 |
| S5 | P2 | [CLI 主入口](../myagent/cli/research.py)、[AgentStoreError](../myagent/agent/store.py) | recover 遇到损坏存档时专用异常穿透 CLI，输出 traceback | 命令边界处理 AgentStoreError，输出 kind、定位信息及非零退出码 |
| S6 | P1 | [消息适配](../myagent/llm/nano_cc_adapter.py)、[模型客户端](../myagent/llm/client.py) | 内部扁平 tool_calls 直接发送到 Chat Completions，严格检查 type/function 的服务在工具后第二次请求返回 400 | 统一内部消息到服务协议的转换，用真实客户端加本地严格 HTTP 桩跑通搜索后回答 |
| S7 | P1 | [时限检查](../myagent/agent/runner.py)、[模型返回处理](../myagent/agent/runner.py) | 仅在循环前查时限，模型跨过截止时间后返回 clarify，仍 status=ok，可自动计分 | 模型和工具返回后复核截止时间，超时封存失败。适配器使用剩余时限 |
| S8 | P2 | [用量聚合](../myagent/agent/usage.py)、[存档累计](../myagent/agent/store.py) | 部分请求用量缺失时，聚合把未知字段变成 0，已有字段只报局部和 | 分字段保留完整性及 null，已知小计单列，运行器与存储层共用一致语义 |

### S1 至 S5 的观察

并发复现通过暂停 A 的 `_save` 构造合法交错。放开 A 前会话为 `[(B, ok)]`，放开后变为 `[(A, running)]`，两个写入者均未报错。原子替换覆盖单次文件写入，读改写事务仍有缺口。线程复现足以证明该交错，跨窗口进程也会使用相同磁盘协议，修复需覆盖跨进程竞争。

重试复现中，归档原问为 `original question`，模型请求问题为 `different question`，该尝试获得计分选择。在单独从成功轮起点执行的复现中，再次运行抛 `scoring_attempt_already_selected`，尝试状态为 `['ok', 'running']`。附录 A 将其串接在 S2 失败轮之后，因此整段运行显示 `['error', 'ok', 'running']`，末项仍是未封存尝试。

相同单行 batch 连续执行两次，两次退出码均为 0，归档两轮。新批次指定 `turn_id=question-001` 又会报 `turn_not_found`，当前接口还无法直接承担计划单位的稳定续跑。损坏存档写入 `{bad` 后，recover 抛 `AgentStoreError(kind='corrupt_archive')`，复现中原文件保留。

### S6 至 S8 的观察

HTTP 桩第一次返回项目约定的 JSON 工具动作。第二次请求中的调用形如 `{"id":"s1","name":"search_papers","arguments":{"query":"Self-RAG"}}`，缺少标准 Chat Completions 的 type 和嵌套 function，其 arguments 也尚未序列化为字符串。严格桩拒绝第二次及随后重试，最终以 model_error 结束，共 3 次 HTTP 请求。宽松服务的容忍程度需另测，本轮已经定位到当前客户端发出的协议字段。

固定模型延迟 30 毫秒，单轮上限设为 10 毫秒，实测约 31 毫秒后仍得到 ok/clarify。最终封存通过 `status == ok` 自动选择计分，返回后必须再核对截止时间。真正限制阻塞时长还需要客户端及工具支持剩余时限。

用量输入为一条仅 input_tokens=7 可用的记录和一条全部未知的记录，聚合得到 `available=true, input_tokens=7, output_tokens=0, total_tokens=0`。这里后两项实际未知，输入总量也只知道部分请求。

## Spec

本轴依据正式规格第 63–64 行、T21、T23 和上下文压缩策略。

| 编号 | 级别 | 位置与要求 | 触发及实际影响 | 修复验收 |
|---|---|---|---|---|
| R1 | P1 | [条件记忆](../myagent/agent/runner.py)；[压缩策略](上下文压缩策略.md)要求保留有效对象与条件 | 数据集与指标共用 current_user_condition，改指标使数据集条件失效，离开最近窗口后消失 | 独立条件能共同保留，同维更正、撤销、对象切换和歧义有明确规则及来源 |
| R2 | P1 | [评测校验](../myagent/evaluation/agent_eval.py)；[T23](../.scratch/paper-agent-harness/issues/05-evaluation-contract.md)要求来源划分继承及冻结检测 | freeze 只走 validate_records，未调用已有来源／论文划分检查，验证记录派生自开发记录仍获 frozen=true | validate、freeze、冻结重载共用完整检查，来源及论文划分元数据保留并绑定清单 |
| R3 | P2 | [上下文渲染](../myagent/agent/context.py)；[T21](../.scratch/paper-agent-harness/issues/03-context-strategies.md)要求每轮证据去重 | 两次查询返回相同块，eligible 去重，实际工具消息仍附两份全文 | 去重作用于最终可见请求，保留原始返回和调用映射，同版本同块只注入一份正文 |
| R4 | P2 | [评测 CLI](../myagent/evaluation/agent_eval.py)；CLI --complete 声明完整校验 | 单条记录传 --complete 仍退出 0，仅摘要 complete=false，参数未传入校验 | 完整模式缺配额时非零退出，普通模式允许草稿子集，补 CLI 级反例 |

R1 的三轮历史依次为“只比较 Natural Questions 数据集。”“指标改为延迟。”“介绍 Self-RAG。”，再追问“按之前条件比较”。B、recent_turns=1、预算充足，下一模型输入中数据集条件缺失，指标条件保留。已有 [M1 方案](记忆更新实验方案.md)独立观察到了同键覆盖。修复候选可复用该方案，M1 运行范围仍待共同确认。

R2 使用合成的 260 项完整模板，将状态和评分槽位填为测试值，再让 decision-val-001 派生自 main_qa-dev-001。build_manifest 返回 frozen=true、complete=true、unit_count=260，显式 validate_source_inheritance 却报“必须位于同一划分”。本轮仅构造内存清单，项目内待审题库及正式冻结目录未写入。

R3 的固定模型先后执行两个不同搜索，再澄清。最后请求的同一块正文出现 2 次。当前轮消息属于不可裁剪内容，重叠检索会多消耗预算，影响后续 A/B 比较的解释。R4 单条草稿经 CLI 校验返回 exit=0、unit_count=1、complete=false。

程序检查引用可见性与来源，语义支持关系交评分端裁判，符合现有评测设计。

## 当前代码结构

以下为本轮核实的实际调用关系。

```mermaid
flowchart TD
    CLI[__main__ / cli.main] --> OLD[chat.run_chat_turn]
    OLD --> OLDSTORE[session / trace]
    CLI --> ENTRY[agent_cli run / chat / batch / recover]
    ENTRY --> RUN[paper_agent.run_agent_turn]
    RUN --> CONTEXT[agent_context 上下文 / 记忆 / 证据账本]
    RUN --> ADAPTER[nano_cc_adapter 消息状态与模型适配]
    ADAPTER --> CLIENT[client.OpenAICompatibleClient]
    RUN --> RET[StrategyRetriever p1-dr]
    RET --> INDEX[Dense / 重排 / 原文回查]
    RUN --> STORE[AgentSessionStore]
    STORE --> FILES[session JSON / trace JSONL]
    EVAL[agent_eval 模板 / 校验 / 冻结 / 选分 / 配对汇总]
    EVAL -.待完成计划驱动接线.-> ENTRY
    STORE -.尝试数据.-> EVAL
```

| 模块 | 实际职责 | 结构观察 |
|---|---|---|
| cli.py，4,964 行 | 全项目参数与命令分派 | build_parser 占 2,503 行，新 Agent 已委托 agent_cli |
| agent_cli.py，150 行 | 新 Agent 四类入口 | 适合承担输入、错误与退出码转换，batch 尚缺实验单位映射 |
| paper_agent.py，1,789 行 | 动作解析、单轮循环、持久化闭包、历史、记忆、预算、工具、引用终止 | run_agent_turn 从第 762 行起共 971 行，多项一致性规则集中于大函数 |
| agent_context.py，1,154 行 | 记忆、目录、证据账本和请求预算 | 已有去重等函数，仍需核查它们是否作用于实际请求 |
| nano_cc_adapter.py，113 行 | 内部消息、工具定义及 complete_json 适配 | 模型协议转换是当前直接缺口 |
| agent_store.py，1,055 行 | 会话／尝试校验、写入、计分选择和恢复 | 单文件原子写已实现，会话事务及终态封存还需补齐 |
| agent_eval.py，1,097 行 | 模板、记录校验、来源划分、冻结、选分及配对 | 校验函数已有，默认冻结路径尚未完整接入 |
| retrieval_strategy.py，740 行 | 统一检索与块回查 | 新 Agent 复用 P1-DR，检索实验模块仍有独立调用者 |
| chat.py / session.py / trace.py | 原问答入口及其存储 | 与新入口并存，兼容测试需持续覆盖 |

行数来自当前工作区 AST 与文件统计，myagent 顶层共有 58 个 Python 模块。拆分依据应当是规则归属及调用边界，行数只帮助定位阅读成本。

## 架构整理的必要性与取舍

**建议进行局部职责整理。** 已复现的身份错配和终态丢失横跨运行器与存储层，消息格式横跨状态对象与客户端，条件保留横跨历史提取与上下文渲染。这些耦合使一项规则容易只在局部成立。

nano-cc 风格循环已经带来统一工具回填入口，项目还增加了证据可见性、不可变实验记录和双端隔离。这些新增规则应在项目自己的边界内集中约束。对参考项目作者动机，本轮没有新增推断。

| 边界 | 建议归属与输入输出 | 本阶段应保持的可验证条件 |
|---|---|---|
| 模型协议 | 现有适配层把内部动作和工具结果渲染为服务消息，返回 ModelResult | 服务可接受的字段、调用 ID 对应、剩余超时、输出限额与实际 usage |
| 单轮执行 | paper_agent 保留公开 run_agent_turn，内部按准备、循环、封存组织 | 工具和模型返回后查预算，引用只来自实际可见证据 |
| 尝试事务 | agent_store 返回经核实的会话、轮次、尝试及原问 | 身份一致、并发冲突可见、每次尝试封存、计分选择唯一 |
| 条件与证据 | agent_context 负责有效条件和最终请求渲染 | 独立条件保留，同维更新，正文去重，来源映射与真实预算一致 |
| 实验驱动 | 在现有 batch 与 agent_eval 之间补计划单位适配 | 只读取 driver，计划 ID 映射稳定，恢复后核对已完成数，评分单独读取 scoring |
| 评测校验 | agent_eval 统一完整校验入口 | validate、freeze、load 的来源及划分约束一致，CLI 参数生效 |

可能的 Divergent Change 体现在 run_agent_turn 同时因存储、协议、记忆及评分规则变化而修改。可能的 Data Clumps 体现在 session_id、turn_id、attempt_id 和原问分散传递。二者为设计判断，相关风险已由 S2、S3 的实际故障支撑。可先用一个经存储核实的尝试上下文承载这些字段，避免每个调用点重组身份。

可行替代是先保持文件布局，只修复边界和新增针对性测试。这样改动较小，适合立即建立可靠基线；代价是大函数内仍承载多项规则，后续修改要反复核对这些边界。建议将必要拆分与具体修复绑定，每次只抽取一个已经明确的职责，保留当前命令和公共函数作为兼容入口。

是否继续拆包，可在第一轮修复后检查三个现象。修改条件规则是否仍须触及持久化闭包，服务消息是否仍由多个模块拼装，记录终态是否仍依赖评分选择成功。若这些耦合已解除，继续增加目录层级的收益有限。

## 下一阶段计划

以下为建议执行顺序，状态均为待实施。当前已有工单的 completed 表示原验收范围，后续反例以本文编号追踪，实施时再建立关联修复工单。

| 阶段 | 具体产物与入口 | 验收条件 | 依赖及共同决策 |
|---|---|---|---|
| 1．修复执行和归档边界 | S1–S3、S5–S8 的修复及针对性回归 | 题目与请求一致，已完成尝试不丢失，严格 HTTP 桩跑通，超时不计成功，未知用量保留 | 工程修复可独立进行，协议选择记录到现有 ADR，保留调用兼容 |
| 2．整理上下文与校验职责 | R1–R4，局部整理适配层、条件写入和统一校验 | 独立条件、更正、撤销、重叠结果、跨划分来源与 CLI 完整模式均有反例回归 | 与 M1 方案对齐，先解释候选规则和边界，再共同裁决含糊条件 |
| 3．打通可续跑实验驱动 | S4，计划单位到 turn/attempt 映射，决策快照与故障分支执行，配置及报告关联 | 极小合成计划可中断续跑，执行数与计划一致，原始记录可回查，评分字段未进模型请求 | 用离线固定响应验收，新的入口和输出目录实施后回填 README 与实验卡 |
| 4．共同裁决并冻结题库 | 原题、原文位置、现有评分、建议改动、试算影响、逐项用户裁决记录 | 开发题来源及新块映射核实，故障真实可触发，验证侧保持来源隔离，完整冻结校验通过 | 先共同裁决题面与评分要点，再发布批准版本，130 开发草稿及 130 验证模板仍待审 |
| 5．确认卡后按范围运行 | 固定版本与实际命令的实验卡、批准记录、原始结果和结果文档 | 主辅指标、共同有效规则、失败分母、模型计数器、成本及原始／汇总路径齐全，结果回到原卡 | 用户确认范围后执行，M1、C 与质量／恢复实验各自保留问题与归因范围 |

阶段 3 应核实 driver.question 到 CLI message 的映射、同一决策前快照分支、故障注入时点及逐配置配对关联。当前已有模板、冻结与统计函数，仍需用驱动入口证明整条链路可运行。候选输出目录为实验卡中拟定的 runs 路径，实施前仅属计划。

建议共同审题时先取一题主问答、一题澄清、一题故障和一对记忆更正，逐项核实原文与预期动作，再扩展全量。M1 已有 6 对历史和 4 道控制题草案，可用来讨论“只改指标时保留哪些条件”。这一小批校准及题量为建议，尚未形成新的批准范围。

## 怎样复现

在 E:\Myagent 根目录使用现有 .venv。没有新增依赖。先运行已有回归，再执行附录中的三个独立 Python 片段。附录复用 tests 中的假实现，读取运行代码，临时写入会话和输入样例，本地 HTTP 桩只监听 127.0.0.1。片段中的 approved 和评分内容仅为合成反例。

```powershell
& './.venv/Scripts/python.exe' -X utf8 -m pytest tests/test_paper_agent.py tests/test_agent_context.py tests/test_agent_store.py tests/test_agent_eval.py tests/test_nano_cc_adapter.py tests/test_t14_agent_integration.py -q
& './.venv/Scripts/python.exe' -X utf8 -m pytest -q
```

附录 A、B、C 的三个 PowerShell 块已分别实跑，退出码均为 0，输出与下表一致。它们可独立复制执行。预期为本版代码复现下表，修复后应按修复验收更新预期和记录版本。

## 结果放在哪里

- 当前审查、检测记录与后续验收在本文，按 S1–S8、R1–R4 搜索。每项位置链接指向当前工作区源码，未来修复会改变行号。
- 已有测试文件位于 tests/test_paper_agent.py、test_agent_context.py、test_agent_store.py、test_agent_eval.py、test_nano_cc_adapter.py 和 test_t14_agent_integration.py。附录直接复用其中固定模型与检索器。
- 待审题库在 [260 单元模板](../data/agent_eval/evaluation-template-v1.json)和 [130 单元开发草稿](../data/agent_eval/development-draft-v1.json)。本轮未修改题面、评分或状态。
- 会话运行后从命令返回的 run-dir 定位 sessions/SESSION_ID.json，按 turn_id 查 attempts、model_requests、usage 和 scoring_attempt_id。附录临时目录在脚本结束时自动清理，关键输出记录在下表。
- 下一轮方案在 [Agent 实验卡草案](Agent实验方案.md)与 [记忆 M1 草案](记忆更新实验方案.md)。对应模型、预算、实际命令及确认记录仍须补齐。

## 怎样检测

| 编号 | 当前实测关键输出 | 修复后通过标准 |
|---|---|---|
| S1 | 最终仅 A/running，B 消失，errors=[] | 两轮保留或显式冲突，已完成 B 不丢失 |
| S2 | archive=original question，request=different question，selected=True | 模型请求与原问一致或执行前拒绝 |
| S3 | scoring_attempt_already_selected，附录状态 error/ok/running | 所有已执行尝试有正确终态 |
| S4 | 新显式 ID 报 turn_not_found；无 ID 重跑共两轮 | 首次创建及同计划续跑有稳定身份，计分分母一致 |
| S5 | AgentStoreError corrupt_archive 穿透 | 非零退出码及结构化诊断 |
| S6 | error/model_error，3 次请求，第二次含扁平调用 | 严格 HTTP 桩完成工具后正常终止 |
| S7 | status=ok，reason=clarify，elapsed_ms 大于 10 | 超时失败并保留最终响应与成本 |
| S8 | input=7，output=0，total=0 | 未知累计维持 null，已知小计单列 |
| R1 | dataset_visible=False，metric_visible=True | 两个仍有效条件共同可见 |
| R2 | manifest frozen=True complete=True；显式来源校验报错 | 默认冻结路径拒绝跨划分派生 |
| R3 | 同块正文出现 2 次 | 最终请求仅一份正文，调用映射保留 |
| R4 | exit=0 unit_count=1 complete=False | --complete 缺配额退出非零 |

文档检测已执行 `git diff --check`，退出码为 0。README、进度、开发验收与本文共 209 个本地链接目标路径均存在，本文及开发验收未发现行尾空白。链接检查去除代码块后核实文件路径，未核验渲染器中的标题锚点跳转。

前三类复现使用确定性输入或交错，S7 的具体毫秒值受机器负载影响，通过判断使用是否超过配置时限。失败重试先检查当前代码版本、工作区变更和本机 .venv，重新执行对应片段。S1 的等待超时若触发，应检查测试线程异常，保持原始输出后重试。现有两个跳过用例需准备其指定权重后再验收。

## 怎样共同修正

代码修复按本文编号记录输入、修复前输出、修改位置与修复后结果。每批先跑针对性反例，再跑六文件聚焦及全套回归。涉及存档 schema 时需同时验证旧文件读取和升级失败后的原始记录保留。涉及上下文时需比较实际发送消息、条件状态、证据资格及预算，固定响应只证明执行与数据流。

题目校准按原题、原文位置、现有标注、建议和试算影响展示，记录用户逐项裁决后发布新版本。正式模型实验、独立盲审和人工复核尚未启动，当前没有生成质量、故障恢复率或压缩收益成绩。

两轴分别汇总，Standards 8 项，其最高影响为并发写入导致已完成计分记录丢失；Spec 4 项，其 P1 包含独立有效条件覆盖和冻结入口漏掉来源隔离。

## 附录 A．存档与入口反例

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import io
import json
import tempfile
import threading
from pathlib import Path
from myagent.agent_store import AgentSessionStore
from myagent.cli import main
from myagent.paper_agent import run_agent_turn

class Model:
    def complete_json(self, messages, *, stage):
        return dict(action='clarify', answer='固定响应', claims=[], gaps=[])

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    waiting = threading.Event()
    release = threading.Event()
    errors = []

    class PausedStore(AgentSessionStore):
        def _save(self, session, **kwargs):
            waiting.set()
            if not release.wait(5):
                raise TimeoutError('等待释放保存超时')
            return super()._save(session, **kwargs)

    store_a = PausedStore(root / 'race')
    store_b = AgentSessionStore(root / 'race')

    def write_a():
        try:
            store_a.begin_attempt('s', 'A')
        except Exception as error:
            errors.append(str(error))

    worker = threading.Thread(target=write_a)
    worker.start()
    try:
        assert waiting.wait(5)
        started = store_b.begin_attempt('s', 'B')
        store_b.complete_attempt(
            's', started['turn_id'], started['attempt_id'],
            dict(status='ok', action='clarify', answer='B 已完成'),
            select_scoring=True,
        )
    finally:
        release.set()
        worker.join(5)
    print('S1', [(turn['message'], turn['attempts'][0]['status'])
                 for turn in store_b.load('s')['turns']], 'errors', errors)

    store = AgentSessionStore(root / 'retry')
    first = store.begin_attempt('s', 'original question')
    store.complete_attempt('s', first['turn_id'], first['attempt_id'],
                           dict(status='error', action='error'))
    run_agent_turn('different question', session_id='s', turn_id=first['turn_id'],
                   model=Model(), retriever=object(), store=store)
    turn = store.load('s')['turns'][0]
    request = turn['attempts'][1]['model_requests'][0]
    question = json.loads(request['messages'][-1]['content'])['question']
    print('S2 archive', turn['message'], 'request', question,
          'selected', turn['scoring_attempt_id'] == turn['attempts'][1]['attempt_id'])
    try:
        run_agent_turn('original question', session_id='s', turn_id=first['turn_id'],
                       model=Model(), retriever=object(), store=store)
    except Exception as error:
        print('S3', type(error).__name__, getattr(error, 'kind', str(error)))
    print('S3 states', [a['status'] for a in store.load('s')['turns'][0]['attempts']])

    input_path = root / 'batch.jsonl'
    input_path.write_text(json.dumps(dict(session_id='s', message='same question'))
                          + chr(10), encoding='utf-8')
    arguments = ['paper-agent', 'batch', '--input', str(input_path),
                 '--run-dir', str(root / 'batch')]
    for _ in range(2):
        print('S4 exit', main(arguments, model=Model(), retriever=object(),
                              output_stream=io.StringIO()))
    print('S4 turns', len(AgentSessionStore(root / 'batch').load('s')['turns']))
    input_path.write_text(json.dumps(dict(session_id='s', message='same question',
                                          turn_id='question-001')) + chr(10),
                          encoding='utf-8')
    try:
        main(arguments, model=Model(), retriever=object(), output_stream=io.StringIO())
    except Exception as error:
        print('S4 explicit', type(error).__name__, getattr(error, 'kind', str(error)))

    broken = AgentSessionStore(root / 'broken')
    path = broken.path_for('s')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{bad', encoding='utf-8')
    try:
        main(['paper-agent', 'recover', '--session-id', 's',
              '--run-dir', str(root / 'broken')], output_stream=io.StringIO())
    except Exception as error:
        print('S5', type(error).__name__, getattr(error, 'kind', str(error)))
'@ | & './.venv/Scripts/python.exe' -B -X utf8 -
```

## 附录 B．模型协议、时限和用量反例

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import json
import runpy
import time
from myagent.client import ModelConfig, OpenAICompatibleClient
from myagent.paper_agent import AgentConfig, _sum_usage, run_agent_turn

fixtures = runpy.run_path('tests/test_paper_agent.py')
http = runpy.run_path('tests/test_model_client.py')
search = dict(action='tool', tool_calls=[dict(
    id='s1', name='search_papers', arguments=dict(query='Self-RAG'))])

def responder(payload, headers, path):
    for message in payload['messages']:
        for call in message.get('tool_calls', []):
            if call.get('type') != 'function' or not isinstance(call.get('function'), dict):
                return 400, json.dumps(dict(error='invalid tool_calls')).encode(), 0
    return 200, http['openai_response'](json.dumps(search)), 0

with http['stub_openai_server'](responder) as (base_url, captured):
    model = OpenAICompatibleClient(ModelConfig(
        base_url=base_url, api_key='local-stub-key', model='local-stub', timeout_seconds=2))
    result = run_agent_turn('Self-RAG?', model=model, retriever=fixtures['FakeRetriever']())
    print('S6', result['status'], result['termination_reason'], 'requests', len(captured))
    print('S6 second_tool_calls', [message['tool_calls']
          for message in captured[1]['body']['messages'] if 'tool_calls' in message])

class SlowModel(fixtures['ScriptedModel']):
    def complete_json(self, messages, *, stage):
        time.sleep(0.03)
        return super().complete_json(messages, stage=stage)

result = run_agent_turn('测试超时', model=SlowModel([
    dict(action='clarify', answer='需要补充哪个条件？', claims=[], gaps=[])]),
    retriever=fixtures['FakeRetriever'](), config=AgentConfig(max_turn_seconds=0.01))
print('S7', result['status'], result['termination_reason'], 'elapsed_ms', result['elapsed_ms'])
print('S8', _sum_usage([
    dict(usage=dict(available=True, input_tokens=7, output_tokens=None, total_tokens=None)),
    dict(usage=dict(available=False, input_tokens=None, output_tokens=None, total_tokens=None)),
]))
'@ | & './.venv/Scripts/python.exe' -B -X utf8 -
```

## 附录 C．条件、去重与评测反例

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import contextlib
import io
import json
import runpy
import tempfile
from pathlib import Path
from myagent.agent_eval import build_manifest, build_template, main, validate_source_inheritance
from myagent.paper_agent import AgentConfig, run_agent_turn

fixtures = runpy.run_path('tests/test_paper_agent.py')
Model = fixtures['ScriptedModel']
Retriever = fixtures['FakeRetriever']
terminal = dict(action='clarify', answer='需要补充什么？', claims=[], gaps=[])
history = [dict(turn_id=str(i), session_id='mem', message=message, answer='好的', evidence=[])
           for i, message in enumerate([
               '只比较 Natural Questions 数据集。', '指标改为延迟。', '介绍 Self-RAG。'], 1)]
model = Model([terminal])
run_agent_turn('按之前条件比较', model=model, retriever=Retriever(), session_id='mem',
               history=history, config=AgentConfig(recent_turns=1, max_input_tokens=16000))
text = '\n'.join(message['content'] for message in model.calls[0])
print('R1 dataset_visible', 'Natural Questions' in text,
      'metric_visible', '指标改为延迟' in text)

records = build_template()['records']
for record in records:
    record['status'] = 'approved'
    record['provenance']['review_status'] = 'approved'
    record['scoring']['expected_actions'] = ['answer']
    record['scoring']['required_points'] = ['事实']
source = next(record for record in records if record['split'] == 'dev')
child = next(record for record in records
             if record['collection'] == 'decision' and record['split'] == 'val')
child['provenance']['derived_from'] = dict(collection=source['collection'],
                                          split=source['split'], source_id=source['id'])
manifest = build_manifest(records, version='review-only')
print('R2 manifest', manifest['frozen'], manifest['complete'], manifest['unit_count'])
try:
    validate_source_inheritance(records)
except Exception as error:
    print('R2 explicit', type(error).__name__, str(error))

def search(query):
    return dict(action='tool', tool_calls=[dict(name='search_papers', arguments=dict(query=query))])

model = Model([search('Self-RAG one'), search('Self-RAG two'), terminal])
run_agent_turn('测试重复正文', model=model, retriever=Retriever(),
               config=AgentConfig(max_input_tokens=16000))
print('R3 body_count', sum(message['content'].count('selfrag evidence text for selfrag:good')
                            for message in model.calls[-1]))
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'one.json'
    path.write_text(json.dumps([build_template()['records'][0]]), encoding='utf-8')
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exit_code = main(['validate', str(path), '--complete'])
    summary = json.loads(output.getvalue())
    print('R4 exit', exit_code, 'units', summary['unit_count'], 'complete', summary['complete'])
'@ | & './.venv/Scripts/python.exe' -B -X utf8 -
```
