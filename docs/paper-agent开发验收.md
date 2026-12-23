# 论文 Agent Harness 开发验收

后续边界反例的修复与回归见 [Agent 代码审查与下一阶段规划](Agent代码审查与下一阶段规划.md)。本文保留原开发验收记录，后续 12 项并发、重试、协议、返回后时限、条件保留、正文去重及冻结入口问题均已修复。

2026-12-23 · 功能开发验收，不是正式模型实验报告。对应 [正式 Spec](../.scratch/paper-agent-harness/spec.md)、[架构设计](ClaudeCode论文问答设计.md)、[实验方案](Agent实验方案.md)和 [nano-cc 适配记录](nano-cc适配记录.md)。

## 做出了什么

已完成统一论文工具循环、受限论文工具、预算与引用校验、上下文 A/B、按需回查、会话与尝试存档、批量驱动，以及评测集配额契约。固定模型响应和真实 `StrategyRetriever('p1-dr')` 适配分别通过离线回归；真实模型生成质量尚未运行。

评测计划模板已经生成并通过结构校验：计划 260 个计分单元，其中主问答 120、决策 40、故障 36、长对话 64；开发与封存验证各 130。另已基于现有开发题和项目内原文写出 130 个开发草稿单元：主问答 60、决策 20、故障 18、长对话 32，其中 104 个来自既有 `data/retrieval/dev` 题并保留原文行号、块 ID 与要点，其余 26 个新增槽位仍是明确草稿。所有 260 个模板项和 130 个开发草稿均为 `pending_review`，不是已经完成人工裁决或冻结的正式题库。

当前功能验收结果：

| 检查 | 实测结果 | 说明 |
|---|---|---|
| 新 Agent 聚焦测试 | 73 passed | 统一循环、上下文、存档、评测契约、适配层及真实策略适配 |
| 项目全套回归 | 426 passed，2 skipped | 2 项为既有“缺本地模型权重”跳过 |
| 评测模板 | 260 个单元，结构完整 | 状态全部为 `pending_review` |
| 开发题草稿 | 130 个单元 | 配额、论文划分和两端隔离通过校验；全部待复核 |
| 真实模型正式实验 | 0 | 未取得对应实验卡确认，不启动 |

一个实际回归样例使用玩具稠密候选和重排器驱动真实 P1-DR 适配器：固定模型先调用 `search_papers`，结果限定为五块并带语料、分块版本；第二次请求收到按 `tool_call_id` 回填的结果，模型引用实际返回块，Harness 回查原文、行号、归属与版本后接受引用。该样例验证工具和引用链路，不评价固定模型措辞。

## 怎样复现

以下命令均从项目根目录运行，使用现有 `.venv`，本轮没有新增 Python 依赖。

只重算新模块和真实策略适配的聚焦回归：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest tests\test_paper_agent.py tests\test_agent_context.py tests\test_agent_store.py tests\test_agent_eval.py tests\test_nano_cc_adapter.py tests\test_t14_agent_integration.py -q
```

运行全套测试：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
```

重新生成并校验 260 单元草稿模板：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m myagent.agent_eval template --version draft-v1 --output data\agent_eval\evaluation-template-v1.json
.\.venv\Scripts\python.exe -X utf8 -m myagent.agent_eval validate data\agent_eval\evaluation-template-v1.json --complete
.\.venv\Scripts\python.exe -X utf8 -m myagent.agent_eval validate data\agent_eval\development-draft-v1.json
```

本地开发会话入口如下。模型配置沿用 `PAPERHELPER_BASE_URL`、`PAPERHELPER_API_KEY` 和可选 `PAPERHELPER_MODEL`。该命令写本地开发存档，不是已批准实验卡的正式运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m myagent paper-agent run --message "Self-RAG 每一步都会检索吗？" --session-id dev-smoke-001 --run-dir runs\paper-agent\dev-smoke --json
```

连续对话、逐行批量与中断恢复分别使用 `paper-agent chat`、`paper-agent batch --input questions.jsonl`、`paper-agent recover --session-id SESSION_ID`。批量输入每行至少含 `message`，可显式给出 `session_id`、`turn_id` 和 `attempt_id`；同一会话按文件顺序续接。

## 结果放在哪里

- 统一入口和结果字段：`myagent/paper_agent.py`。`model_requests` 保存每次真实可见消息、工具清单、预算、上下文裁剪和用量；`tool_calls` 保存调用 ID、原始返回、实际回填与异常；`citations` 保存回查通过的论文、章节、行号和原文。
- 上下文账本：`myagent/agent_context.py`。目录不含正文；只有最终请求实际注入且来源一致的块进入 `visible_evidence_ids`，才具有引用资格。
- 会话与追踪：`AgentSessionStore` 写 `--run-dir/sessions/SESSION_ID.json` 和 `--run-dir/traces/SESSION_ID.jsonl`。搜索会话中的 `turn_id`，再查 `attempts`、`model_requests`、`tool_calls`、`citations` 和 `termination_events`。
- 评测契约与草稿：`myagent/agent_eval.py`、`data/agent_eval/evaluation-template-v1.json`、`data/agent_eval/development-draft-v1.json`。开发草稿 SHA-256 为 `41fd44e99da3e15cbc19e0b98c97f47a67e600c2c88a74ceec5320d021f52441`。记录可按 `collection`、`split`、`category` 和 `id` 搜索；`driver` 是驱动端可见信息，`scoring` 是隐藏评分端。
- 实现拆分：`.scratch/paper-agent-harness/issues/01-session-runtime.md` 至 `06-cli-and-acceptance.md`。

## 怎样检测

- 会话存档符合严格 JSON、原子写、跨会话证据阻断和唯一计分选择规则。
- 预算测试确认第三次主动检索不会执行；模型调用上限到达后以 `budget_exhausted` 终止且不选计分尝试。
- 引用测试确认未提供的块、虚构 ID、跨会话块和正文或位置变化的块不能进入最终引用。
- 历史恢复测试确认当前检索资源版本整体变化时不会回查或复用旧块。上一轮列出的超时计分、A/B 窗口、跨会话来源和重复调用 ID 反例在当时用例范围内已关闭。后续测试发现模型返回跨过时限仍可计分、并发读改写丢轮、重试问题错配等边界，逐项状态见[审查记录](Agent代码审查与下一阶段规划.md)。
- 上下文测试覆盖旧工具正文裁剪、A/B 目录差异、B 回查后恢复引用资格、条件更正与旧正文不泄漏。
- 已有显式来源校验可拒绝跨划分派生，但原 validate 与 freeze 主路径未调用完整来源校验，且 `--complete` 未实际执行配额门。冻结及 CLI 入口仍须通过[审查反例](Agent代码审查与下一阶段规划.md)中的 R2、R4 验收。
- 全套测试与 `git diff --check` 作为合并门槛；失败时先保留原存档和失败尝试，再按用例命令重跑。

## 怎样共同修正

开发稿已经填入真实原问或明确草稿，但仍须由用户逐项裁决：尤其是 3 个“语料未检出”负例是否经过穷尽检索、18 个故障能否实际触发、澄清与越界措辞、条件纠正后的预期动作及全部可接受路径。封存验证 130 项仍只有占位模板。正式模型实验还必须先补全对应实验卡中的模型、分词器计数、预算、成本上限与原始及汇总路径，取得运行范围确认后再执行。

当前已知限制：

- 未执行真实模型、盲化裁判或人工复核；不能据此报告严格任务成功率、恢复率或压缩收益。
- 默认 Token 数是保守估算。正式运行应通过 `run_agent_turn(token_counter=...)` 注入冻结模型的分词计数器；调用记录会写明计数器名称。
- 草稿中的纠错记忆只识别明确更正语句并保留原句，不做语义归纳；出现歧义时仍要求模型澄清。
- 原生摘要参考尚未实现；本轮主实现明确关闭生成式自动摘要。
