# nano-cc 上游适配记录

2026-12-23 · [ADR-0005](adr/0005-nano-cc-paper-agent.md)要求的版本与改动记录。

## 固定来源

- 仓库：`tyronnescott/nano-cc`
- 提交：`567e557286b760ce74cf61bd97787fed9e637b66`
- 许可：Apache License 2.0
- 核看文件：上游 `agent.py`、`tool_registry.py`、`tools.py` 与 `compaction.py` 的设计说明；实际读取固定提交的 `agent.py`、`tool_registry.py`、`tools.py` 和 `LICENSE`。许可证副本保存在 `THIRD_PARTY_LICENSES/nano-cc-LICENSE.txt`。

本轮没有复制完整上游仓库，也没有启用其通用文件、Shell、联网、多 Agent 或 MCP 工具。`myagent/nano_cc_adapter.py` 从固定提交的 `ToolDef`、注册表、`AgentState` 和模型请求边界改写为实例化的论文白名单适配层；统一入口使用该注册表生成工具模式并检查名称，使用消息状态按调用 ID 追加工具结果。`myagent/paper_agent.py` 在此基础上保留预算、证据和引用状态机。

## 本项目改动

- 模型动作改为一个 JSON 协议，`CompleteJsonModelAdapter` 把项目已有 `OpenAICompatibleClient.complete_json` 接到 nano-cc 风格的单次请求边界；每个请求仍列出两个论文工具的名称、说明和参数模式。
- 工具注册面固定为 `search_papers` 与 `retrieve_chunk`，声明检查和执行检查使用同一白名单。
- 增加 `turn_id`、`attempt_id`、模型请求序号和工具调用 ID 的分层记录；尝试与追踪由 `myagent/agent_store.py` 单独保存。
- 增加搜索、工具总次数、模型调用、输入 Token 与单轮时限硬上限；达到上限、重复查询或越界调用都作为可见结果记录。
- 增加证据账本、语料和分块版本核验、当前请求可见性、引用回查、部分回答缺口和上下文 A/B；这些不来自上游通用工具。
- 不启用上游生成式自动摘要；本轮 A/B 只比较确定性裁剪、结构化记忆和按需回查。

实际运行测试使用固定模型响应和项目真实 `StrategyRetriever('p1-dr')` 适配链，未执行真实模型生成。验收命令与结果见 [论文 Agent 开发验收](paper-agent开发验收.md)。
