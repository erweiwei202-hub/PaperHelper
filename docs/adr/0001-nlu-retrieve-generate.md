# ADR-0001：在线论文问答采用 NLU → Retrieve → Generate

- 状态：已采纳
- 日期：2026-12-17
- 相关任务：#13、#14

## 背景

论文问答基线需要同时保证可检查、可复跑和可扩展：NLU 的改写结果要能单独查看，检索要复用已有 SQLite FTS5 BM25 索引与稳定块 ID，生成回答要能回查原文位置。若把这些步骤交给模型自由编排，或一开始就引入七阶段调度、反思补检和多工具规划，很难判断失败来自查询改写、检索还是引用生成。

项目参考了 nano-cc 的中性消息与工具结果回填思路，但不直接接入其编码 Agent 运行时。

## 决策

1. 在线流程由程序固定为 **NLU → Retrieve → Generate**，并记录按顺序排列的阶段 Trace。
2. NLU 与 Generate 共用同一个 OpenAI 兼容客户端；配置来自 `PAPERHELPER_BASE_URL`、`PAPERHELPER_API_KEY` 和 `PAPERHELPER_MODEL`，默认模型为 `deepseek-v4.1-flash-1214`。
3. NLU 输出 `standalone_query`、`retrieval_query`、`intent` 与 `entities`。`clarify` 和 `out_of_scope` 在 NLU 后提前结束，Retrieve 与 Generate 标记为 `skipped` 并写明原因；`answer` 必须提供非空查询。
4. 只读工具 `search_papers` 复用 `search_bm25`，默认且最多返回 Top-5 证据块，保留名次、分数、块 ID、论文 ID、标题、章节、行号与正文。
5. Generate 接收原问、NLU 结果与有序证据块，返回 `answer`、逐项 `claims`（含 `chunk_ids`）和 `insufficient_evidence`。
6. 程序校验每条结论的引用是否属于本轮候选集合；只对通过候选归属检查的块 ID 调用 `retrieve_chunk` 回查论文、章节与原始行号。该检查只验证候选归属与来源可回查性，不代表语义支持或引用准确率评测。
7. 无引用结论、虚构块 ID 和本轮候选之外的块 ID 会被拒绝，不进入已验证结论与引用来源。零命中或证据不足时由程序强制给出明确缺口提示。
8. 每次模型请求独立记录模型名、服务返回的用量、耗时、状态与错误；缺失用量保留为空并标为不可用。所有输出与记录在返回前脱敏，不包含密钥或认证头。

## 后果

- 单轮问答可以离线注入假模型和假检索器测试，也保留了会话持久化（#15）、JSONL Trace 与交互命令（#16）的扩展接口。
- 固定三段流程便于定位超时、HTTP 错误、格式异常、索引过期和非法块 ID 发生在哪一阶段。
- 当前不包含稠密检索、重排、独立反思阶段、自动重试、历史压缩、语义引用校验或真实服务效果评价；这些应由后续实验在固定数据上单独验证。
