# PaperHelper 代码目录整理提案

2026-12-19 · 已实施 · 依据本地 `main` 的 `b3bfaa6`。本次完成了目录迁移、公共路径、问答职责拆分、测试分组和文档归档，完整回归保持 `211 passed`。

保留一个可直接用 `python -m myagent` 运行的 Python 包，按语料、检索、问答、评测和命令行组织代码。沿用[三段式问答决策](../adr/0001-nlu-retrieve-generate.md)和[领域术语](../../GLOSSARY.md)。

## 一次追问会经过哪些文件

用户接着问“它怎样判断自己生成得好不好？”时，按下列顺序读代码。

1. `cli/main.py` 的 `_run_chat` 接收消息和会话 ID，调用 `chat.chat()`。交互命令由 `cli/interactive.py` 处理。
2. `chat/conversation.py` 读取会话，把历史和问题交给 `run_chat_turn()`。
3. `chat/pipeline.py` 按 NLU → Retrieve → Generate 执行。NLU 补全指代，检索工具返回至多五个证据块，引用校验先检查本轮候选归属，再按证据块 ID 回查来源。
4. `chat/conversation.py` 统一协调会话与轮次追踪的写入，以及写入失败时的回滚。CLI 负责显示结果。离线回放也调用同一个 `chat()`，注入固定模型和检索器。

## 当前目录与文件职责

以下省略常规的 `__init__.py`。原来位于包根的模块已迁入对应业务包。

```text
myagent/
├── __main__.py                   # 继续调用 myagent.cli.main
├── replay.py                     # 保留 python -m myagent.replay 入口
├── paths.py                      # 项目根目录和跨模块共用的路径
├── safety.py                     # 模型、会话和追踪共用的脱敏逻辑
├── cli/
│   ├── main.py                   # 参数解析、命令分发和依赖注入
│   └── interactive.py            # /new、/trace、/corpus、/exit
├── corpus/
│   ├── catalog.py                # 元数据校验与语料划分
│   ├── chunking.py
│   ├── chunk_store.py            # 证据块构建、校验、按 ID 回查
│   └── chunk_compare.py
├── retrieval/
│   ├── phrase.py                 # 原文短语匹配
│   ├── bm25.py                   # SQLite FTS5 索引和检索
│   ├── tools.py                  # PaperRetriever 和只读工具
│   └── diagnostics.py            # 语料与检索索引的只读诊断
├── chat/
│   ├── conversation.py           # 问答入口、会话与追踪写入协调
│   ├── pipeline.py               # 三段流程、模型调用、结构校验与引用校验
│   ├── presentation.py           # 终端结果和错误文本
│   ├── client.py                 # NLU 和 Generate 共用的模型客户端
│   ├── session.py
│   └── trace.py
└── evaluation/
    ├── metrics.py                # 排名指标
    ├── retrieval.py              # 检索评测、预测保存与续跑
    ├── replay.py                 # 离线样例、故障注入和回放实现
    ├── toy_bm25.py               # 手算示例
    ├── toy_metrics.py
    └── datasets/
        └── r/                    # R 题库
            ├── core.py           # 映射、校验和共同规则
            └── freeze.py         # 复核修订与 R100 冻结
```

## 怎样控制依赖

- **命令行**由 `cli/__init__.py` 暴露原有 `main` 和 `build_parser`。保留 `main()` 已有的模型、检索器、存储和输入输出流注入参数。业务模块返回结果，由 CLI 处理显示和退出码。
- **语料与检索**按 `chat → retrieval → corpus` 依赖。短语匹配在内部命名为 `search_phrase`，问答工具沿用 `search_papers` 和 `retrieve_chunk`。`search --mode bm25`、问答和评测共用 `search_bm25`。在线工具的 Top-5 限制留在 `tools.py`，评测可指定更大的候选池。
- **评测**可以调用问答和检索。生产路径只接收问题、历史和检索结果。评测运行器先保存预测，之后才读取标准答案评分。保留检索评测现有的 `Retriever` 接口和方法指纹，保证历史实验可续跑。
- **题库**对命令行提供映射、冻结、校验三个操作。`freeze.py` 只依赖 `r` 包内的规则和常量，根目录不再暴露题库实现文件。

例如后续验证 Dense 时，先在 `retrieval/dense.py` 实现检索，在评测中接入 `retrieve(query, limit)` 和 `fingerprint()`，复用同一批开发题对比 BM25。选定方案后再让 `PaperRetriever` 使用它。生成和引用校验仍只接收带稳定 ID 的证据块。

## 仓库根目录

| 位置 | 内容与处理方式 |
| --- | --- |
| 根目录 | 保留项目约定、术语表、进度、复现计划、实验手册、依赖和环境配置，方便跨窗口接手。 |
| `configs/`、`reference/`、`corpus/`、`data/`、`runs/` | 分别存放配置、参考资料、块库与索引、题库与划分、运行产物。根目录的 `corpus/` 放数据，`myagent/corpus/` 放代码。会话与追踪使用当前的 `runs/sessions/` 和 `runs/traces/`。 |
| `tests/` | 随模块迁移到 `cli/`、`corpus/`、`retrieval/`、`chat/`、`evaluation/`。按验证的行为归类，如 `test_chat_cli.py` 放在 `tests/cli/`。 |
| `docs/` | 保留 `adr/`、`specs/`、`agents/` 和每日记录。阶段计划已按主题存入 `docs/plans/`，导读和论文阅读规则已存入 `docs/guides/`，相对链接已同步。 |

## 后续可继续提取的职责

本次保留了几个行为紧密耦合的完整模块。以后需要单独修改时，再在现有测试保护下拆分：

- `cli/main.py` 可按命令组拆出执行函数；当前参数注册和处理集中在一处，命令行为已验证。
- `chat/pipeline.py` 可在需要单独实验 NLU、生成或引用策略时继续提取，保持 `run_chat_turn()` 为主要接口。
- `evaluation/datasets/r/core.py` 可在映射和校验出现独立修改需求时拆出证据规则，避免仅为目录整齐制造转发模块。
- `evaluation/retrieval.py` 可继续分离评分汇总和运行续跑，保持 `Retriever` 接口与方法指纹不变。

在项目根目录使用已有 `.venv`。每次继续拆分后执行：

```powershell
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe -m myagent --help
./.venv/Scripts/python.exe -m myagent search "Self-RAG" --mode phrase
./.venv/Scripts/python.exe -m myagent search "Self-RAG" --mode bm25
./.venv/Scripts/python.exe -m myagent.replay --output runs/replays/layout-after
```
