# 03: BGE-M3 模型接入与跨语言验证

**What to build:** 在本机用一条中文问题检索小组英文证据，通过 CLI 看到真实模型的相似度、排序和出处。

**Blocked by:** None (can start immediately)

**Status:** ready-for-human

- [x] 以 DEV-001、英文支持段落及干扰段落演示一次查询。核对 BGE-M3 的 CPU INT8 ONNX 权重、分词器、实际输出和池化方式，记录版本与截断情况。
- [x] 查询与文档均得到有限、非零的 1,024 维稠密向量，L2 归一化后用 FAISS IndexFlatIP 检索。对照直接余弦计算核实分数、名次及块 ID。
- [x] 记录实际输入长度、模型加载、编码和查询耗时、峰值内存。模拟成绩与真实模型结果分列。缺少权重、损坏或输出异常时能看到原因及重试方式。

## Comments

- 2026-12-21：新增 `bge-smoke` CLI、模型文件/分片摘要校验、缺失与损坏诊断、FAISS 与直接余弦复核及真机成本记录。真实权重由 136 个分片重组，摘要符合固定 revision；DEV-001 两个支持块在本机 5 块冒烟集合中排前二，FAISS 与直接余弦排名一致，最大分数差 `5.960e-08`。完整记录见 [BGE-M3 CPU INT8 跨语言冒烟验证](../../../docs/bge-m3-smoke.md)。
- 在项目根目录的 cmd.exe 中验证：`.\.venv\Scripts\python.exe -X utf8 -m myagent bge-smoke --assemble-parts --output runs/ticket-03-bge-m3-smoke.json`、`.\.venv\Scripts\python.exe -X utf8 -m myagent bge-smoke --output runs/ticket-03-bge-m3-smoke.json`、`.\.venv\Scripts\python.exe -X utf8 -m pytest -q tests/test_bge_m3.py`。真实模型 5 项测试通过。
- 2026-12-21：已合入集成分支 `codex/paper-retrieval-evaluation`；合并时保留 Ticket 02 的 `retrieve-batch` 与本工单的 `bge-smoke` 两个 CLI 入口。真实权重重组与冒烟复跑通过，真实模型测试 `5 passed`，集成后全套测试 `65 passed`。
