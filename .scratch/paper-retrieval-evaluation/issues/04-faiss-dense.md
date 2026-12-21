# 04: FAISS 向量索引与稠密检索

**What to build:** 本地使用者可以离线分批建库、中断续建和重载完整索引，在线只编码当前查询。

**Blocked by:** 03 BGE-M3 模型接入与跨语言验证

**Status:** ready-for-human

- [x] 为当前 20 篇论文的 2,858 块构建归一化 float32 精确内积索引。用清单绑定语料、分块、模型、编码配置及有序块 ID，记录建库耗时、截断、峰值内存与索引体积。
- [x] 中断后复用同版本完整批次。连续构建和断点恢复的块覆盖、映射及重载查询结果一致。校验完整后再发布，未完成、损坏或过期版本可诊断。
- [x] 通过 CLI 在真实索引上运行 12 道 P1 Dense 查询，保存候选前 20、最终前 5、分数、出处和分段耗时。抽查首中末及随机块的原文映射。

## Comments

- 2026-12-21：完成 `index --method dense`、`retrieve-batch --method dense`、在线 `search --mode dense` 与 `PaperRetriever.search_timed`。`index.zip` 内含版本清单、FAISS 索引与成员 SHA-256；按版本指纹隔离的检查点逐批保存向量、位置和块 ID，恢复时校验形状、有限值、L2 范数和映射，损坏或缺失批次会重新编码。未完成、过期与损坏状态分别给出原因和重试命令。
- 真实 BGE-M3 全库构建为 2,858 × 1,024、715 批、最长 782 tokens、截断 0，发布包 11,896,583 字节；恢复进程复用 408 块并编码 2,450 块，后续全量复用 2,858 块且连续发布包哈希一致。命令、分段耗时、内存和限制见 [P1 Dense 全库索引与批量查询](../../../docs/检索实验流程.md#p1-dense-全库索引与批量查询)。
- 12 道 P1 运行 `p1-dense-4b9ddb67c843` 完成 12、空结果 0、失败 0、待补 0，逐题保存 20 个不同候选与直接前 5；重跑复用 12。单题检索器与批次前 20 的块 ID、分数一致；种子 `20261221` 的首、中、末及随机块原文回查通过。
- 在项目根目录的 cmd.exe 中验证：`.\.venv\Scripts\python.exe -X utf8 -m myagent index --method dense --dense-dir .cache/dense`、`.\.venv\Scripts\python.exe -X utf8 -m myagent retrieve-batch --method dense --questions-dir data/retrieval --split dev --from-id DEV-001 --to-id DEV-012 --dense-dir .cache/dense --output-dir runs/retrieval`、`.\.venv\Scripts\python.exe -X utf8 -m pytest -q`。完整测试 `72 passed`。
- 2026-12-21：合并提交 `536e811` 后将 Ticket 04 工作树的忽略索引与检查点同步到主工作区 `.cache/dense`，`index.zip` SHA-256 为 `e537be6c96f24916ec05d9b4e4e1933f0ef3a3cf846697cd01f643479fd7fbf2`。主工作区重建复用 2,858 块、发布包摘要不变；DEV-001 单题实测前 20 块与留存批次逐项一致且最大分数差为 0。专项测试 `7 passed`，完整测试 `90 passed`。大索引、权重和检查点保持忽略，不纳入版本库。
