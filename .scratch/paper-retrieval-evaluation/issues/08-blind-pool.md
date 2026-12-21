# 08: 候选证据池与盲审

**What to build:** 复核人可以从 BM25 结果生成匿名评测候选池，逐块判定要点，补入新方法结果后继续复核并保留裁决历史。

**Blocked by:** 02 BM25 批量检索基线

**Status:** ready-for-human

- [x] 按题号和块 ID 合并各组候选与初始正例，保留来源供揭盲后追溯。展示去重前后数量和池外初始正例数量。相同输入重复导入不增加审核量。
- [x] 审核视图显示题意、要点、块正文、论文与出处，隐藏方法、分数和名次。已审空集、待审、争议、一个块支持多个要点及等价证据均可区分。
- [x] AI 初审全部候选，人工裁决全部争议并从其余题块对随机抽查 10%。抽查隐藏 AI 意见，保存种子、实际人审量、集合完全一致率及分歧。系统性分歧可扩大复核。
- [x] 演示补入等价证据、保存新标注版本、恢复中断审核及追溯旧版。提供全方法共用的已审池和待处理项。

## Comments

> 下方按时间追加；最新状态以最后一条为准，早期 243 对/101 项队列为阶段记录。

- 2026-12-21：新增 `review-pool` CLI 与 `myagent/review_pool.py`。真实输入为 Ticket 02 的 12 题 P1 BM25 运行和冻结题库：220 个候选行去重后仍为 220，另补入 23 个池外初始正例，共 243 个题块对。
- 2026-12-21：AI 结构化初筛覆盖 243 项（初始映射高置信 31、空结果 127、规则不能裁决的数值争议 85）；抽样种子 `20261221`，对其余 158 项向上取整抽查 16 项，人工队列共 101 项。当前实际人工审核量为 0，已审池 v0 为空，待审 158、争议 85；测试夹具中的人工记录不计入真实量。
- 2026-12-21：盲审视图不出方法、分数、名次和 AI 意见；支持争议裁决、抽查完全一致率、低一致率扩大复核、补入等价证据、不可变标注版本、旧版回查、按题块共用的已审池和断点恢复。说明见 [候选池与盲审](../../../docs/候选池盲审.md)，验收见 `tests/test_review_pool.py`。
- 在项目根目录的 cmd.exe 中验证：`.\.venv\Scripts\python.exe -X utf8 -m myagent review-pool build --run runs/retrieval/p1-bm25-c023360b9470 --question-root data/retrieval --output-root data/retrieval/review`；随后依次运行 `.\.venv\Scripts\python.exe -X utf8 -m myagent review-pool ai-screen`、`.\.venv\Scripts\python.exe -X utf8 -m myagent review-pool queue --seed 20261221 --fraction 0.1`、`.\.venv\Scripts\python.exe -X utf8 -m myagent review-pool export --output data/retrieval/review/reviewed_pool.json`。
- 2026-12-21：集成分支核验：12 题、220 个候选、23 个池外初始正例、243 个去重题块对；结构化初筛 243 项，其中 85 项争议，随机抽查 16 项，当前实际人工审核量 0；初筛不是外部模型实测，当前也不得视为已人工裁决。合并提交 `6aea062`，`tests/test_review_pool.py` 5 项通过，完整测试 83 项通过。
- 2026-12-21：审查修复后当前正式池为 `data/retrieval/review-pilot-v4`（池版本 `4c9930593a845bdefccb2ac839a0fb82fec411e53f5bd1f936a2e047100d518e`）：12 个最终配置、2,840 条候选行去重为 583 个检索来源题块对，加 13 个池外初始正例共 596 个题块对。`ai-screen` 默认改为固定真实 BGE-M3 语义初筛（复用已发布 Dense 索引块向量，仅在线编码 facet，阈值 support=0.64、empty=0.55，逐项不读取初始映射、来源或排名），得到 43 个支持、393 个空集、160 个争议；人工队列 160 争议 + 44 抽查 = 204 项（种子 `20261221`），实际人工审核仍为 0，v0 已审池为空，`formal_selection_ready=false`。31 个初始正例中仅 6 个达到 0.64（14 灰区、11 低于 0.55，范围 0.474～0.735、中位 0.568），文档已明确初筛不是人工召回真值且阈值未回调。`accept-ai` 为显式收口，仅在有人工记录、队列完成、无未决争议和扩大复核时接受未入队非争议项；当前尚未执行。历史 `review-pilot-v3`（31/368/197、237 队列）和 `data/retrieval/review` 保留追溯。
