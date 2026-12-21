# 16: 全量 AI 语义复核与等价证据检查

**What to build:** 对每个去重后的题块对给出可追溯的 AI 判断。先用试验池验证流程，再供开发集和验证集分别运行。与 15 共用 v2 输入，单独保存复核记录。

**Blocked by:** 08 候选证据池与盲审

**Status:** ready-for-human

- [x] 清点现有 596 个题块对。优先补查 262 项沿用初筛的记录，对另 334 项核对题目、要点、块正文、规则版本、隐藏来源和判定依据。仅复用符合要求的记录，其余逐项重审。
- [x] AI 初审全部新候选。语义复核时仅展示问题、必要要点、候选正文与出处，隐藏检索方式、排名、分数、先前结论和标准块映射。支持、已审无支持、待判定分别记录，给出短引或具体理由。
- [x] 检查漏标、误标、等价证据、数值单位、表头、跨论文归属和截断。记录新发现的等价块及其版本，补入后同题所有配置共用。以块内可见内容为判定依据。
- [x] 对冲突由 AI 再读原文并记录裁决理由。仍缺依据的条目保留待判定状态。输出与已确认判例的差异，供 18 合并时核对。
- [x] 演示断点恢复、重复导入、增量候选和版本变化。核对原池 596/596 项均有逐项复核记录，新增项另列并纳入最终分母。报告复用、新审、改判、等价证据、争议与待判数量，附可回查样例。
- [x] 通过公开入口验证初筛记录不能充当逐项复核、重复复核只计一次、隐藏字段和各划分独立处理。人工盲审量按实际记录，AI 改判数按版本差异统计。

## Comments

- 2026-12-22 实现：新增 `myagent/evidence_review.py` 与 `myagent evidence-review init|view|audit-legacy|import|propose|report|resume|versions` 入口。旧记录审计确认 262 项沿用初筛、334 项旧逐项记录均可复用 0 项，全部 596 项需重审；盲审视图隐藏块 ID、检索来源、方法、排名、分数、先前结论和标准块映射。
- 2026-12-22 复核：在 `data/retrieval/evidence-review-pilot-v1` 完成 596/596 项 AI 逐项复核（复核版本 v2），其中支持 62、无支持 534、待判 0、待审 0、过期 0、复用旧记录 0、新逐项复核 596、实际独立人工复核 0。相对 v2 改判 23 项：7 项空集补支持、14 项支持撤空、2 项收窄支持要点；61 项记录共保存 62 条检查发现（跨论文 30、截断 13、数值单位 9、其他 7、等价证据线索 2、表头 1）。
- 2026-12-22 等价证据与判例：保存独立 sidecar v1 共 7 项等价证据提案（`equivalent_evidence_proposals.json`），其中 DEV-001 两项与 T15 已确认判例一致，另有 5 项新增提案；`confirmed_case_differences.json` 记录确认判例 2 项、一致 2、差异 0。未修改 v4 候选池或 v2 标注。
- 2026-12-22 幂等与版本：修复第二次 `propose` 会丢失未变化提案 `proposal_version` 的问题并补回归测试；重复导入显示无变化 596、重复提案显示本次变化 0，`confirmed_case_differences.json` 字节不变。状态保留 `review-v0001.json`（初始化）与 `review-v0002.json`（导入后）不可变快照，断点恢复显示待审/过期/待判均为 0。
- 2026-12-22 验证：`pytest -q tests/test_evidence_review.py` 为 **10 passed**；T15/T16 与评分关联 6 个测试文件为 **57 passed**；补齐被忽略的 `reference/corpus/papers` 后全套 `pytest -q` 为 **172 passed, 2 skipped**（2 项为本地缺少模型权重的既有跳过）。合并 T15 后独立重建到 `runs/evidence-review-rebuild-final`，报告 `summary`、`coverage`、`question_breakdown`、`changed_from_v2`、`equivalent_evidence_proposals` 与 `confirmed_case_differences` 均与已提交版本一致；`git diff --check` 通过。本轮未新增依赖。
- 2026-12-22 交付：新增中文结果文档 [证据复核报告](../../../docs/证据复核报告.md)，记录数据范围、结果表、DEV-008 真实样例、复现与检测命令、文件定位和 T18 合并规则；原始状态、不可变版本和等价提案位于 `data/retrieval/evidence-review-pilot-v1/`。
- 2026-12-22 限制：判断仅依据块内可见正文，截断内容不跨块补全；只覆盖 12 道开发试验题的 596 个题块对；T16 未重算任何成绩，未把 AI 判断写成独立人工盲审，也未冻结正式方案；后续由 T18 合并 T15 与 T16、统一重算并验收。
- 2026-12-22 代码审查修复与投影同步：`evidence_review.py` 接入共用严格 JSON、canonical 哈希、题块身份和短引归一化；同步 `splits/dev/decisions.json`（596 条均含 `pair_identity_sha256`）、`current_review.json`（顶层含 `source_annotation_pool_version`）与 `report.json`/`report.md`（增加 `out_of_pool_proposals=0`、`ignored_proposals=0` 及空数组）。旧不可变快照 `versions/review-v0002.json` 未改写。
- 2026-12-22 复验：`tests/test_evidence_review.py` 为 **10 passed**，T15/T16 与评分关联 6 个测试文件为 **57 passed**，全套 `pytest -q` 为 **193 passed, 2 skipped**；文档 [证据复核报告](../../../docs/证据复核报告.md) 已补充投影字段、来源标注池版本与检测数字。
