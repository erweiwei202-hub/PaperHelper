# 18: AI 标注冻结、统一重算与质量验收

**What to build:** 合并已确认判例和全量 AI 复核结果，冻结一份可回查的试验标注，用相同排名重算全部方案。交付可在 11 和 13 各自候选池上复用的验收流程。

**Blocked by:** 09 自动评分与评测报告、15 已确认漏标修正与评分回归验证、16 全量 AI 语义复核与等价证据检查

**Status:** ready-for-human

- [x] 核对两份输入的题库、块库、候选池和基础标注版本。按题号与块标识合并，优先保留 15 的已确认判例，记录冲突和理由。同一题块只计一次，重复合并结果一致。
- [x] 检查原池和新增候选的逐项复核覆盖率达到 100%，未决争议、待审和缺失理想正例均为 0。遇到缺项时列出受影响的题、块和配置，补审后可续跑。
- [x] 按用户选定的 AI 判定流程记录验收状态。AI 负责争议裁决，人工抽查量如实列出。AI 验收、既有共同确认判例和独立人工盲审分别统计，人工抽查为 0 时人机一致率标为无样本。人工抽查不作为发布条件。
- [x] 保存不可变标注和质量报告，提供初筛、复核、裁决与最终要点的回查链。固定试验排名，重算 12 组 × 12 题及 66 对方案，对照 v2、15 仅修两项的版本和合并版，解释每次变化来源。
- [x] 验证同一输入可重复评分，缺审、错版本、判例覆盖和重复计数均可检测。给出成绩、共同有效分母、变化题号、限制、复现命令和文件位置。
- [x] 用试验数据和隔离夹具验证流程可复用。11、13 在各自产生排名后分别建池、复核、冻结和重算。试验池验收与后续真实数据运行解耦。

## Comments

- 2026-12-22 实现：新增 `myagent/label_freeze.py`、`myagent/label_rescore.py` 与公开入口 `myagent label-freeze freeze|resume|verify|rescore|versions`。核验候选池、题库、2,858 块块库、v2 标注、T15 确认判例与 v3、T16 `review_state`/`proposals` 的版本和摘要；严格检测重复 JSON 键、重复 decisions/proposals 与判例冲突；T15 判例优先，按题号和块 ID 去重；缺审、待审、过期、待判、缺失理想正例或要点未覆盖时阻断并列出受影响题号、块 ID 与配置，补审后可 `resume` 续跑；不可变写出，冲突不覆盖旧版本。
- 2026-12-22 冻结：生成不可变 v4 标注（`data/retrieval/label-freeze-pilot-v1/annotations/review-v0004.json`）及质量报告、Markdown、清单和状态文件。596/596 个题块对全部已审，支持 62、空集 534；AI 逐项复核 596，相对 v2 改判 23（7 空集→支持、14 支持→空集、2 支持要点变化）；旧初筛 262 与旧逐项 334 合规复用 0；用户确认判例 2（与 T16 一致 2、冲突 0）；独立人工盲审 0、人工抽查 0、人机一致率无样本；T16 检查发现 62 条；等价证据提案 7 项全部已在原池、新增候选 0，无需新池或新索引；待审/过期/待判/缺审/缺失理想正例/未覆盖要点均为 0。冻结 ID `d62370a565fcfed729a2de2370aef4a4c9880715e269bb578fd0f33a76c6d2f6`，`frozen_at=2026-12-22T05:17:56+08:00`，`ai_acceptance=accepted`，`pilot_freeze_accepted=true`，`formal_selection_ready=false`。`label-freeze verify` 的 12 项产物与来源校验全部通过。
- 2026-12-22 重算：固定证据包 `data/retrieval/pilot-evidence-agent-v2` 的 12 组 × 12 题排名，对 v2、v3、合并 v4 各重算 144 条记录和 66 对方案。三版本排名逐条一致，每配置共同有效分母 12/12，未配对 0；7 项检查全部通过，`deviations` 为空，重复重算报告 ID/内容一致。报告 ID `1196034a8836519c27a63bc8c8fcd87b68b6aad7c1817d99e84606704efc8624`，目录 `runs/label-freeze-reports/label-freeze-rescore-1196034a8836519c/`，紧凑摘要 `data/retrieval/reports/pilot-label-freeze-v4-rescore-summary.json`。
- 2026-12-22 成绩与变化：完整命中 v2/v3/合并 v4 依次为 P1 BM25 直接 3/3/3、P1 BM25 重排 4/5/5、P1 Dense 直接 7/7/6、P1 Dense 重排 7/7/7、P1 Hybrid 直接 5/5/5、P1 Hybrid 重排 7/7/7、P2 BM25 直接 5/6/6、P2 BM25 重排 6/6/6、P2 Dense 直接 6/6/5、P2 Dense 重排 8/8/8、P2 Hybrid 直接 7/7/7、P2 Hybrid 重排 8/8/8。v2→v3 改 2 项（`DEV-001`）；v3→合并改 21 项（`DEV-004/005/008/009/010/011/012`，50 条逐配置记录）；v2→合并改 23 项（8 题、61 条逐配置记录、66 对主指标变化 36/66、含次要指标 63/66）。完整命中新增 P1 BM25 重排 4→5、P2 BM25 直接 5→6；丢失 P1 Dense 直接 7→6、P2 Dense 直接 6→5，后两者均由 `DEV-011` 撤销不支持 F1 的块支持造成（P1 前五含 `selfrefine:references:l1206-1221:c53600-54600:94f29872fb4a`，P2 前五含 `selfrefine:4-analysis:l602-618:c24000-25000:00b22084930e`）。
- 2026-12-22 验证：`pytest -q tests/test_label_freeze.py` 为 **14 passed**；关联 7 个测试文件为 **71 passed**；补齐被忽略的 `reference/corpus/papers` 后全套 `pytest -q` 为 **186 passed, 2 skipped**（2 项为本地缺少模型权重的既有跳过）；`git diff --check` 通过，本轮未新增依赖。覆盖合并优先级/去重/溯源、重复合并与不可变写出、T15/T16 冲突裁决、缺审/待审/过期/待判与受影响配置、缺失理想正例/未覆盖要点、版本/候选池/规则/修订冲突、判例覆盖与引句校验、其他划分隔离、重复输入/JSON 键检测、三版本重算与写出、分母未配对、CLI 端到端和真实数据验收。
- 2026-12-22 交付：新增中文结果文档 [标注冻结与统一重算](../../../docs/标注冻结与统一重算.md)，按“做出了什么、怎样复现、结果放在哪里、怎样检测、怎样共同修正”组织，含 DEV-011 真实样例、cmd.exe 复现命令、文件定位、检测方法、限制与 23 项变更明细；更新 `README.md` 与 `进度.md`。
- 2026-12-22 限制：只覆盖 12 道开发试验题的 596 个题块对和固定 12 组排名重放，不重新调用检索、改写或重排模型；独立人工盲审与抽查均为 0，AI 标注和用户确认判例不等于独立人工真值；试验池验收与正式 T11 解耦，正式选型需完整 60 题开发集独立建池、复核、冻结并批准实验卡；当时 `scoring_report` 的旧来源标签不识别 T18 新来源，合并版权威分项统计以质量报告 `summary` 与重算摘要 `label_freeze_counts` 为准（该限制已由下方代码审查修复解决）。
- 2026-12-22 代码审查修复：新增 `myagent/review_common.py` 并接入 T15/T16/T18、评分与矩阵入口，统一严格 JSON、canonical SHA-256、规范 LF 文件字节/摘要、题目与题块身份及短引校验；修复派生候选池 `source_annotation_pool_version` 与跨池 T15 判例兼容、清单文件/角色/路径/字节/摘要/冻结 ID 校验；`scoring_report` 与 `pilot_matrix` 识别 `ai_evidence_review` 与 `user_confirmed_case`，合并版 `ai_agent_labeled_pairs=596`，`actual_human_reviewed_pairs=0`，正式选型门槛仍为 false。
- 2026-12-22 重冻 v2：保留旧 `label-freeze-pilot-v1`，生成 `data/retrieval/label-freeze-pilot-v2`，冻结 ID `256d35cd76f0bc70bdc2649ad5d66f465b024927ef0034cd531050d9dc482e7f`、`frozen_at=2026-12-22T06:45:00+08:00`；596/596 题块对、支持 62、空集 534、AI 逐项复核 596、相对 v2 改判 23、确认判例 2（一致 2、冲突 0）、独立人工盲审 0、等价提案 7 全在原池、新增候选 0；`label-freeze verify` **24/24 项通过**。默认 `--output-root` 已切到 v2。
- 2026-12-22 v2 重算：固定 12 组 × 12 题重算报告 ID `7ac9287bb125f60f19a69bcf1493080ad64b6f749672d19030c00e859429a1fe`（目录 `runs/label-freeze-reports/label-freeze-rescore-7ac9287bb125f60f/`），紧凑摘要 `data/retrieval/reports/pilot-label-freeze-v4-rescore-summary-v2.json`；三版本各 144 条、66 对方案、共同有效分母 12/12、未配对 0，7/7 项检查通过，成绩与旧版一致；新评分器报告 ID 为 v2 `4ff8ab6c…`、v3 `18e3efb…`、合并 v4 `b8db6055…`。
- 2026-12-22 v2 验证与交付：`tests/test_label_freeze.py` **21 passed**、关联 7 个测试文件 **78 passed**、全套 `pytest -q` **193 passed, 2 skipped**；同步 [标注冻结与统一重算](../../../docs/标注冻结与统一重算.md)、[证据复核报告](../../../docs/证据复核报告.md)、[README.md](../../../README.md) 与 [进度.md](../../../进度.md)，旧 v1 冻结/重算 ID 与摘要移入历史说明。
