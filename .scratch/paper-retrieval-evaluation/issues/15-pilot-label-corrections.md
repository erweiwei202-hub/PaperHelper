# 15: 已确认漏标修正与评分回归验证

**What to build:** 用已确认的两处 Self-RAG 判例修正试验标注，让读者能从变化的成绩追到具体原句。基于现有 v2 快照独立开展，交付两项修订记录和单独重算结果，供 18 合并。

**Blocked by:** 08 候选证据池与盲审、09 自动评分与评测报告

**Status:** ready-for-human

- [x] 核对 DEV-001 的题目、块标识与原文。第 52～68 行由空集补为 F1，依据是评估检索段落的相关性。第 149～166 行由空集补为 F2，依据是判断输出是否得到段落支持。记录用户已确认的判例来源，独立人工盲审量按实际记录。
- [x] 从 v2 生成独立修订版本，逐项对比确认恰好修改两项。重复应用同一修订保持幂等，原题、块正文或原标注版本冲突时列出差异。
- [x] 固定 12 组排名，重算 144 条记录，报告三项主指标、受影响的题号和证据。核对试算预期，中文 BM25 重排完整命中由 4/12 变为 5/12，英文改写 BM25 直接截取由 5/12 变为 6/12，另 10 组完整命中题数相同。偏差逐项解释。
- [x] 提供可重复的检测命令和回归测试，覆盖两段分别支持单一要点、合并覆盖 2/2、旧版重放和其他题目得分一致。保留修订前后结果及原文链接。

## Comments

- 2026-12-22 实现：新增 `myagent/pilot_label_corrections.py`（判例核对、v3 生成与幂等应用、固定排名重算、结果写出）与 `myagent label-corrections verify|apply|rescore` 入口；固化 `data/retrieval/review-pilot-v4/inputs/confirmed-cases.json`，并生成独立 `data/retrieval/review-pilot-v4/annotations/review-v0003.json`（v2 上恰好修改 2/596 个题块对，594 项不变；正例 69→71、空集 527→525；未改动 v2、`current_annotations.json`、`review_state.json` 或 `pool/`）。
- 2026-12-22 验证：`label-corrections verify --revised-annotation data/retrieval/review-pilot-v4/annotations/review-v0003.json --require-paper-text` 通过（2 项判例、原文引句核对通过、修订文件核对通过、单要点支持与合并覆盖 2/2 均为真）；`label-corrections rescore` 重算 12 组 × 12 题 = 144 条，排名逐条一致，中文 BM25 重排 4/12→5/12、英文改写 BM25 直接 5/12→6/12，其余 10 组完整命中题数不变，其余 11 题 132 条记录完全一致，8 项核对全部通过、`deviations` 为空。
- 2026-12-22 测试：`tests/test_pilot_label_corrections.py` 共 10 项通过；关联 5 个测试文件 47 项通过；全套 `pytest -q` 为 162 passed, 2 skipped（缺少本地模型权重的既有跳过）。本轮未新增依赖。
- 2026-12-22 交付：`docs/标注修正重算.md` 记录结果、复现命令、文件位置、检测命令与共同修正过程；本地重算报告 ID `af9babe8da4937b44d8d8d59f8574ef55b93e57f44dda6a4287e76414753bc18`（目录 `runs/label-corrections-reports/label-corrections-af9babe8da4937b4/`，`runs/` 为本地忽略目录）。
- 2026-12-22 限制：两项来自用户共同校准确认，独立人工盲审量仍为 0；v3 不是人工真值，也不用于冻结正式选型或替代 T16、T18。
- 2026-12-22 代码审查修复：`pilot_label_corrections.py` 接入共用 `review_common.py`，统一拒绝重复 JSON 键、canonical SHA-256 与规范 LF 文件摘要；v2/v3 标注内容未改写，`tests/test_pilot_label_corrections.py` 维持 **10 passed**，全套回归 **193 passed, 2 skipped**。T15 历史重算报告与旧 ID 保留作对照；当前 T18 重算使用修复后的 `scoring_report` 来源识别，见 T18 v2 记录。
