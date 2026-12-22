# 11: 60 道开发集正式实验

**What to build:** 在完整 60 道开发题上建立正式 BM25 基线，运行消融对照并开展检索调优，为方案选型提供可复算的同题结果。

**Blocked by:** 01 构建并冻结 120 道评测题库、10 12 道试验题全流程验收、18 AI 标注冻结、统一重算与质量验收

**Status:** ready-for-human

**当前结果（2026-12-22）：** T11 实现、720 组合全量运行、开发集 AI 复核冻结、统一重算和永久证据包归档均已完成，等待用户验收并决定是否进入 T12；本工单不作为 T12 选型或 T13 独立验证结论。

- [x] 核对试验反馈引起的题目、标注和配置变化。只复用版本一致的运行，12 道试验题计入 60 题一次。验证题与标注保持封存。
- [x] 执行 60 题 × 两种查询协议 × 六种配置，共 720 个计划组合。保留运行版本、查询、分阶段排名、原文、计时条件和资源成本，失败可续跑。
- [x] 第一版固定前 20 取前 5，重排组统一用 BAAI/bge-reranker-v2-m3。对候选深度、融合参数或改写提示词的额外调优另记版本、变量和运行数，分别在完整开发集上配对比较，保留原始基线。
- [x] 对开发集独立建池，沿用 16、18 的全量 AI 复核和争议裁决流程，冻结开发集自己的标注后统一重算。报告逐项复核覆盖率、实际人工量、有效数、共同分母、遗漏、退化、异常和题型及线索分组表现。

## Comments

- 2026-12-22 用户选择 AI 负责证据复核与裁决。18 用试验池验收流程，作为本工单正式实验的前置条件。模型恢复、工具开发和单题预检可与 15、16、18 并行准备。正式实验范围按实验卡确认。
- 2026-12-22 T18 v2 已由用户验收。T11 启动只等四张实验卡的用户明确批准、模型可用和运行版本固定；候选池、AI 复核、标注冻结与结果归档都在实际排名产生后进行，不另设启动前工具工单。
- 2026-12-22 T11 全量完成：用户 11:24:16 直接授权完成剩余工作、720 组合和卡 1～3 既有分析，原卡版本 `T11-2026-12-22-v1` 与全部“不能下的结论”保留，批准记录在 `data/retrieval/formal-dev-v1/approvals.json`。12 个配置均计划 60、有效 60、失败 0、待补 0；`P1-B`/`P1-BR` 各 50 `scored` + 10 `scored_empty`，其余 10 组各 60 `scored`，共 720 条（700 `scored`、20 `scored_empty`）。正式矩阵使用主仓库 `c4fd3b074c35b9dedd45971f8612755da1128df2`（`dirty=true`），worktree `b909` 的 P1-D/P1-BR 版本漂移运行已隔离排除。
- 2026-12-22 开发集标注与证据包：候选池 `8855159c...`，v1 因 `DEV-025` 缺少 F2 理想块被质量门 `blocked`（冻结 ID `58ec994e...`）；按批准的相邻重叠块补漏方案生成 v2，保留原 2,760 条判定，新增块经 AI 裁决支持 F2；v2 冻结 ID `943b7fe189b79d4d7ca47b86992a29c9df6673c0982727a624fe7bde0f72b810`，2,761/2,761 题块对（支持 264、空集 2,497、AI 逐项复核 2,761、相对初始基线改判 183、确认判例 0、独立人工盲审 0、人工抽查 0）。`formal-dev-v1` 永久证据包 874 文件、101,293,976 字节，报告 ID `bdc8768dc6657e57f5dc6f511abf006bdba0311f8c27831cb7b933d3a61f8bd2`；原始 `score-report` 重算报告 ID `8b1ddbfaec224a71d8e1c99bb72e48e6d702c8e3a12a54baace54be876f468fc`，720 条与 66 对比较一致，差异仅来自证据包路径/正文规范化。
- 2026-12-22 结果与限制：`Complete Hit@5` 从 `P1-B` 13/60 到 `P2-HR` 39/60，卡 1～3 的六对改写、12 对召回与并集诊断、六组重排配对均已在同一张卡填写；六组重排候选不变量 360/360 通过、丢失 0、`Facet Recall@20` 差均为 0。开发集包含 12 道探索题，标注为 AI 逐项复核和 AI 裁决，非人工真值；P1-B/P1-BR 有 10 条成功空结果，重排缓存条件不同，延迟不能横比，`cost_usd`/建库耗时缺失。T12 选型、T13 `VAL` 独立验证、独立人工盲审和生成回答评价未执行，不能由本工单推出默认路径或统计显著。
- 2026-12-22 验证与交付：关联测试 **67 passed**，全套 `pytest -q` **204 passed, 2 skipped**（缺 BGE-M3 INT8 与 opus-mt-zh-en 权重各 1 项）；`formal-evidence verify`、`replay`、`analyze`、证据包重建、`label-freeze verify` 25/25 和 12 目录 `score-report` 均通过。新增中文结果文档 [T11 正式实验报告](../../../docs/T11正式实验报告.md)，同卡回填 [T11 正式实验方案](../../../docs/T11正式实验方案.md)，同步 `README.md` 与 `进度.md`；历史 `T11P1-B基线结果.md` 已加阶段提示。
- 2026-12-22 代码审查修复复核：`formal-evidence` 对正式包启用严格题号、运行/改写摘要、改写快照、配置、重排来源与候选序列校验；`build` 改为同级 staging 自检后再替换，非正式夹具需 `--allow-non-formal`，替换正式包需 `--allow-formal-overwrite`；`questions validate|freeze` 增加 `--text-dir`，题库/切面/BGE 冒烟测试使用 `tests/conftest.py` 临时正文。实测：`formal-evidence verify data/retrieval/formal-dev-v1` 通过（874 文件、101,293,976 字节、60 题、12 配置，报告 ID `bdc8768d...`），`replay` 为 12 配置/720 条，`analyze` 输出 SHA-256 仍为 `14f0f939...`；`label-freeze verify` 开发集严格模式 25/25；`pytest -q tests/test_review_pool.py tests/test_label_freeze.py tests/test_evidence_review.py tests/test_scoring_report.py tests/test_formal_evidence.py` 为 71 passed，`tests/test_question_bank.py` 为 7 passed；补齐本机忽略的 `reference/corpus/papers/{text,pdf}` 后全套 `pytest -q` 为 366 passed, 2 skipped。边界：本地忽略语料与 `runs/` 不入库，干净检出运行 corpus/BM25/search/chunk 用例如仍需本机资产；本轮未重跑模型，未改写 `formal-dev-v1` 冻结文件或既有成绩。
