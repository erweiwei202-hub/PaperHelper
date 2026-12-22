# 12: 实验分析与检索方案选型

**What to build:** 以完整 60 道开发题的同题对照解释各项技术的收益与成本，决定默认路径是否启用重排，冻结用于独立验证的参评配置及基线。

**Blocked by:** 11 60 道开发集正式实验

**Status:** ready-for-human

**当前结果（2026-12-22）：** T12 选型与验证冻结已完成，等待用户验收。基于 T11 的 60 道开发题 × 12 配置、720 条统一 AI 标注记录与 66 对比较，冻结 T13 四个计分配置 `P1-B`、`P1-DR`、`P2-H`、`P2-HR`（60×4＝240 个计分组合），`P1-D` 作为 `P1-DR` 的来源运行（60 条，不计分）。T13 实验卡 `T13-2026-12-22-v1` 已冻结但**尚未运行**，`VAL` 未读取，验证结果尚未产生。

- [x] 核对 11 的开发集 AI 标注验收记录、规则版本、逐项覆盖和未决项。按冻结的 AI 标注比较方案，在选型报告中列出标注局限和实际人工量（独立人工盲审 0、人工抽查 0、人机一致率无样本），供 13 沿用同一判定规则。
- [x] 比较 Dense、混合检索、重排和改写的增益，按共同有效题报告完整命中新增与丢失、前五覆盖、前二十召回上限及延迟。对关键退化提供原文和排名变化（`key_pairs`、`recall_and_fusion`、`representative_cases`）。
- [x] 每个失败例登记一个主因和可选次因（364 条），按查询、分块、召回、融合、排序、冗余、标注和生成归类；查询/分块/标注只登记证据支持的案例，生成错误仅在完整问答中判定，本轮不判定生成错误。
- [x] 优先比较完整证据命中率@5，其次查看前五要点覆盖、退化案例和成本，质量相近时优先低成本。记录选择理由、可接受额外时延（暖缓存 P95 ≤ 2,000 ms、冷填充 ≤ 16,000 ms）及限制；`cost_usd.total=null` 不写成零成本。
- [x] 按同一路径的直接截取与重排配对，分别展示实际推理成本和缓存复用收益；说明启用重排的依据，冻结重排权重版本、精度、批大小、联合输入长度、排序规则和 T13 独立缓存策略。
- [x] 在查看验证结果前封存基线、候选方案、模型和提示词版本、索引、融合与截断参数、指标、运行预算及配对分母规则。

## Comments

- 2026-12-22 实现与产物：新增 `myagent/validation_plan.py` 与 `validation-plan build|verify` 入口；生成 `data/retrieval/validation-plan-v1.json`（101,255 字节，SHA-256 `ecbfc1a229cb9b7865ceffdf9dd7213111bd8bbcbc325f13e3b563164311590a`，计划 ID `08439424c0fe1be9c781cd069c70a20f4ad70b6ca15a17e6befb2ac4af828404`，`status=frozen_not_run`）、`data/retrieval/validation-plan-v1.manifest.json`（853 字节，SHA-256 `bbda4db7...`）与 `data/retrieval/reports/t12-selection-analysis-v1.json`（889,356 字节，SHA-256 `40d313bb...`，分析 ID `d2a776f7e21b63d34d385f4241c83558578af16104e02e847a64a33f159b410d`）。
- 2026-12-22 选型结果：开发集 `Complete Evidence Hit@5` 为 `P1-B` 13/60、`P1-DR` 38/60、`P2-H` 33/60、`P2-HR` 39/60；六组同候选重排配对新增 8/10/11/7/8/6、丢失均为 0、`Facet Recall@20` 差均为 0。`P1-DR→P2-HR` 新增 5、持平 51、丢失 4（`DEV-019、023、041、053`），`ΔnDCG@5=-0.0131`，并非全指标支配，因此保留 `P1-DR` 作无改写强备选。`P2-H→P2-HR` 是唯一预先声明的纯重排开关配对（新增 6、丢失 0）。P1/P2 两路并集覆盖分别 42/60、48/60，融合截断题分别 `DEV-002、029` 与 `DEV-012、014、041、053、057`；不能把 Hybrid 组合收益单独归因于 RRF。
- 2026-12-22 失败与限制：720 条记录中失败 364 条（主因：空结果 20、初始召回缺口 238、融合截断 14、排序错误 92；次因：冗余 7、块截断 10、改写退化 32）。AI 标注 2,761/2,761 为 AI 逐项复核与 AI 裁决，独立人工盲审 0、人工抽查 0、人机一致率无样本，不是人工真值；T11 六组重排共用 fill 缓存，不能直接横比冷/热延迟，Hybrid 冷缓存须由 T13 独立缓存实测。T13 未运行，`VAL` 未读取，`data/retrieval/formal-val-v1` 与 `runs/t13/` 不存在。
- 2026-12-22 检测与交付：`validation-plan verify` 10/10 通过（含计划/分析重建一致）；`pytest -q tests/test_validation_plan.py` 5 passed；关联 6 个测试文件 72 passed（45.71 秒）；全套 `pytest -q` 209 passed, 2 skipped（跳过为缺 BGE-M3 INT8 与 opus-mt-zh-en 权重）；`formal-evidence verify` 通过（874 文件、101,293,976 字节）；`label-freeze verify` 25/25 通过；`git diff --check` 通过。新增中文结果文档 [T12 选型与验证冻结](../../../docs/T12选型与验证冻结.md)，同步 `README.md` 与 `进度.md`。
- 2026-12-22 代码审查修复复核：`validation-plan verify` 在本机 `reference/corpus/papers/text` 存在时先核对 20 篇正文的 raw/LF/CRLF 并沿用冻结 `text_tree` 元数据，正文缺失时按冻结元数据离线校验；新增 `--require-local-text` 强制核对；选型分析路径改为按计划/清单所在目录解析并兼容旧冻结命令模板。实测：补齐本机正文时 v1 为 12/12、v2 为 13/13、v3 为 14/14；临时移开本机正文后三者离线仍通过，v1 加 `--require-local-text` 报 `local_text_required`（退出码 1）；`pytest -q tests/test_validation_plan.py` 为 10 passed，关联 6 个测试文件为 81 passed；补齐本机忽略语料后全套 `pytest -q` 为 366 passed, 2 skipped。边界：`reference/corpus/papers/{text,pdf}` 与 `runs/` 仍为本地忽略资产，未补语料的干净检出运行依赖真实语料的测试仍会失败；冻结计划、选型分析 JSON 与 `formal-dev-v1` 均未改写，本轮未重跑模型。T13 后续 v3 已完成并归档到 `data/retrieval/validation-v3`，见 T13 独立验证报告。
