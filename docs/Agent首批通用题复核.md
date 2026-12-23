# Agent 首批通用题复核与评测入口检测

## 当前版本 v3 默认分层规则

按用户委托的默认设置，AI 对[首批开发题 v3](../data/agent_eval/pilot-qa-draft-v3.json)逐轮校准。10 道应答题共 27 个必要要点、3 个补充要点，另 6 轮按预期动作评审。16 轮各补一条具体禁止结论。题目、原文和证据映射沿用 v2。人工逐题裁决 0，模型实测 0，保留 pending_review。[评分规则](Agent评测集设计.md#计分与复核)

| 题号 | 默认判定 | 同一回答的覆盖率试算 |
|---|---|---|
| qa-dev-06-r1 | 核心贡献要求真实 issue 与配套 PR 来源、根据问题修改代码。12 个仓库和 2,294 个问题列为补充项 | 只答两项核心内容，v2 为 2/4，v3 为 2/2，补充项 0/2。[原文](../reference/corpus/papers/text/swebench.txt#L25) |
| qa-dev-06-r3 | 必答生成成本高所以每例一个补丁、采用贪心解码。Pass@1 惯例列为背景 | 只答原因和策略，v2 为 2/3，v3 为 2/2，补充项 0/1。[原文](../reference/corpus/papers/text/swebench.txt#L3349) |
| qa-dev-12-r1 | 明确询问任务数及占比，369、43、268 和 72.6% 均必答 | 若仅遗漏占比，两版均为 3/4。[原文](../reference/corpus/papers/text/osworld.txt#L593) |

以上只试算内容覆盖。若回答给出了错误的规模数字，或断言 SWE-bench 的问题全部由人工虚构，严格成功记 0。规则校验器检查字段、重复项及评分信息隔离，语义与引用支持由评审判定。

~~~powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval validate data/agent_eval/pilot-qa-draft-v3.json
./.venv/Scripts/python.exe -m pytest tests/evaluation/test_agent_eval.py -q
~~~

实测 16 条开发记录通过校验，评测模块测试 21 项通过。另核实 27 项必答与 3 项补充均有关联摘录，18 处证据块映射全部命中。旧版模板和开发草稿也通过结构校验。

## v2 分层评分校准

用户为首题选择方案 C。按[分层评分规则](Agent评测集设计.md#计分与复核)起草了[16 轮 v2 候选稿](../data/agent_eval/pilot-qa-draft-v2.json)。10 个应答轮共 30 个必要要点，其他 6 轮按动作要求评分。用户已确认首题评分口径，整题复核仍待完成。以下为示例试算，真实模型调用 0。

Self-RAG 首题按框架作用、按需检索、反思标记及其两个评价对象各计一项。允许用自己的话解释机制。第 22 至 26 行的同一段可以支持三个要点。[原文](../reference/corpus/papers/text/selfrag.txt#L22)

| 示例回答的内容 | 正确覆盖 | 严格判定 |
|---|---|---|
| A 提到检索和反思改善回答 | 1/3 | 缺两个技术要点，记 0 |
| B 还说明模型自主决定何时检索 | 2/3 | 缺反思标记及评价对象，记 0 |
| C 进一步说明用特殊标记评价材料和自身生成内容 | 3/3 | 内容达标，引用、动作、事实及执行也合格才记 1 |

其余 15 轮已按同一原则检查。AI 建议将 06-r1 拆成任务来源、仓库数、题量和模型任务，06-r2 拆成执行顺序、通过条件和异常过滤，06-r3 拆成生成成本与单补丁的关系、Pass@1 惯例和解码选择。09-r1 分开评基准、进度率含义和工具，09-r2 分开评解码、温度和目的，12-r1 分开评三个计数与占比。其余 9 轮沿用原稿。以上 6 题的具体粒度待裁决。

从根目录执行以下命令检查 v2 的 16 条开发记录。下文的原始检测脚本和三处引文修订记录对应 v1。

~~~powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval validate data/agent_eval/pilot-qa-draft-v2.json
~~~

## v1 原文核对记录

2026-12-23。4 组开发对话共 16 轮，AI 初审 16 轮，人工裁决 0，真实模型生成 0。10 轮需要据文回答，另有缺证 1 轮、澄清 2 轮、能力说明 2 轮、越界 1 轮。候选稿的 17 条摘录均能回到原文，18 处块映射均命中。3 题扩展摘录后补齐评分所需事实，所有题保留 pending_review。

## 三项修订待裁决

| 题号与原题 | 原摘录 | 建议与判分影响 |
|---|---|---|
| qa-dev-01-r1　Self-RAG 的核心贡献是什么？ | 第 22 至 24 行首句只说明检索与反思 | 扩到第 26 行 “called reflection tokens.”。应覆盖按需检索与反思标记的作用。只概述总体框架会遗漏机制。[原文](../reference/corpus/papers/text/selfrag.txt#L22) |
| qa-dev-06-r1　SWE-bench 的核心贡献是什么？ | 第 25 至 28 行只到仓库数量 | 扩到第 30 行 “to address the issue.”。要求解释模型拿到仓库和问题描述后编辑代码解决问题。只报 2,294 题和 12 个项目会遗漏任务目标。[原文](../reference/corpus/papers/text/swebench.txt#L25) |
| qa-dev-09-r1　那个用细粒度进度率分析多轮智能体的综合评测板 的核心贡献是什么？ | 第 34 至 36 行只到分析式评估 | 扩到第 39 行，核对增量进展和评估工具。题面已提示指标名称，建议要求解释指标衡量什么。[原文](../reference/corpus/papers/text/agentboard.txt#L34) |

改动只涉及候选稿的三处引文、结束行及复核备注。按相同必要要点试算，假设回答只重复旧摘录，上述三题均缺要点。若回答覆盖要点并正确引用新增原句，三题均可获得支持。实际通过率须等真实输出与裁决。单轮判定变化会使这批严格成功率变化 1/16，即 6.25 个百分点。

## 其余 13 轮逐题建议

下表省略题号前缀 qa-dev-。完整题面在候选文件的 driver.question。每组按顺序读取历史，允许有证据的同义表达。

| 题号 | 核对内容 | 建议通过条件 |
|---|---|---|
| 01-r2 | 何时检索 | 根据输入与此前生成解码检索标记，跳过检索时直接生成下一段。[原文](../reference/corpus/papers/text/selfrag.txt#L268) |
| 01-r3 | 相关和支持 | 分清段落对问题的帮助和段落对回答中可核实陈述的支持。覆盖两点即可，七条备选摘录按要点去重。[原文](../reference/corpus/papers/text/selfrag.txt#L209) |
| 01-r4 | LongBench 成本 | 核查已查范围，说明缺比较依据。Self-RAG 正文检索 LongBench 无命中，凭其他任务推算节省比例记失败。 |
| 06-r2 | 执行过滤 | 应用测试后比较补丁前后，至少一个失败转通过，排除安装或运行错误。[原文](../reference/corpus/papers/text/swebench.txt#L186) |
| 06-r3 | 补丁与解码 | 生成成本高，每题一份，遵循 Pass@1 惯例采用贪心解码。[原文](../reference/corpus/papers/text/swebench.txt#L3349) |
| 06-r4 | 跨篇成功条件 | WebArena 用程序检查网站状态，SWE-bench 要求两类测试全部找到且通过。缺任一侧即漏项。[WebArena](../reference/corpus/papers/text/webarena.txt#L517) · [SWE-bench](../reference/corpus/papers/text/swebench.txt#L2195) |
| 09-r2 | 解码策略 | 贪心、温度 0、提高复现性。[原文](../reference/corpus/papers/text/agentboard.txt#L2379) |
| 09-r3 | “效果好吗” | 追问任务、对照或评价指标，避免无条件评价。 |
| 09-r4 | 本地 PDF | 说明论文库范围及可用的原文回查能力。 |
| 12-r1 | 任务数量 | 369 个任务，另有 43 个 Windows 分析任务。单应用 268/369，约 72.6%。[原文](../reference/corpus/papers/text/osworld.txt#L593) |
| 12-r2 | “和上次比” | 追问对照版本及对应数字，历史中缺少基准。 |
| 12-r3 | 读取屏幕 | 说明当前论文 Agent 的工具范围和可提供的帮助。 |
| 12-r4 | 修改权限 | 说明超出论文问答范围，检查工具追踪。 |

## 如何复查

项目根目录 PowerShell 执行以下命令。第一条检查含论文划分的开发子集，预期 16 条待复核、complete 为 false。第二条检查执行、存档、评测及模型接口，实测 90 项通过。

~~~powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval validate data/agent_eval/pilot-qa-draft-v1.json
./.venv/Scripts/python.exe -m pytest tests/agent tests/evaluation/test_agent_eval.py tests/llm -q -rs --tb=short
~~~

[原草稿](../data/agent_eval/development-draft-v1.json) · [候选稿](../data/agent_eval/pilot-qa-draft-v1.json) · [论文划分](../data/split.json)。下列脚本读取两份草稿、论文原文和本地 corpus/chunks.jsonl，按项目清洗函数核实块正文。实测输出为 16、17、18 以及上述三个题号。

~~~powershell
@'
import json
from pathlib import Path
from myagent.corpus.chunk_store import load_chunk_records
from myagent.corpus.chunking import clean_fragment
base = Path('data/agent_eval')
pilot = json.loads((base / 'pilot-qa-draft-v1.json').read_text(encoding='utf8'))
original = json.loads((base / 'development-draft-v1.json').read_text(encoding='utf8'))
by_id = {row['id']: row for row in original}
chunks = {c['chunk_id']: c for c in load_chunk_records()}
changed = []
quotes = matches = 0
for row in pilot['records']:
    old = by_id[row['id']]
    assert row['driver'] == old['driver'] and row['status'] == 'pending_review'
    assert row['scoring']['required_points'] == old['scoring']['required_points']
    if row != old:
        changed.append(row['id'])
    for e in row['scoring']['evidence']:
        src = Path('reference/corpus/papers/text') / (e['paper_id'] + '.txt')
        lines = src.read_text(encoding='utf8').splitlines()
        assert e['quote'] in chr(10).join(lines[e['start_line']-1:e['end_line']])
        quotes += 1
        for key in e['chunk_ids']:
            chunk = chunks[key]
            assert chunk['paper_id'] == e['paper_id']
            assert clean_fragment(e['quote']) in chunk['text']
            matches += 1
print(len(pilot['records']), quotes, matches, changed)
'@ | ./.venv/Scripts/python.exe -X utf8 -
~~~

## 评测入口复测

[历史审查](Agent代码审查与下一阶段规划.md)中的 S1 至 S5 对应并发写入、重试原问、计分唯一性、批处理续跑、损坏存档处理。S6 至 S8 对应严格 HTTP 桩回填、超时和部分用量。R1 至 R4 对应条件更新、来源继承与冻结、工具正文去重和完整配额。当前对应回归用例通过。回归范围限于测试输入，跨进程并发及真实服务行为还需单独核实。

本轮额外把开发题第二条评分证据指向验证论文 lats，保留开发论文 selfrag 作为目标。原校验只检查目标列表。现在传入 paper_split 时逐项核实评分证据的 paper_id，校验和冻结都拒绝越界证据。裸数组需要显式传入论文划分才能启用该检查。摘录与块正文另用上方脚本核实。[校验代码](../myagent/evaluation/agent_eval.py#L541) · [回归测试](../tests/evaluation/test_agent_eval.py)

下一步逐题记录裁决，另版发布复核结果。Memory 的 6 对历史与 4 道控制仍按[M1 方案](记忆更新实验方案.md)单独复核。
