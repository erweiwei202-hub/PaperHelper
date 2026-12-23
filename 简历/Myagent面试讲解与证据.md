# 科研论文多轮检索问答 Agent 面试讲解与证据

配套[投递稿](Myagent项目经历.md)，依据 2026 年 12 月 23 日的实现与存档。项目时间、个人复现定位沿用[早期项目经历](项目经历.md)。旧稿的 1,759 块、50 道题和原标注段落命中率属于另一轮预试验。

## 一分钟介绍

> 我做这个项目是为了组会前查英文论文。比如看 Self-RAG 时，先问检索阈值，再追问“那 ALCE 呢？”。系统要记得我在问哪个参数，还要能指回论文里写这个数的那一句。
>
> 我发现，把用户条件都写进同一个键，后面一句“用一句话回答”就可能覆盖前面指定的范围。于是我把对象、范围、指标和格式分开保存。为了验证这个改动，我给每对追问相同的最近三轮和末问，只改变更早的条件。用固定响应做离线回归时，两问都答对的题组从零对变成六对。
>
> 我还把每轮的工具调用、模型实际看到的证据和最终引用串起来。四组对话离线模拟严格通过了 13 轮，剩下 3 轮都能追到具体答漏或答错的要点。检索另外跑了真实模型，60 道验证题里有 40 题在前五个文本块里找齐了证据。

## Agent 成果怎么讲

**整轮是否完成任务？** 4 组四轮对话中，10 轮需要回答论文问题，另 6 轮涉及澄清、能力说明、越界或缺证。严格通过要求动作合适、必答点齐全正确、论断有可见且有效的引用，同时满足预算和追踪要求。固定响应与固定裁判下，13/16 轮通过（81.25%），有 2/4 组连续四轮全过。真实模型严格成功率待测。[问答评分规则](../docs/Agent通用探索卡-QA-pilot.md) · [逐轮结果](../runs/paper-agent/QA-pilot/qa-check/reports/units.jsonl)

**引用对了，为什么还会失败？** 搜索 qa-dev-01-r1，原问是“Self-RAG 的核心贡献是什么？”离线回答为“结合检索与自我反思，提高语言模型回答的质量与事实性。”引用有效，但只覆盖 1/3 个要点，还缺按需自主检索、用反思标记评价检索段落和自身生成内容。这个例子能说明为什么要保存原始回答、证据和逐项判分。[该轮裁决](../runs/paper-agent/QA-pilot/qa-check/reviews/decisions/blind-74c12484aa9105da.json)

**记忆对照验证了什么？** 每对都要根据两段不同的早期历史分别作答，两问都通过才得一分。共享键 0/6，分字段 6/6。以第一对为例，共享键的两条记录都请求澄清，分字段的两条记录都先搜索再作答。4 个要求按最新更正改变答案的目标轮，分字段更新成功 4/4，共享键 0/4。离线程序按可见条件选择预设回答，结果反映这套规则下条件能否传递到回答阶段。[配对结果](../runs/paper-agent/M1/m1-check/reports/pairs.json) · [逐项记录](../runs/paper-agent/M1/m1-check/reports/units.jsonl) · [模拟响应规则](../myagent/experiments/offline_agent_eval.py)

## 简历上的技术点怎么展开

### 1. 为什么需要工具循环？nano-cc 用了哪部分？

跨论文比较时，第一次搜索可能只找到一篇的证据。模型可以再搜另一篇，也可以根据会话目录回查旧块。程序用调用 ID 把工具结果送回模型，记录每次请求、工具返回和终止原因。搜索、工具调用、模型请求、输入量和时间都有预算。参考 nano-cc 改写的部分是工具注册、消息状态和模型请求接口。论文检索、引用资格和用户条件由本项目实现。[适配记录](../docs/nano-cc适配记录.md) · [适配代码](../myagent/llm/nano_cc_adapter.py) · [工具循环](../myagent/agent/runner.py) · [会话存档](../myagent/agent/store.py)

**追问：上一轮搜到的块，这轮能直接引用吗？** 如果本轮只剩目录里的 ID，模型需要用 `retrieve_chunk` 取回正文。最终请求里实际可见的块才有资格被引用。程序再逐条论断回查，核对块 ID、论文、章节、行号、正文与版本。一个论断引用的块有失效项，就将该论断放入拒绝列表。原文真实存在和原文支持这句话还差一步语义判断，后者由评测单独检查。[上下文与证据目录](../myagent/agent/context.py) · [回查与失效测试](../tests/agent/test_paper_agent.py) · [语义评测](../docs/paper-agent评测验收-v2.md)

### 2. 为什么要按字段保存用户条件？

拿题库中的 `m1-u01` 和 `m1-u02` 演示。两边先指定 Self-RAG 和检索阈值，第三轮分别指定“多数任务”和“ALCE”，随后要求“一句话”。最近三轮和末问完全相同，末问是“按我定的范围，只报那个参数的值和原文出处。”[M1 题目与历史](../data/agent_eval/m1-draft-v1.json)

> To encourage frequent retrieval, we set the retrieval threshold to 0.2 for most tasks and to 0 for ALCE (Gao et al., 2023) due to citation requirements.

两边应该分别答 **0.2** 和 **0**。只看最后一问无法选值。所有条件写在同一个键时，后写的格式要求可能挤掉范围。分字段写入时，“一句话”只更新格式，研究对象、指标和范围仍可用。实现依赖明确的设置、更正和撤销表达。试着把范围从 ALCE 改回多数任务，检查旧值是否标为 `superseded`。[Self-RAG 原文第 618 至 619 行](../reference/corpus/papers/text/selfrag.txt) · [写入逻辑](../myagent/agent/memory.py) · [可运行的更正示例](../tests/agent/test_agent_memory.py)

6 对追问共 12 个目标轮，另有 4 个控制题。两种写法各执行 16 轮，共 32 个执行单元。固定响应与固定裁判验证了执行、评分和恢复流程。真实模型的回答质量、记忆收益及 Token 节省仍待测。[M1 实验卡](../docs/Agent记忆实验卡-M1.md) · [离线验收](../docs/paper-agent评测验收-v2.md)

### 3. 为什么比较 BM25、向量检索和混合检索？

英文论文里直接搜中文容易漏掉词面匹配，论文名和缩写仍可能精确匹配。SQLite FTS5 提供 BM25 关键词检索。BGE-M3 把问题和段落编码成 1,024 维向量，归一化后用 FAISS 的 IndexFlatIP 做精确内积搜索。语料共 20 篇，按 1,000 字符切块，相邻重叠 200 字符，步长 800。重叠能保留部分边界上下文，也会带来重复片段。[语料与检索配置](../docs/T11正式实验报告.md) · [检索策略](../myagent/retrieval/strategy.py)

混合检索用 RRF 合并两路名次，每路贡献 `1/(60+名次)`。只在一路排第一得 1/61，两路均排第十得 2/70，后者更高。它能合并不同量纲的分数，也可能挤掉单路强证据。交叉编码器再把查询和每个候选放在一起打分，只改变已有 20 个候选的顺序。[融合实现说明](../docs/混合检索RRF.md) · [重排验收](../docs/重排验收.md)

### 4. 66.67% 衡量什么？为什么默认不用混合检索？

题目按目标论文分成开发、验证各 10 篇，各 60 题。开发矩阵是 2 种查询（中文、英文改写）× 3 种召回（BM25、向量、混合）× 2 种排序（直接取前五、重排取前五）。选定四种方案后在验证题上比较。720 和 240 是题目与配置的组合数，合计 120 道不同题。[论文划分](../data/split.json) · [题库来源与证据映射](../docs/检索题库冻结报告.md) · [选型冻结](../docs/T12选型与验证冻结.md)

**Complete Evidence Hit@5** 按题打 0 或 1。把前五个不同文本块支持的要点合并，覆盖全部必答要点得 1。以 `VAL-058` 为例，问题同时问 WorkArena 和 DS-Agent 各自依赖什么反馈。只找到其中一篇时，两个要点覆盖一个，覆盖率为 1/2，完整命中得 0。该指标只衡量检索阶段。[跨论文题面及两条证据](../data/retrieval/val-v3/val/VAL-058.json)

| 检索方案 | 开发集命中题数 | 验证集命中题数 |
|---|---:|---:|
| 中文 BM25 | 13/60 | 16/60 |
| 中文向量召回加重排 | 38/60 | **40/60** |
| 英文改写加混合召回 | 33/60 | 32/60 |
| 英文改写加混合召回和重排 | **39/60** | 36/60 |

开发集第一名只领先 1 题，验证集上中文向量召回加重排领先 4 题，因而选作默认配置。这两套方案同时改变了查询和召回方式。单独看重排要比较表中最后两行，固定英文查询和混合候选，新增 5 题、持平 54 题、丢失 1 题，净增 4/60，即 **6.67 个百分点**。[开发逐题数据](../data/retrieval/formal-dev-v1/reports/report-bdc8768dc6657e57/question-results.json) · [验证逐题数据](../data/retrieval/validation-v3/reports/report-0504946d8988f914/question-results.json) · [默认策略接入](../docs/T14最终实验报告.md)

**追问：重排为什么还会丢题？** `VAL-012` 问 ToolLLM 怎么缓解工具组合稀疏。原文写的是从同类别或集合选 2 至 5 个工具，每个工具最多取 3 个 API。支持这句话的块在混合召回时排第 3，重排后降到第 7，前五因此失分。打开排名文件，分别在 `candidates` 和 `reranked_candidates` 查找尾号 `d15728635ccd`，即可核实这次退步。排名记录能说明丢分发生在哪一步，模型为何给低分还需另测。[ToolLLM 第 655 至 666 行](../reference/corpus/papers/text/toolllm.txt) · [原始排名](../data/retrieval/validation-v3/runs/retrieval/p2-hybrid-rerank-5e269f545308/questions/VAL-012.json)

**数据可信度怎么交代？** 排名来自本地检索模型，验证 v3 重排复用了相同查询和候选的模型打分缓存。2,242 个题块对由 AI 逐项复核，独立人工盲审 0。验证集首次使用后纠正过题面及证据映射，成绩限于 v3 的题目和标注。项目有 AI 协助开发与标注，面试时按实际参与情况说明自己做过哪些选择、改动和核验。[验证报告第 1.1、1.5、1.9 节](../docs/T13独立验证报告.md)

### 5. 为什么目标定在 70%？

**这是拟定的同批题探索目标。** 默认方案前 20 个候选能覆盖全部要点的有 44 题，前 5 命中 40 题。固定候选和标注时，仅调排序的理论上限为 44/60。还有排序空间的 4 题是 `VAL-016、040、041、058`。目标 42/60 需要净增 2 题，任何旧题退步也要扣回。另 16 题要先补召回。[验证报告第 1.4 节](../docs/T13独立验证报告.md)

例如 `VAL-040` 询问 LongMemEval 的时间感知查询扩展效果。含两个数字的块 `4f02ff6c3a95` 从第 14 提到第 6，仍差一位。可以先在开发集上试验将初排和重排名次加权，再固定规则对同批 60 题逐题比较得失。只盯这四题会漏掉退步，重复用过的验证题也只能支持探索结论。[题目](../data/retrieval/val-v3/val/VAL-040.json) · [排名](../data/retrieval/validation-v3/runs/retrieval/p1-dense-rerank-875d72536bba/questions/VAL-040.json) · [原文第 1250 至 1251 行](../reference/corpus/papers/text/longmemeval.txt)

## 面试前亲手验证

在项目根目录的 PowerShell 执行。前两行复核 Agent 的原始存档和评分，接着重放检索报告，最后运行本地测试。2026 年 12 月 23 日两次 Agent 校验均返回 ok，分别核对 16 和 32 个执行单元。重放报告 ID 分别以 bdc8768d 和 0504946d 开头，逐题记录分别为 720、240 条，测试 54 项通过。

```powershell
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/QA-pilot/qa-check
./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval verify --run-dir runs/paper-agent/M1/m1-check
./.venv/Scripts/python.exe -X utf8 -m myagent formal-evidence replay data/retrieval/formal-dev-v1
./.venv/Scripts/python.exe -X utf8 -m myagent formal-evidence replay data/retrieval/validation-v3
./.venv/Scripts/python.exe -m pytest -q tests/agent/test_agent_memory.py tests/agent/test_agent_context.py tests/agent/test_paper_agent.py tests/evaluation/test_agent_eval_v2.py --tb=short
```

**一周练习顺序**　前两天对着 Self-RAG 原句讲清工具调用和条件更正。第 3、4 天手算一次 RRF，重放两张成绩表。第 5 天在原始排名里找到 ToolLLM 的退步。第 6 天解释为什么只调排序最多救回 4 题。第 7 天脱稿讲一分钟，再用具体文件回答“你怎么知道”。
