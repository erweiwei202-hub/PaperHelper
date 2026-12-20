# Issue tracker: Local Markdown

本仓库的 issue 和规格文档保存在 `.scratch/` 中。

## 约定

- 每个功能使用一个目录：`.scratch/<feature-slug>/`
- 规格文档：`.scratch/<feature-slug>/spec.md`
- 每个实现 ticket 单独一个文件：`.scratch/<feature-slug>/issues/<NN>-<slug>.md`，编号从 `01` 开始，不合并成一个 tickets 文件
- 每个 ticket 顶部用 `Status:` 记录状态，取值沿用 `triage-labels.md` 中的角色字符串
- 评论和讨论记录追加到文件末尾的 `## Comments` 标题下

## 当技能要求“发布到 issue tracker”

在 `.scratch/<feature-slug>/` 下新建文件；目录不存在时先创建。

## 当技能要求“读取相关 ticket”

直接读取引用路径对应的 Markdown 文件。用户通常会提供文件路径或编号。

## Wayfinding 操作

供 `/wayfinder` 使用。**map** 是一个文件，每个**子 ticket** 是一个独立文件。

- **Map**：`.scratch/<effort>/map.md`，正文记录 Notes / Decisions-so-far / Fog。
- **子 ticket**：`.scratch/<effort>/issues/NN-<slug>.md`，按 `01` 起编号。正文写要回答的问题，顶部用 `Type:` 记录类型（`research` / `prototype` / `grilling` / `task`），用 `Status:` 记录 `claimed` / `resolved`。
- **阻塞**：在文件顶部附近写 `Blocked by: NN, NN`。所有被引用的 ticket 都变为 `resolved` 后，该 ticket 才解除阻塞。
- **Frontier**：按编号扫描 `.scratch/<effort>/issues/` 中未关闭、未被阻塞且未被认领的文件，编号最小者优先。
- **认领**：先把 `Status:` 改为 `claimed` 并保存，再开始工作。
- **解决**：在 `## Answer` 标题下追加答案，将 `Status:` 改为 `resolved`，然后在 `map.md` 的 `## Decisions so far` 标题下追加一条上下文指针（要点和链接）。
