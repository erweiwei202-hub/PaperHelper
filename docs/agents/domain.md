# 领域文档

工程类 skill 在探索本仓库代码时应如何使用领域文档。

## 探索前先读

- 根目录 **`GLOSSARY.md`**，或
- 根目录 **`GLOSSARY-MAP.md`**（若存在）：它指向每个上下文各自的 `GLOSSARY.md`，读与当前主题相关的那些。
- **`docs/adr/`**：读涉及你要改动区域的 ADR。多上下文仓库还要检查 `src/<context>/docs/adr/` 里的上下文级决策。

如果这些文件不存在，**静默跳过**。不要提示缺失，也不要主动建议创建。它们由 `/domain-modeling` skill（经 `/grill-with-docs` 和 `/improve-codebase-architecture` 到达）在术语或决策真正确定时按需创建。

## 文件结构

单上下文仓库（大多数仓库）：

```
/
├── GLOSSARY.md
├── docs/adr/
│   ├── 0001-event-sourced-orders.md
│   └── 0002-postgres-for-write-model.md
└── src/
```

多上下文仓库（根目录存在 `GLOSSARY-MAP.md`）：

```
/
├── GLOSSARY-MAP.md
├── docs/adr/                          ← 系统级决策
└── src/
    ├── ordering/
    │   ├── GLOSSARY.md
    │   └── docs/adr/                  ← 上下文级决策
    └── billing/
        ├── GLOSSARY.md
        └── docs/adr/
```

## 使用 glossary 的词汇

当你的输出提到领域概念（issue 标题、重构提案、假设、测试名）时，使用 `GLOSSARY.md` 中定义的术语。不要漂移到 glossary 明确避免的同义词。

如果你需要的概念还不在 glossary 里，这是一个信号：要么你在发明项目里没有的语言（重新考虑），要么确实有缺口（记下来给 `/domain-modeling`）。

## 指出 ADR 冲突

如果你的输出与现有 ADR 矛盾，显式指出来，不要悄悄覆盖：

> _与 ADR-0007（event-sourced orders）矛盾，但值得重新讨论，因为……_
