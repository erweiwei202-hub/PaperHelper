"""语料加载、分块与文本块存储。"""

from __future__ import annotations

from . import loader as _loader


def __getattr__(name: str) -> object:
    return getattr(_loader, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_loader)))
