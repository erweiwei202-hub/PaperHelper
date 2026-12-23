"""命令行入口兼容层。"""

from __future__ import annotations

from . import main as _main


def __getattr__(name: str) -> object:
    return getattr(_main, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_main)))


main = _main.main
