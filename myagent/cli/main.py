"""命令行组合入口。

命令解析和执行按领域放在同包子模块中；尚未迁出的研究工作台命令暂由
`research` 提供，已有测试和私有入口通过本模块继续访问。
"""

from __future__ import annotations

from . import research as _research


def build_parser():
    return _research.build_parser()


def main(*args, **kwargs):
    return _research.main(*args, **kwargs)


def __getattr__(name: str) -> object:
    return getattr(_research, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_research)))
