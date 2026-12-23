"""命令行参数共享校验。"""

from __future__ import annotations

from argparse import ArgumentTypeError


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise ArgumentTypeError("必须是整数") from error
    if number < 1:
        raise ArgumentTypeError("必须大于 0")
    return number


def non_negative_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise ArgumentTypeError("必须是整数") from error
    if number < 0:
        raise ArgumentTypeError("不能小于 0")
    return number
