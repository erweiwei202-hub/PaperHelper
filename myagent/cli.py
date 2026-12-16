from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path
from typing import Sequence

from myagent.search import DEFAULT_CORPUS_DIR, format_hits, search_papers


def _positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise ArgumentTypeError("必须大于 0")
    return number


def _non_negative_integer(value: str) -> int:
    number = int(value)
    if number < 0:
        raise ArgumentTypeError("不能小于 0")
    return number


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="python -m myagent")
    commands = parser.add_subparsers(dest="command", required=True)

    search_command = commands.add_parser("search", help="在两篇演示论文中检索短语")
    search_command.add_argument("query", help="要检索的英文短语")
    search_command.add_argument(
        "--limit",
        type=_positive_integer,
        default=10,
        help="最多返回多少条命中句（默认 10）",
    )
    search_command.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help="论文 TXT 所在目录",
    )
    search_command.add_argument(
        "--context",
        type=_non_negative_integer,
        default=3,
        help="命中句前后各展示多少行原文（默认 3，0 表示只显示命中句）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "search":
        return _run_search(args, parser)
    parser.error(f"未知命令：{args.command}")
    return 2


def _run_search(args: Namespace, parser: ArgumentParser) -> int:
    try:
        hits = search_papers(
            args.query,
            corpus_dir=args.corpus_dir,
            limit=args.limit,
            context_lines=args.context,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(format_hits(args.query, hits))
    return 0
