from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path
from typing import Sequence

from myagent.corpus import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_PDF_DIR,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    display_path,
    split_paper_ids,
    verify_corpus,
    write_json,
)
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

    corpus_command = commands.add_parser(
        "corpus",
        help="校验论文语料并生成开发/验证划分",
    )
    corpus_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据 JSONL 路径",
    )
    corpus_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    corpus_command.add_argument(
        "--pdf-dir",
        type=Path,
        default=DEFAULT_PDF_DIR,
        help="论文 PDF 目录",
    )
    corpus_command.add_argument(
        "--manifest-out",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="论文清单输出路径",
    )
    corpus_command.add_argument(
        "--split-out",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="开发/验证划分输出路径",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "search":
        return _run_search(args, parser)
    if args.command == "corpus":
        return _run_corpus(args, parser)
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


def _run_corpus(args: Namespace, parser: ArgumentParser) -> int:
    try:
        manifest = verify_corpus(args.metadata, args.text_dir, args.pdf_dir)
        paper_ids = [str(paper["paper_id"]) for paper in manifest["papers"]]
        split = split_paper_ids(paper_ids)
        write_json(args.manifest_out, manifest)
        write_json(args.split_out, split)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(f"语料校验通过：{len(manifest['papers'])} 篇论文")
    print(f"清单已写入：{display_path(args.manifest_out)}")
    print(f"划分已写入：{display_path(args.split_out)}（seed={split['seed']}）")
    print(f"开发集（{len(split['dev'])} 篇）：{', '.join(split['dev'])}")
    print(f"验证集（{len(split['val'])} 篇）：{', '.join(split['val'])}")
    return 0
