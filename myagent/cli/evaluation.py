"""题库与证据评测命令。"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any

from myagent.corpus.loader import DEFAULT_TEXT_DIR, write_json
from myagent.evaluation.question_bank import (
    QuestionBankError,
    freeze_split,
    load_split_questions,
    validate_split,
)


def register_parsers(commands: Any, positive_integer: Any) -> None:
    questions = commands.add_parser("questions", help="校验、查看和冻结检索评测题库")
    actions = questions.add_subparsers(dest="questions_action", required=True)

    validate = actions.add_parser("validate", help="校验题量、分布、原文和块映射")
    validate.add_argument("--split", choices=("dev", "val"), required=True)
    validate.add_argument(
        "--question-root", type=Path, default=Path("data/retrieval")
    )
    validate.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    validate.add_argument("--report-out", type=Path, default=None)

    freeze = actions.add_parser("freeze", help="冻结通过校验的题库划分")
    freeze.add_argument("--split", choices=("dev", "val"), required=True)
    freeze.add_argument("--version", required=True)
    freeze.add_argument(
        "--question-root", type=Path, default=Path("data/retrieval")
    )
    freeze.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    freeze.add_argument(
        "--frozen-root", type=Path, default=Path("data/retrieval/frozen")
    )
    freeze.add_argument(
        "--report-root", type=Path, default=Path("data/retrieval/reports")
    )
    freeze.add_argument("--report-out", type=Path, default=None)

    listing = actions.add_parser("list", help="列出指定划分的题号与查询")
    listing.add_argument("--split", choices=("dev", "val"), required=True)
    listing.add_argument(
        "--question-root", type=Path, default=Path("data/retrieval")
    )
    listing.add_argument("--limit", type=positive_integer, default=10)


def run(args: Namespace, parser: ArgumentParser) -> int:
    try:
        if args.questions_action == "list":
            questions = load_split_questions(
                args.split, question_root=args.question_root
            )
            print(f"{args.split} 共 {len(questions)} 题")
            for question in questions[: args.limit]:
                print(
                    f"{question['id']} [{question['type']}] "
                    f"{question['question']}"
                )
            return 0
        if args.questions_action == "validate":
            report = validate_split(
                args.split,
                question_root=args.question_root,
                text_dir=args.text_dir,
            )
            if args.report_out is not None:
                write_json(args.report_out, report)
            print(
                f"{args.split.upper()}：{report['question_count']} 题，"
                f"六类各 10 题，隐含线索 {report['hint_counts']['implicit']} 题，"
                "原文与块映射全部通过"
            )
            return 0
        if args.questions_action == "freeze":
            manifest = freeze_split(
                args.split,
                version=args.version,
                question_root=args.question_root,
                frozen_root=args.frozen_root,
                report_root=args.report_root,
                text_dir=args.text_dir,
            )
            if args.report_out is not None:
                report = validate_split(
                    args.split,
                    question_root=args.question_root,
                    text_dir=args.text_dir,
                )
                write_json(
                    args.report_out,
                    {**report, "bank_version": args.version, "status": "frozen"},
                )
            print(
                f"已冻结 {manifest['bank_version']}/{manifest['split']}："
                f"{manifest['question_count']} 题，"
                f"sha256={manifest['frozen_sha256']}"
            )
            return 0
    except (QuestionBankError, OSError, ValueError) as error:
        parser.error(str(error))
    parser.error(f"未知题库操作：{args.questions_action}")
    return 2
