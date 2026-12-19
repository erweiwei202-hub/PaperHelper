import hashlib
import sqlite3
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path
from typing import Any, Sequence

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    build_bm25_index,
    format_bm25_results,
    search_bm25,
)
from myagent.chat import (
    chat,
    format_chat_error,
    format_chat_result,
)
from myagent.cli.interactive import run_interactive_chat
from myagent.chat.client import (
    ModelConfigurationError,
    OpenAICompatibleClient,
    load_model_config,
)
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    build_chunk_store,
    check_chunk_store,
    lookup_chunk,
)
from myagent.corpus.chunk_compare import (
    DEFAULT_FACTS_PATH,
    DEFAULT_REPORT_PATH,
    run_chunk_comparison,
)
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH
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
from myagent.evaluation.retrieval import (
    DEFAULT_RUN_ROOT,
    Bm25Retriever,
    format_retrieval_summary,
    resolve_default_questions_path,
    run_retrieval_evaluation,
)
from myagent.evaluation.toy_metrics import (
    DEFAULT_TOY_METRICS_PATH,
    build_toy_metrics_report,
    format_toy_metrics_report,
)
from myagent.retrieval.phrase import (
    DEFAULT_CORPUS_DIR,
    format_hits,
    search_phrase,
)
from myagent.evaluation.toy_bm25 import (
    DEFAULT_TOY_REPORT_PATH,
    build_toy_bm25_report,
)
from myagent.evaluation.datasets.r import (
    DEFAULT_OLD_CHUNKS_PATH,
    DEFAULT_R_CANDIDATE_PATH,
    DEFAULT_R_FREEZE_REPORT_PATH,
    DEFAULT_R_FROZEN_PATH,
    DEFAULT_R_HANDWRITTEN_PATH,
    DEFAULT_R_HUMAN_REVIEWS_PATH,
    DEFAULT_R_KEYWORD_PROPOSALS_PATH,
    DEFAULT_R_MAPPING_REPORT_PATH,
    DEFAULT_R_SOURCE_PATH,
    DEFAULT_R100_QUERIES_PATH,
    DEFAULT_T09_REFERENCE_REVISIONS_PATH,
    DEFAULT_T09_SIMULATION_DIR,
    KEYWORDS_REVIEW_STATUS,
    QUOTA_PER_PAPER,
    RValidationError,
    SIMULATED_WRITER_AGENT,
    map_r_dataset,
    validate_r_dataset,
)
from myagent.evaluation.datasets.r import freeze_r_dataset
from myagent.retrieval import PaperRetriever
from myagent.chat.session import (
    DEFAULT_SESSION_DIR,
    SessionInputError,
    SessionStore,
    SessionStoreError,
    normalize_session_id,
)
from myagent.chat.trace import (
    DEFAULT_TRACE_DIR,
    TraceStore,
    TraceStoreError,
)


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
        "--mode",
        choices=("phrase", "bm25"),
        default="phrase",
        help="检索模式：phrase（默认，D01 短语匹配）或 bm25（SQLite FTS5 BM25）",
    )
    search_command.add_argument(
        "--limit",
        type=_positive_integer,
        default=None,
        help="最多返回多少条命中（默认：phrase 10，bm25 5）",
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
    search_command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BM25_CONFIG_PATH,
        help="BM25 配置文件路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_BM25_INDEX_PATH,
        help="BM25 SQLite 索引路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--index-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单 manifest.json 路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--chunk-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块配置路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据路径（仅 --mode bm25）",
    )
    search_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录（仅 --mode bm25）",
    )

    index_command = commands.add_parser(
        "index",
        help="构建检索索引（当前支持 --method bm25）",
    )
    index_command.add_argument(
        "--method",
        choices=("bm25",),
        required=True,
        help="索引方法（当前支持 bm25）",
    )
    index_command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BM25_CONFIG_PATH,
        help="BM25 配置文件路径",
    )
    index_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径",
    )
    index_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单 manifest.json 路径",
    )
    index_command.add_argument(
        "--chunk-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块配置路径",
    )
    index_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据路径",
    )
    index_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    index_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_BM25_INDEX_PATH,
        help="BM25 SQLite 索引输出路径",
    )
    index_command.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单输出路径",
    )

    toy_command = commands.add_parser(
        "bm25-toy",
        help="运行六文档 BM25 手算并输出加长文档前后的排名变化",
    )
    toy_command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BM25_CONFIG_PATH,
        help="BM25 配置文件路径",
    )
    toy_command.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_TOY_REPORT_PATH,
        help="玩具手算报告输出路径",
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

    compare_command = commands.add_parser(
        "chunk-compare",
        help="比较段落拼接与滑窗分块并生成事实完整度对照报告",
    )
    compare_command.add_argument(
        "--facts",
        type=Path,
        default=DEFAULT_FACTS_PATH,
        help="五个候选事实 JSON 路径",
    )
    compare_command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块策略配置 JSON 路径",
    )
    compare_command.add_argument(
        "--split",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="开发/验证划分 JSON 路径",
    )
    compare_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    compare_command.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="对照报告输出路径",
    )

    chunks_command = commands.add_parser(
        "chunks",
        help="构建、校验和按块 ID 回查带原始位置的论文块库",
    )
    chunks_actions = chunks_command.add_subparsers(
        dest="chunks_action", required=True
    )
    chunks_build = chunks_actions.add_parser(
        "build", help="按分块配置构建 20 篇论文块库"
    )
    _add_chunk_store_arguments(chunks_build)
    chunks_check = chunks_actions.add_parser(
        "check", help="校验块库完整性、指纹与过期状态"
    )
    _add_chunk_store_arguments(chunks_check)
    chunks_get = chunks_actions.add_parser(
        "get", help="按稳定块 ID 回查正文和原始 TXT 行"
    )
    chunks_get.add_argument("chunk_id", help="要回查的稳定块 ID")
    chunks_get.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径",
    )
    chunks_get.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单 manifest.json 路径",
    )

    eval_command = commands.add_parser(
        "eval",
        help="运行检索评测或输出玩具指标手算核对",
    )
    eval_actions = eval_command.add_subparsers(
        dest="eval_action", required=True
    )
    eval_retrieval = eval_actions.add_parser(
        "retrieval",
        help="按题运行 A/B 查询，保存预测后再评分汇总，支持续跑",
    )
    eval_retrieval.add_argument(
        "--split",
        choices=("dev", "val"),
        default="dev",
        help="评测划分（默认 dev）",
    )
    eval_retrieval.add_argument(
        "--methods",
        default="bm25",
        help="逗号分隔的检索方法（当前支持 bm25）",
    )
    eval_retrieval.add_argument(
        "--groups",
        default="A,B",
        help="逗号分隔的查询组（A 中文原问；B 追加固定英文关键词）",
    )
    eval_retrieval.add_argument(
        "--questions",
        type=Path,
        default=None,
        help=(
            "题库 JSONL 路径（默认优先 data/R100.jsonl，"
            "其次 data/R.jsonl；可用小样例覆盖）"
        ),
    )
    eval_retrieval.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="可选：冻结的 A/B 查询 JSONL（按题号与题库合并）",
    )
    eval_retrieval.add_argument(
        "--split-file",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="论文划分 JSON 路径（题目缺少 split 时用于推断）",
    )
    pilot_selection = eval_retrieval.add_mutually_exclusive_group()
    pilot_selection.add_argument(
        "--limit",
        type=int,
        default=None,
        help="试跑：仅评测排序后的前 N 道当前划分题",
    )
    pilot_selection.add_argument(
        "--question-ids",
        default=None,
        help="逗号分隔的题号子集（仅允许当前划分内的题，用于试跑或定向重跑）",
    )
    eval_retrieval.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="运行输出目录（默认 runs/retrieval-<split>）",
    )
    eval_retrieval.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BM25_CONFIG_PATH,
        help="BM25 配置文件路径",
    )
    eval_retrieval.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_BM25_INDEX_PATH,
        help="BM25 SQLite 索引路径",
    )
    eval_retrieval.add_argument(
        "--index-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单路径",
    )
    eval_retrieval.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径",
    )
    eval_retrieval.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单 manifest.json 路径",
    )
    eval_retrieval.add_argument(
        "--chunk-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块配置路径",
    )
    eval_retrieval.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据路径",
    )
    eval_retrieval.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    eval_toy = eval_actions.add_parser(
        "retrieval-toy",
        help="计算五组玩具排名并输出 Hit@5、Recall@5、nDCG@5 报告",
    )
    eval_toy.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_TOY_METRICS_PATH,
        help="玩具指标报告输出路径",
    )

    map_command = commands.add_parser(
        "map",
        help="把参考题库的证据映射到当前块库（当前支持 R）",
    )
    map_command.add_argument(
        "dataset",
        choices=("R",),
        help="要映射的数据集（当前支持 R）",
    )
    map_command.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_R_SOURCE_PATH,
        help="参考 R 草稿 JSONL 路径",
    )
    map_command.add_argument(
        "--old-chunks",
        type=Path,
        default=DEFAULT_OLD_CHUNKS_PATH,
        help="旧块库 JSONL 路径（保留旧证据 ID 供追溯）",
    )
    map_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="当前块文件 chunks.jsonl 路径",
    )
    map_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="当前块库清单 manifest.json 路径",
    )
    map_command.add_argument(
        "--split",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="固定开发/验证论文划分 JSON 路径",
    )
    map_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据 JSONL 路径",
    )
    map_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    map_command.add_argument(
        "--keywords",
        type=Path,
        default=DEFAULT_R_KEYWORD_PROPOSALS_PATH,
        help="自动英文关键词提案 JSON 路径（待学习者复核）",
    )
    map_command.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_R_CANDIDATE_PATH,
        help="候选 R 数据集输出路径",
    )
    map_command.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_R_MAPPING_REPORT_PATH,
        help="证据映射报告输出路径",
    )

    freeze_command = commands.add_parser(
        "freeze",
        help="应用复核修订、歧义裁决与手写题并冻结 R100（当前支持 R）",
    )
    freeze_command.add_argument(
        "dataset",
        choices=("R",),
        help="要冻结的数据集（当前支持 R）",
    )
    freeze_command.add_argument(
        "--candidate",
        type=Path,
        default=DEFAULT_R_CANDIDATE_PATH,
        help="T08 候选 R 题库 JSONL 路径",
    )
    freeze_command.add_argument(
        "--simulation-dir",
        type=Path,
        default=DEFAULT_T09_SIMULATION_DIR,
        help="T09 模拟复核与手写草稿目录",
    )
    freeze_command.add_argument(
        "--handwritten",
        type=Path,
        default=DEFAULT_R_HANDWRITTEN_PATH,
        help="真实学习者手写题 JSONL 路径",
    )
    freeze_command.add_argument(
        "--human-reviews",
        type=Path,
        default=DEFAULT_R_HUMAN_REVIEWS_PATH,
        help="真实学习者复核记录 JSONL 路径",
    )
    freeze_command.add_argument(
        "--reference-revisions",
        type=Path,
        default=DEFAULT_T09_REFERENCE_REVISIONS_PATH,
        help="参考题修订记录 JSON 路径",
    )
    freeze_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="当前块文件 chunks.jsonl 路径",
    )
    freeze_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="当前块库清单 manifest.json 路径",
    )
    freeze_command.add_argument(
        "--bm25-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单 JSON 路径",
    )
    freeze_command.add_argument(
        "--bm25-index",
        type=Path,
        default=DEFAULT_BM25_INDEX_PATH,
        help="BM25 SQLite 索引路径",
    )
    freeze_command.add_argument(
        "--split",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="固定开发/验证论文划分 JSON 路径",
    )
    freeze_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据 JSONL 路径",
    )
    freeze_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    freeze_command.add_argument(
        "--old-chunks",
        type=Path,
        default=DEFAULT_OLD_CHUNKS_PATH,
        help="旧块库 JSONL 路径（保留旧证据 ID 供追溯）",
    )
    freeze_command.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_R_FROZEN_PATH,
        help="冻结 R100 数据集输出路径",
    )
    freeze_command.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_R100_QUERIES_PATH,
        help="冻结 R100 查询文件输出路径",
    )
    freeze_command.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_R_FREEZE_REPORT_PATH,
        help="冻结报告输出路径",
    )

    validate_command = commands.add_parser(
        "validate",
        help="校验评测数据集（当前支持 R）",
    )
    validate_command.add_argument(
        "dataset",
        choices=("R",),
        help="要校验的数据集（当前支持 R）",
    )
    validate_command.add_argument(
        "--stage",
        choices=("auto", "candidate", "frozen"),
        default="auto",
        help="校验阶段：auto 自动识别，candidate 为 T08 候选，frozen 为 T09 冻结 R100",
    )
    validate_command.add_argument(
        "--dataset",
        dest="dataset_path",
        type=Path,
        default=None,
        help="待校验的数据 JSONL 路径；默认按阶段读取 data/R100.jsonl 或 data/R.jsonl",
    )
    validate_command.add_argument(
        "--old-chunks",
        type=Path,
        default=DEFAULT_OLD_CHUNKS_PATH,
        help="旧块库 JSONL 路径",
    )
    validate_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="当前块文件 chunks.jsonl 路径",
    )
    validate_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="当前块库清单 manifest.json 路径",
    )
    validate_command.add_argument(
        "--split",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="固定开发/验证论文划分 JSON 路径",
    )
    validate_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据 JSONL 路径",
    )
    validate_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    validate_command.add_argument(
        "--report",
        type=Path,
        default=None,
        help="校验报告输出路径；默认按阶段写入 t09_r100 或 t08_r 校验报告",
    )

    chat_command = commands.add_parser(
        "chat",
        help=(
            "运行论文问答（NLU → Retrieve → Generate）："
            "指定 --message 为单条模式，省略则进入交互模式"
        ),
    )
    chat_command.add_argument(
        "--message",
        default=None,
        help="本轮用户消息；省略时进入可输入 /corpus、/trace、/new、/exit 的交互模式",
    )
    chat_command.add_argument(
        "--session",
        default=None,
        help="会话 ID：不存在时创建空会话，存在时恢复该会话历史",
    )
    chat_command.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="会话存档目录（默认 runs/sessions，已被 .gitignore 忽略）",
    )
    chat_command.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="轮次追踪 JSONL 目录（默认 runs/traces，已被 .gitignore 忽略）",
    )
    return parser


def _add_chunk_store_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据 JSONL 路径",
    )
    parser.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块策略配置 JSON 路径",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件输出/校验路径",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单输出/校验路径",
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    model: Any = None,
    retriever: Any = None,
    session_store: SessionStore | None = None,
    session_dir: Path | str | None = None,
    trace_store: TraceStore | None = None,
    trace_dir: Path | str | None = None,
    input_stream: Any = None,
    output_stream: Any = None,
    error_stream: Any = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "chat":
        return _run_chat(
            args,
            parser,
            model=model,
            retriever=retriever,
            session_store=session_store,
            session_dir=session_dir,
            trace_store=trace_store,
            trace_dir=trace_dir,
            input_stream=input_stream,
            output_stream=output_stream,
            error_stream=error_stream,
        )
    if args.command == "search":
        return _run_search(args, parser)
    if args.command == "index":
        return _run_index(args, parser)
    if args.command == "bm25-toy":
        return _run_bm25_toy(args, parser)
    if args.command == "corpus":
        return _run_corpus(args, parser)
    if args.command == "chunk-compare":
        return _run_chunk_compare(args, parser)
    if args.command == "chunks":
        return _run_chunks(args, parser)
    if args.command == "eval":
        return _run_eval(args, parser)
    if args.command == "map":
        return _run_map(args, parser)
    if args.command == "freeze":
        return _run_freeze(args, parser)
    if args.command == "validate":
        return _run_validate(args, parser)
    parser.error(f"未知命令：{args.command}")
    return 2


def _run_chat(
    args: Namespace,
    parser: ArgumentParser,
    *,
    model: Any = None,
    retriever: Any = None,
    session_store: SessionStore | None = None,
    session_dir: Path | str | None = None,
    trace_store: TraceStore | None = None,
    trace_dir: Path | str | None = None,
    input_stream: Any = None,
    output_stream: Any = None,
    error_stream: Any = None,
) -> int:
    output_stream = output_stream if output_stream is not None else sys.stdout
    error_stream = error_stream if error_stream is not None else sys.stderr
    input_stream = input_stream if input_stream is not None else sys.stdin
    single_message = args.message is not None
    if single_message and (
        not isinstance(args.message, str) or not args.message.strip()
    ):
        parser.error("消息不能为空，请输入论文相关问题。")
    resolved_session_id: str | None = None
    if args.session is not None:
        try:
            resolved_session_id = normalize_session_id(args.session)
        except SessionInputError as error:
            parser.error(str(error))

    chat_model = model
    if single_message and chat_model is None:
        try:
            chat_model = OpenAICompatibleClient(load_model_config())
        except ModelConfigurationError as error:
            parser.error(str(error))
    chat_retriever = retriever if retriever is not None else PaperRetriever()

    active_trace_store = trace_store
    if active_trace_store is None:
        configured_trace_dir = (
            args.trace_dir
            if args.trace_dir is not None
            else trace_dir
        )
        active_trace_store = TraceStore(
            configured_trace_dir
            if configured_trace_dir is not None
            else DEFAULT_TRACE_DIR
        )

    if not single_message:
        active_store = session_store
        if active_store is None:
            configured_dir = (
                args.session_dir
                if args.session_dir is not None
                else session_dir
            )
            active_store = SessionStore(
                configured_dir
                if configured_dir is not None
                else DEFAULT_SESSION_DIR
            )
        if resolved_session_id is not None:
            try:
                active_store.load(resolved_session_id)
            except SessionStoreError as error:
                print(f"会话存档错误：{error}", file=error_stream)
                return 1
        return run_interactive_chat(
            model=chat_model,
            retriever=chat_retriever,
            session_store=active_store,
            trace_store=active_trace_store,
            session_id=resolved_session_id,
            input_stream=input_stream,
            output_stream=output_stream,
            error_stream=error_stream,
        )

    active_store = session_store
    if active_store is None:
        configured_dir = (
            args.session_dir if args.session_dir is not None else session_dir
        )
        if configured_dir is not None:
            active_store = SessionStore(configured_dir)
        elif resolved_session_id is not None:
            active_store = SessionStore(DEFAULT_SESSION_DIR)
    if active_store is not None and resolved_session_id is not None:
        try:
            active_store.load(resolved_session_id)
        except SessionStoreError as error:
            print(f"会话存档错误：{error}", file=error_stream)
            return 1

    try:
        result = chat(
            args.message,
            model=chat_model,
            retriever=chat_retriever,
            session_id=resolved_session_id,
            session_store=active_store,
            trace_store=active_trace_store,
        )
    except (SessionStoreError, TraceStoreError) as error:
        print(f"存档错误：{error}", file=error_stream)
        return 1
    if result["status"] == "error":
        print(format_chat_error(result), file=error_stream)
        return 1
    print(format_chat_result(result), file=output_stream)
    return 0


def _run_search(args: Namespace, parser: ArgumentParser) -> int:
    if args.mode == "bm25":
        return _run_bm25_search(args, parser)
    try:
        limit = 10 if args.limit is None else args.limit
        hits = search_phrase(
            args.query,
            corpus_dir=args.corpus_dir,
            limit=limit,
            context_lines=args.context,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(format_hits(args.query, hits))
    return 0


def _run_bm25_search(args: Namespace, parser: ArgumentParser) -> int:
    try:
        result = search_bm25(
            args.query,
            limit=args.limit,
            config_path=args.config,
            index_path=args.index,
            manifest_path=args.index_manifest,
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            chunk_config_path=args.chunk_config,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
        )
    except (
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        parser.error(str(error))
    print(format_bm25_results(result))
    return 0


def _run_index(args: Namespace, parser: ArgumentParser) -> int:
    if args.method != "bm25":
        parser.error(f"不支持的索引方法：{args.method}")
    try:
        manifest = build_bm25_index(
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            chunk_config_path=args.chunk_config,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            config_path=args.config,
            index_path=args.index,
            manifest_path=args.manifest,
        )
    except (
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        parser.error(str(error))

    config = manifest["config"]
    corpus = manifest["corpus"]
    index = manifest["index"]
    tokenizer = config["tokenizer"]
    print(
        f"BM25 索引构建完成：{corpus['paper_count']} 篇论文，"
        f"{index['row_count']} 块"
    )
    print(
        f"索引文件：{display_path(args.index)}"
        f"（{index['index_size_bytes']} 字节）"
    )
    print(f"清单文件：{display_path(args.manifest)}")
    print(
        f"分词器：{tokenizer['fts5']}"
        f"（remove_diacritics={tokenizer['remove_diacritics']}）"
    )
    print("查询组合：去重词元逐个加双引号，以 OR 连接")
    print(
        "计分方向：SQLite bm25() 为负值且越小越相关；"
        "对外 score=-bm25()，越大越相关"
    )
    print("同分规则：score 降序，chunk_id 升序")
    print(f"配置指纹：{config['sha256']}")
    print(f"语料指纹：{corpus['corpus_fingerprint_sha256']}")
    print(f"块文件指纹：{corpus['chunks_sha256']}")
    print(f"索引指纹：{index['fingerprint_sha256']}")
    return 0


def _run_bm25_toy(args: Namespace, parser: ArgumentParser) -> int:
    try:
        report = build_toy_bm25_report(config_path=args.config)
        write_json(args.output, report)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    stats = report["corpus_stats"]
    print(
        "BM25 玩具手算完成：6 篇文档，"
        f"k1={report['formula']['k1']}，b={report['formula']['b']}，"
        f"idf_floor={report['formula']['idf_floor']}"
    )
    print(
        f"文档长度：加长前 avgdl={stats['before']['avgdl']:.6f}；"
        f"加长后 toy-doc1 3→15 词，"
        f"avgdl={stats['after']['avgdl']:.6f}"
    )
    for query in report["queries"]:
        before_order = " > ".join(
            hit["doc_id"] for hit in query["before"]["hits"]
        )
        after_order = " > ".join(
            hit["doc_id"] for hit in query["after"]["hits"]
        )
        changes = query["rank_changes"]
        if changes:
            change_text = "，".join(
                f"{doc_id}: {change['before']}→{change['after']}"
                for doc_id, change in changes.items()
            )
        else:
            change_text = "名次不变"
        print(
            f"{query['query']}：加长前 {before_order}；"
            f"加长后 {after_order}；{change_text}"
        )
    print(f"报告已写入：{display_path(args.output)}")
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


def _run_chunk_compare(args: Namespace, parser: ArgumentParser) -> int:
    try:
        report = run_chunk_comparison(
            facts_path=args.facts,
            config_path=args.config,
            split_path=args.split,
            output_path=args.output,
            text_dir=args.text_dir,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    methods = report["summary"]["methods"]
    paragraph = methods["paragraph"]
    window_policy_id = report["window_policy"]["policy_id"]
    window = methods[window_policy_id]
    window_label = (
        f"{report['window_policy']['window_size']}/"
        f"{report['window_policy']['overlap']}"
    )
    chosen = report["chosen_policy"]
    option = chosen.get("selected_option")
    chosen_label = chosen["policy_id"]
    if option:
        chosen_label += f"（方案 {option}）"

    print(f"对照事实数：{report['summary']['fact_count']}（开发集）")
    print(
        f"段落拼接：完整 {paragraph['complete_facts']}/{paragraph['total_facts']}，"
        f"额外重复块 {paragraph['extra_duplicate_blocks']}"
    )
    print(
        f"滑窗 {window_label}：完整 {window['complete_facts']}/"
        f"{window['total_facts']}，"
        f"额外重复块 {window['extra_duplicate_blocks']}"
    )
    print(f"已选择策略：{chosen_label}")
    print(f"对照报告已写入：{display_path(args.output)}")
    return 0


def _run_chunks(args: Namespace, parser: ArgumentParser) -> int:
    if args.chunks_action == "build":
        return _run_chunks_build(args, parser)
    if args.chunks_action == "check":
        return _run_chunks_check(args, parser)
    if args.chunks_action == "get":
        return _run_chunks_get(args, parser)
    parser.error(f"未知 chunks 子命令：{args.chunks_action}")
    return 2


def _run_chunks_build(args: Namespace, parser: ArgumentParser) -> int:
    try:
        manifest = build_chunk_store(
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            config_path=args.config,
            chunks_path=args.chunks,
            manifest_path=args.manifest,
        )
        manifest_text = Path(args.manifest).read_text(encoding="utf-8")
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    manifest_sha256 = hashlib.sha256(
        manifest_text.encode("utf-8")
    ).hexdigest()
    policy = manifest["policy"]
    store = manifest["store"]
    print(
        f"块库构建完成：{manifest['corpus']['paper_count']} 篇论文，"
        f"{store['chunk_count']} 块"
    )
    print(
        f"块文件：{display_path(args.chunks)}"
        f"（sha256={store['chunks_sha256']}）"
    )
    print(
        f"清单文件：{display_path(args.manifest)}"
        f"（sha256={manifest_sha256}）"
    )
    print(
        f"分块策略：{policy['policy_id']}"
        f"（{policy['window_size']}/{policy['overlap']}，"
        f"step={policy['step']}）"
    )
    print(f"配置指纹：{policy['config_sha256']}")
    print(f"语料指纹：{manifest['corpus']['fingerprint_sha256']}")
    print(
        f"论文覆盖：{store['paper_count_with_chunks']}/"
        f"{manifest['corpus']['paper_count']} 篇有块；"
        f"未知章节块 {store['unknown_section_chunks']}"
        f"（跨章节 {store['cross_section_chunks']}）"
    )
    return 0


def _run_chunks_check(args: Namespace, parser: ArgumentParser) -> int:
    try:
        summary = check_chunk_store(
            chunks_path=args.chunks,
            manifest_path=args.manifest,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            config_path=args.config,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(
        f"块库校验通过：{summary['paper_count']} 篇论文，"
        f"{summary['chunk_count']} 块（所有论文均有块）"
    )
    print(f"分块策略：{summary['policy_id']}")
    print("块 ID 唯一且与内容一致")
    print(f"配置指纹一致：{summary['config_sha256']}")
    print(f"语料指纹一致：{summary['corpus_fingerprint_sha256']}")
    print(f"块文件摘要一致：{summary['chunks_sha256']}")
    print(
        f"块长范围：{summary['chunk_chars_min']}～"
        f"{summary['chunk_chars_max']} 字符；"
        f"未知章节块 {summary['unknown_section_chunks']}"
        f"（跨章节 {summary['cross_section_chunks']}）"
    )
    return 0


def _run_chunks_get(args: Namespace, parser: ArgumentParser) -> int:
    try:
        result = lookup_chunk(
            args.chunk_id,
            chunks_path=args.chunks,
            manifest_path=args.manifest,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    chunk = result["chunk"]
    heading_line = chunk.get("section_heading_line")
    if heading_line is None:
        section_label = f"{chunk['section']}（无可靠标题行）"
    else:
        section_label = f"{chunk['section']}（标题行 {heading_line}）"
    print(f"块 ID：{chunk['chunk_id']}")
    print(f"论文：{chunk['paper_id']}（{chunk['title']}）")
    print(f"章节：{section_label}")
    print(
        f"原始行号：{chunk['line_start']}-{chunk['line_end']}；"
        f"清洗文本偏移：{chunk['char_start']}-{chunk['char_end']}"
    )
    print(f"来源 TXT：{result['source_path']}")
    print("正文：")
    print(chunk["text"])
    print(
        f"原文对应行（第 {chunk['line_start']}-{chunk['line_end']} 行）："
    )
    for item in result["source_lines"]:
        print(f"  {item['line']} | {item['text']}")
    return 0


def _run_eval(args: Namespace, parser: ArgumentParser) -> int:
    if args.eval_action == "retrieval":
        return _run_eval_retrieval(args, parser)
    if args.eval_action == "retrieval-toy":
        return _run_eval_toy(args, parser)
    parser.error(f"未知 eval 子命令：{args.eval_action}")
    return 2


def _csv_values(raw: str, label: str) -> tuple[str, ...]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{label} 不能为空")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} 存在重复项")
    return tuple(values)


def _run_eval_retrieval(args: Namespace, parser: ArgumentParser) -> int:
    try:
        methods = _csv_values(args.methods, "methods")
        groups = _csv_values(args.groups, "groups")
        question_ids = (
            _csv_values(args.question_ids, "question_ids")
            if args.question_ids is not None
            else None
        )
        unsupported = [method for method in methods if method != "bm25"]
        if unsupported:
            raise ValueError(
                "不支持的检索方法："
                + ", ".join(unsupported)
                + "；当前支持 bm25"
            )
        retrievers = {
            "bm25": Bm25Retriever(
                config_path=args.config,
                index_path=args.index,
                manifest_path=args.index_manifest,
                chunks_path=args.chunks,
                chunks_manifest_path=args.chunks_manifest,
                chunk_config_path=args.chunk_config,
                metadata_path=args.metadata,
                text_dir=args.text_dir,
            )
        }
        run_dir = (
            args.run_dir
            if args.run_dir is not None
            else DEFAULT_RUN_ROOT / f"retrieval-{args.split}"
        )
        questions_path = (
            args.questions
            if args.questions is not None
            else resolve_default_questions_path()
        )
        summary = run_retrieval_evaluation(
            questions_path=questions_path,
            split=args.split,
            run_dir=run_dir,
            methods=methods,
            groups=groups,
            queries_path=args.queries,
            split_path=args.split_file,
            retrievers=retrievers,
            limit=args.limit,
            question_ids=question_ids,
        )
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        parser.error(str(error))

    print(format_retrieval_summary(summary))
    print(f"预测文件：{display_path(run_dir / 'predictions.jsonl')}")
    print(f"评分文件：{display_path(run_dir / 'scores.jsonl')}")
    print(f"汇总文件：{display_path(run_dir / 'summary.json')}")
    print(f"运行清单：{display_path(run_dir / 'manifest.json')}")
    return 0


def _run_eval_toy(args: Namespace, parser: ArgumentParser) -> int:
    try:
        report = build_toy_metrics_report()
        write_json(args.output, report)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(format_toy_metrics_report(report))
    print(f"报告已写入：{display_path(args.output)}")
    return 0


def _run_map(args: Namespace, parser: ArgumentParser) -> int:
    if args.dataset != "R":
        parser.error(f"不支持的数据集：{args.dataset}")
    try:
        report = map_r_dataset(
            source_path=args.source,
            old_chunks_path=args.old_chunks,
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            split_path=args.split,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            keyword_proposals_path=args.keywords,
            output_path=args.output,
            report_path=args.report,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = report["summary"]
    modes = summary["quote_match_modes"]
    statuses = summary["mapping_statuses"]
    print(
        f"R 题库映射完成：{summary['record_count']} 题"
        f"（{summary['paper_count']} 篇论文）"
    )
    print(
        f"引句定位：exact={modes['exact']}，"
        f"hyphen_repair={modes['hyphen_repair']}，"
        f"unlocated={modes['unlocated']}"
    )
    print(
        f"块映射：unique={statuses['unique']}，"
        f"multiple={statuses['multiple']}，"
        f"cross_block={statuses['cross_block']}，"
        f"unlocated={statuses['unlocated']}"
    )
    print(
        f"标准证据可用：{summary['standard_evidence_records']}/"
        f"{summary['record_count']} 题；"
        f"歧义/无标准块 {summary['ambiguous_record_count']} 题"
    )
    print(f"候选数据：{display_path(args.output)}")
    print(f"映射报告：{display_path(args.report)}")
    return 0


def _run_validate(args: Namespace, parser: ArgumentParser) -> int:
    if args.dataset != "R":
        parser.error(f"不支持的数据集：{args.dataset}")
    dataset_path = args.dataset_path
    if dataset_path is None:
        dataset_path = (
            DEFAULT_R_CANDIDATE_PATH
            if args.stage == "candidate"
            else DEFAULT_R_FROZEN_PATH
        )
    try:
        report = validate_r_dataset(
            dataset_path=dataset_path,
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            split_path=args.split,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            old_chunks_path=args.old_chunks,
            report_path=args.report,
            stage=args.stage,
        )
    except RValidationError as error:
        for item in error.errors:
            print(f"校验失败：{item['location']}", file=sys.stderr)
        return 1
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = report["summary"]
    if summary["stage"] == "frozen":
        kind_counts = summary["record_kind_counts"]
        origin_counts = summary["handwritten_origin_counts"]
        multi_ids = summary.get("multi_evidence_item_ids", [])
        multi_suffix = f"（{'、'.join(multi_ids)}）" if multi_ids else ""
        print(
            f"R100 冻结题库校验通过：{summary['record_count']} 题"
            f"（{summary['paper_count']} 篇论文，每篇 {QUOTA_PER_PAPER} 题）"
        )
        print(
            f"组成：参考题 {kind_counts.get('reference', 0)} / "
            f"手写题 {kind_counts.get('handwritten', 0)}；"
            f"开发 {summary['split_record_counts']['dev']} 题 / "
            f"验证 {summary['split_record_counts']['val']} 题"
        )
        print(
            f"手写题来源：真实学习者 "
            f"{origin_counts.get('learner', 0)} / "
            f"模拟人类写题代理 "
            f"{origin_counts.get(SIMULATED_WRITER_AGENT, 0)}"
        )
        print(
            f"多证据题：{summary['multi_evidence_item_count']} 道"
            f"{multi_suffix}"
        )
        independent_ids = summary.get(
            "independent_evidence_item_ids", []
        )
        independent_suffix = (
            f"（{'、'.join(independent_ids)}）" if independent_ids else ""
        )
        print(
            f"独立多证据："
            f"{summary.get('independent_evidence_item_count', 0)} 道"
            f"{independent_suffix}"
        )
        print(
            f"真实学习者已复核 {summary['human_reviewed_count']} 题；"
            f"关键词越界 {summary['keywords_out_of_range_count']} 题"
        )
        print(f"校验报告：{report['report_path']}")
        return 0

    modes = summary["quote_match_modes"]
    statuses = summary["mapping_statuses"]
    print(
        f"R 题库校验通过：{summary['record_count']} 题"
        f"（{summary['paper_count']} 篇论文，每篇 {QUOTA_PER_PAPER} 题）"
    )
    print(
        f"固定划分：开发 {summary['split_record_counts']['dev']} 题 / "
        f"验证 {summary['split_record_counts']['val']} 题；开发与验证论文互斥"
    )
    print(
        f"证据映射：unique={statuses['unique']}，"
        f"multiple={statuses['multiple']}，"
        f"cross_block={statuses['cross_block']}，"
        f"unlocated={statuses['unlocated']}；"
        f"引句 exact={modes['exact']} / "
        f"hyphen_repair={modes['hyphen_repair']}"
    )
    print(
        f"多证据题：{summary['multi_evidence_item_count']} 道；"
        f"英文关键词待学习者复核："
        f"{summary['keywords_review_status_counts'].get(KEYWORDS_REVIEW_STATUS, 0)} 题"
    )
    print(f"校验报告：{report['report_path']}")
    return 0


def _run_freeze(args: Namespace, parser: ArgumentParser) -> int:
    if args.dataset != "R":
        parser.error(f"不支持的数据集：{args.dataset}")
    try:
        report = freeze_r_dataset(
            candidate_path=args.candidate,
            simulation_dir=args.simulation_dir,
            handwritten_path=args.handwritten,
            human_reviews_path=args.human_reviews,
            reference_revisions_path=args.reference_revisions,
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            bm25_manifest_path=args.bm25_manifest,
            bm25_index_path=args.bm25_index,
            split_path=args.split,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            old_chunks_path=args.old_chunks,
            output_path=args.output,
            queries_path=args.queries,
            report_path=args.report,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = report["summary"]
    origin_counts = summary["handwritten_origin_counts"]
    print(
        f"R100 冻结完成：{summary['record_count']} 题"
        f"（参考题 {summary['reference_count']} / "
        f"手写题 {summary['handwritten_count']}）"
    )
    print(
        f"固定划分：开发 {summary['split_record_counts']['dev']} 题 / "
        f"验证 {summary['split_record_counts']['val']} 题；"
        f"手写题来源：真实学习者 {origin_counts.get('learner', 0)} / "
        f"模拟人类写题代理 "
        f"{origin_counts.get(SIMULATED_WRITER_AGENT, 0)}"
    )
    print(
        f"删题 {len(summary['dropped_reference_ids'])} 题；"
        f"参考题修订 {report['reference_revision_count']} 条；"
        f"关键词应用 pass={summary['keyword_summary']['applied_pass_count']} / "
        f"revise={summary['keyword_summary']['applied_revise_count']}"
    )
    print(f"冻结题库：{display_path(args.output)}")
    print(f"冻结查询：{display_path(args.queries)}")
    print(f"冻结报告：{display_path(args.report)}")
    return 0
