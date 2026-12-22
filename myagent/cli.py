import hashlib
import json
import sqlite3
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path
from typing import Any, Sequence

from myagent.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    build_bm25_index,
    format_bm25_results,
    search_bm25,
)
from myagent.bge import MODEL_DIR
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    build_chunk_store,
    check_chunk_store,
    lookup_chunk,
)
from myagent.chunk_compare import (
    DEFAULT_FACTS_PATH,
    DEFAULT_REPORT_PATH,
    run_chunk_comparison,
)
from myagent.chunking import DEFAULT_CONFIG_PATH
from myagent.corpus import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_PDF_DIR,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
    display_path,
    split_paper_ids,
    verify_corpus,
    write_json,
)
from myagent.retrieval_batch import (
    DEFAULT_OUTPUT_DIR as DEFAULT_BATCH_OUTPUT_DIR,
    DEFAULT_QUESTIONS_DIR,
)
from myagent.rerank import (
    BATCH_SIZE as DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_CACHE_DIR as DEFAULT_RERANK_CACHE_DIR,
    INTRA_OP_THREADS as DEFAULT_RERANK_THREADS,
    MAX_LENGTH as DEFAULT_RERANK_MAX_LENGTH,
    MODEL_DIR as DEFAULT_RERANK_MODEL_DIR,
)
from myagent.review_pool import DEFAULT_REVIEW_ROOT
from myagent.evidence_review import DEFAULT_EVIDENCE_REVIEW_ROOT
from myagent.review_common import (
    read_jsonl_objects,
    strict_json_load,
)
from myagent.query_rewrite import (
    DEFAULT_LOCAL_MODEL_DIR,
    DEFAULT_OUTPUT_DIR as DEFAULT_REWRITE_OUTPUT_DIR,
)
from myagent.chat import (
    chat,
    format_chat_error,
    format_chat_result,
)
from myagent.client import (
    ModelConfigurationError,
    OpenAICompatibleClient,
    load_model_config,
)
from myagent.interactive import run_interactive_chat
from myagent.retrieval_strategy import (
    DEFAULT_STRATEGY,
    STRATEGY_CHOICES,
)
from myagent.session import (
    DEFAULT_SESSION_DIR,
    SessionInputError,
    SessionStore,
    SessionStoreError,
    normalize_session_id,
)
from myagent.trace import (
    DEFAULT_TRACE_DIR,
    TraceStore,
    TraceStoreError,
)
from myagent.search import DEFAULT_CORPUS_DIR, format_hits, search_papers
from myagent.toy_bm25 import (
    DEFAULT_TOY_REPORT_PATH,
    build_toy_bm25_report,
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

    evidence_command = commands.add_parser("check-evidence", help="核对检索题的原文与证据块")
    evidence_command.add_argument("question", type=Path, help="单题 JSON 路径")

    search_command = commands.add_parser("search", help="检索论文原文和证据块")
    search_command.add_argument("query", help="短语或检索问题")
    search_command.add_argument(
        "--mode",
        choices=("phrase", "bm25", "dense", "hybrid"),
        default="phrase",
        help="phrase 短语、bm25 关键词、dense 向量或 hybrid 双路融合",
    )
    search_command.add_argument(
        "--limit",
        type=_positive_integer,
        default=None,
        help="返回条数（默认短语 10，其余 5，dense 和 hybrid 上限 20）",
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
        help="构建 BM25 或 BGE-M3 向量索引",
    )
    index_command.add_argument(
        "--method",
        choices=("bm25", "dense"),
        required=True,
        help="索引方法",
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

    for command in (index_command, search_command):
        command.add_argument(
            "--dense-dir", type=Path, default=PROJECT_ROOT / ".cache" / "dense",
            help="FAISS 向量索引与检查点目录",
        )
        command.add_argument(
            "--model-dir",
            type=Path,
            default=MODEL_DIR,
            help="BGE-M3 ONNX 权重与分词器目录",
        )

    chat_command = commands.add_parser(
        "chat",
        help=(
            "运行论文问答（NLU → Retrieve → Generate）："
            "默认使用验证后选定的 P1-DR，指定 --message 为单条模式，省略则进入交互模式"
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
    chat_command.add_argument(
        "--strategy",
        default=DEFAULT_STRATEGY,
        help=(
            "检索路径："
            + "、".join(STRATEGY_CHOICES)
            + "（默认 p1-dr，即验证后选定的 Dense 前20 → 固定 BGE 重排 → 前5）"
        ),
    )
    chat_command.add_argument(
        "--top-k",
        type=_positive_integer,
        default=5,
        help="最终证据数上限（1～5，默认 5）",
    )
    chat_command.add_argument(
        "--dense-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "dense",
        help="FAISS 向量索引与检查点目录（Dense/Hybrid 路径）",
    )
    chat_command.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="BGE-M3 ONNX 权重与分词器目录（Dense/Hybrid 路径）",
    )
    chat_command.add_argument(
        "--reranker-model-dir",
        type=Path,
        default=DEFAULT_RERANK_MODEL_DIR,
        help="bge-reranker-v2-m3 ONNX 权重与分词器目录（重排路径）",
    )
    chat_command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BM25_CONFIG_PATH,
        help="BM25 配置文件路径",
    )
    chat_command.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_BM25_INDEX_PATH,
        help="BM25 SQLite 索引路径",
    )
    chat_command.add_argument(
        "--index-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单路径",
    )
    chat_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径",
    )
    chat_command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单 manifest.json 路径",
    )
    chat_command.add_argument(
        "--chunk-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="分块配置路径",
    )
    chat_command.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="论文元数据路径",
    )
    chat_command.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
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

    questions_command = commands.add_parser(
        "questions",
        help="校验、查看和冻结检索评测题库",
    )
    questions_actions = questions_command.add_subparsers(
        dest="questions_action", required=True
    )
    questions_validate = questions_actions.add_parser(
        "validate", help="校验一个题库划分的题量、分布、原文和块映射"
    )
    questions_validate.add_argument(
        "--split", choices=("dev", "val"), required=True, help="要校验的划分"
    )
    questions_validate.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录（只读取所选划分）",
    )
    questions_validate.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    questions_validate.add_argument(
        "--report-out", type=Path, default=None, help="可选质量报告输出路径"
    )
    questions_freeze = questions_actions.add_parser(
        "freeze", help="把通过校验的划分冻结为不可覆盖的快照"
    )
    questions_freeze.add_argument(
        "--split", choices=("dev", "val"), required=True, help="要冻结的划分"
    )
    questions_freeze.add_argument(
        "--version", required=True, help="题库冻结版本名"
    )
    questions_freeze.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    questions_freeze.add_argument(
        "--text-dir",
        type=Path,
        default=DEFAULT_TEXT_DIR,
        help="论文 TXT 目录",
    )
    questions_freeze.add_argument(
        "--frozen-root",
        type=Path,
        default=Path("data/retrieval/frozen"),
        help="冻结快照根目录",
    )
    questions_freeze.add_argument(
        "--report-root",
        type=Path,
        default=Path("data/retrieval/reports"),
        help="冻结质量报告根目录",
    )
    questions_freeze.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="质量报告输出路径",
    )
    questions_list = questions_actions.add_parser(
        "list", help="只列出指定划分的题号与查询"
    )
    questions_list.add_argument(
        "--split", choices=("dev", "val"), required=True, help="要读取的划分"
    )
    questions_list.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    questions_list.add_argument(
        "--limit", type=_positive_integer, default=10, help="最多显示多少题"
    )

    batch_command = commands.add_parser(
        "retrieve-batch",
        help="按题库划分和题号范围运行可续跑的固定查询检索批次",
    )
    batch_command.add_argument(
        "--method",
        choices=("bm25", "dense", "hybrid"),
        required=True,
        help="检索方法：BM25、Dense 或两路 RRF Hybrid",
    )
    batch_command.add_argument(
        "--dense-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "dense",
        help="FAISS 向量索引目录",
    )
    batch_command.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="BGE-M3 ONNX 权重与分词器目录",
    )
    batch_command.add_argument(
        "--protocol",
        type=str.upper,
        choices=("P1", "P2"),
        default="P1",
        help="固定查询协议：P1 人工独立查询或 P2 自动英文改写",
    )
    batch_command.add_argument(
        "--rewrite-run-dir",
        type=Path,
        default=None,
        help="P2 使用的改写批次目录（含 summary.json）",
    )
    batch_command.add_argument(
        "--questions-dir",
        type=Path,
        default=DEFAULT_QUESTIONS_DIR,
        help="题目 JSON 目录（默认 data/retrieval，按 --split 过滤）",
    )
    batch_command.add_argument(
        "--split",
        default="dev",
        help="题库划分，如 dev 或 val",
    )
    batch_command.add_argument(
        "--from-id",
        default=None,
        help="题号范围起点（含），如 DEV-001",
    )
    batch_command.add_argument(
        "--to-id",
        default=None,
        help="题号范围终点（含），如 DEV-012",
    )
    batch_command.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BATCH_OUTPUT_DIR,
        help="批次运行产物根目录",
    )
    for option, default, help_text in (
        (
            "--config",
            DEFAULT_BM25_CONFIG_PATH,
            "BM25 配置文件路径",
        ),
        (
            "--index",
            DEFAULT_BM25_INDEX_PATH,
            "BM25 SQLite 索引路径",
        ),
        (
            "--index-manifest",
            DEFAULT_BM25_MANIFEST_PATH,
            "BM25 索引清单路径",
        ),
        (
            "--chunks",
            DEFAULT_CHUNKS_PATH,
            "块文件 chunks.jsonl 路径",
        ),
        (
            "--chunks-manifest",
            DEFAULT_STORE_MANIFEST_PATH,
            "块库清单 manifest.json 路径",
        ),
        (
            "--chunk-config",
            DEFAULT_CONFIG_PATH,
            "分块配置路径",
        ),
        (
            "--metadata",
            DEFAULT_METADATA_PATH,
            "论文元数据路径",
        ),
        (
            "--text-dir",
            DEFAULT_TEXT_DIR,
            "论文 TXT 目录",
        ),
    ):
        batch_command.add_argument(
            option,
            type=Path,
            default=default,
            help=help_text,
        )

    rerank_command = commands.add_parser(
        "rerank-batch",
        help="复用直接检索候选快照，用固定 Cross-Encoder 重排并复用配对缓存",
    )
    rerank_command.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="直接检索批次目录（含 summary.json），可重复指定多个配置",
    )
    rerank_command.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BATCH_OUTPUT_DIR,
        help="重排批次输出根目录",
    )
    rerank_command.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_RERANK_CACHE_DIR,
        help="配对原始分数缓存目录",
    )
    rerank_command.add_argument(
        "--cache-mode",
        choices=("disabled", "fill"),
        default="fill",
        help="disabled 关闭缓存；fill 读取并补充有效缓存",
    )
    rerank_command.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_RERANK_MODEL_DIR,
        help="固定 BAAI/bge-reranker-v2-m3 ONNX 转换文件目录",
    )
    rerank_command.add_argument(
        "--precision",
        choices=("int8", "fp16"),
        default="int8",
        help="本地推理精度；第一版默认 ONNX INT8",
    )
    rerank_command.add_argument(
        "--batch-size",
        type=_positive_integer,
        default=DEFAULT_RERANK_BATCH_SIZE,
        help="推理批大小（默认 1；批大小 4 存在 INT8 批内分数漂移）",
    )
    rerank_command.add_argument(
        "--max-length",
        type=_positive_integer,
        default=DEFAULT_RERANK_MAX_LENGTH,
        help="查询、正文与特殊标记的合计 token 上限（默认 1024）",
    )
    rerank_command.add_argument(
        "--threads",
        type=_positive_integer,
        default=DEFAULT_RERANK_THREADS,
        help="ONNX Runtime CPU intra-op 线程数",
    )
    rerank_command.add_argument(
        "--download-model",
        action="store_true",
        help="显式按固定修订与摘要下载缺失的模型文件",
    )
    rerank_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="当前块库 chunks.jsonl，用于把候选块 ID 回查为完整正文",
    )
    rerank_command.add_argument(
        "--from-id",
        default=None,
        help="只重排该题号起点（含）之后的源结果",
    )
    rerank_command.add_argument(
        "--to-id",
        default=None,
        help="只重排到该题号终点（含）为止的源结果",
    )

    rerank_validate = commands.add_parser(
        "rerank-validate",
        help="实测重排器精度对照、截断、批量一致性、缓存三态与耗时内存",
    )
    rerank_validate.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="含真实中文和英文查询的源检索批次，可重复指定",
    )
    rerank_validate.add_argument(
        "--question-id",
        default="DEV-001",
        help="用于验收判例的题号（默认 DEV-001）",
    )
    rerank_validate.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_RERANK_MODEL_DIR,
        help="固定 BAAI/bge-reranker-v2-m3 ONNX 转换文件目录",
    )
    rerank_validate.add_argument(
        "--compare-precision",
        choices=("fp16", "none"),
        default="fp16",
        help="与 INT8 对照的高精度版本；none 只验证 INT8",
    )
    rerank_validate.add_argument(
        "--batch-size",
        type=_positive_integer,
        default=DEFAULT_RERANK_BATCH_SIZE,
    )
    rerank_validate.add_argument(
        "--max-length",
        type=_positive_integer,
        default=DEFAULT_RERANK_MAX_LENGTH,
    )
    rerank_validate.add_argument(
        "--threads",
        type=_positive_integer,
        default=DEFAULT_RERANK_THREADS,
    )
    rerank_validate.add_argument(
        "--download-model",
        action="store_true",
        help="显式下载缺失的固定精度模型文件",
    )
    rerank_validate.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
    )
    rerank_validate.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_RERANK_CACHE_DIR,
    )
    rerank_validate.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rerank-validation.json",
        help="验收报告输出路径",
    )

    rewrite_command = commands.add_parser(
        "rewrite-batch",
        help="生成或续跑可复用的 P2 英文查询快照",
    )
    rewrite_command.add_argument(
        "--questions-dir",
        type=Path,
        default=DEFAULT_QUESTIONS_DIR,
        help="题目 JSON 目录（默认 data/retrieval，按 --split 过滤）",
    )
    rewrite_command.add_argument(
        "--split",
        default="dev",
        help="题库划分，如 dev 或 val",
    )
    rewrite_command.add_argument(
        "--from-id",
        default=None,
        help="题号范围起点（含），如 DEV-001",
    )
    rewrite_command.add_argument(
        "--to-id",
        default=None,
        help="题号范围终点（含），如 DEV-012",
    )
    rewrite_command.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REWRITE_OUTPUT_DIR,
        help="P2 快照批次根目录",
    )
    rewrite_command.add_argument(
        "--backend",
        choices=("api", "local-onnx"),
        default="api",
        help="改写后端：OpenAI 兼容 API 或固定本地 ONNX 翻译模型",
    )
    rewrite_command.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_LOCAL_MODEL_DIR,
        help="本地 ONNX 模型目录（仅 --backend local-onnx）",
    )
    rewrite_command.add_argument(
        "--download-model",
        action="store_true",
        help="显式按固定修订和摘要下载缺失的本地模型文件",
    )
    rewrite_command.add_argument(
        "--threads",
        type=_positive_integer,
        default=4,
        help="本地 ONNX Runtime CPU 线程数",
    )
    rewrite_command.add_argument(
        "--max-input-tokens",
        type=_positive_integer,
        default=256,
        help="本地模型单个输入的 token 上限（含结束标记）",
    )
    rewrite_command.add_argument(
        "--max-new-tokens",
        type=_positive_integer,
        default=64,
        help="本地模型单题最多生成的 token 数",
    )

    compare_command = commands.add_parser(
        "compare-rewrites",
        help="对照同题 P1 与 P2 的 BM25 留存排名和字面线索",
    )
    compare_command.add_argument(
        "--p1-run",
        type=Path,
        required=True,
        help="P1 BM25 批次目录（含 summary.json）",
    )
    compare_command.add_argument(
        "--p2-run",
        type=Path,
        required=True,
        help="P2 BM25 批次目录（含 summary.json）",
    )
    compare_command.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "rewrite-comparison.json",
        help="对照报告 JSON 输出路径",
    )

    smoke_command = commands.add_parser(
        "bge-smoke",
        help="用真实 BGE-M3 INT8 模型核对跨语言编码与 FAISS 排序",
    )
    smoke_command.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "bge-m3",
        help="BGE-M3 ONNX 权重与分词器目录",
    )
    smoke_command.add_argument(
        "--question",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "dev" / "DEV-001.json",
        help="冒烟使用的题库 JSON 路径",
    )
    smoke_command.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="块文件 chunks.jsonl 路径",
    )
    smoke_command.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "ticket-03-bge-m3-smoke.json",
        help="完整 JSON 报告输出路径",
    )
    smoke_command.add_argument(
        "--assemble-parts",
        action="store_true",
        help="先从 parts/*.bin 校验并重组 model_int8.onnx",
    )

    review_command = commands.add_parser(
        "review-pool",
        help="合并候选证据、隐匿来源盲审、抽样并导出版本化已审池",
    )
    review_actions = review_command.add_subparsers(
        dest="review_action", required=True
    )
    review_build = review_actions.add_parser(
        "build", help="合并检索运行与初始正例，生成去重候选池"
    )
    review_build.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="检索运行目录，可重复传入",
    )
    review_build.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    review_build.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="可选块文件 JSONL；默认读取当前项目块库",
    )
    review_build.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REVIEW_ROOT,
        help="候选池与审核状态输出目录",
    )

    review_screen = review_actions.add_parser(
        "ai-screen", help="使用固定 BGE-M3 语义模型初筛尚未处理的候选"
    )
    review_screen.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )
    review_screen.add_argument(
        "--dense-dir",
        type=Path,
        default=None,
        help="已发布 Dense 索引目录；默认使用项目 .cache/dense",
    )

    review_import = review_actions.add_parser(
        "ai-import", help="导入真实 AI 初审 JSON 决策"
    )
    review_import.add_argument("--input", type=Path, required=True)
    review_import.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_queue = review_actions.add_parser(
        "queue", help="创建或恢复争议全审加随机抽查的人工队列"
    )
    review_queue.add_argument(
        "--seed", type=int, default=None, help="随机抽查种子"
    )
    review_queue.add_argument(
        "--fraction", type=float, default=0.1, help="其余题块对抽查比例"
    )
    review_queue.add_argument(
        "--expand-fraction",
        type=float,
        default=None,
        help="触发系统性分歧后，对未入队项的扩大复核比例",
    )
    review_queue.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_view = review_actions.add_parser(
        "view", help="输出隐藏方法、分数、名次与 AI 意见的审核视图"
    )
    review_view.add_argument("--question", default=None, help="单题题号")
    review_view.add_argument(
        "--queue", action="store_true", help="只显示当前人工审核队列"
    )
    review_view.add_argument(
        "--include-ai",
        action="store_true",
        help="仅在补审或揭盲审计时显式显示 AI 初审意见",
    )
    review_view.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )
    review_view.add_argument("--output", type=Path, default=None)

    review_record = review_actions.add_parser(
        "record", help="记录人工抽查或争议裁决"
    )
    review_record.add_argument("--input", type=Path, required=True)
    review_record.add_argument(
        "--agreement-threshold", type=float, default=0.8
    )
    review_record.add_argument(
        "--min-sample-reviews", type=int, default=5
    )
    review_record.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_accept = review_actions.add_parser(
        "accept-ai",
        help="人工队列完成后显式接受未入队非争议 AI 初筛项",
    )
    review_accept.add_argument(
        "--reason",
        default="人工完成争议与抽查后显式接受未入队 AI 初筛项",
    )
    review_accept.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_waiver = review_actions.add_parser(
        "accept-ai-waiver",
        help="记录用户整批弃核，并原样接受 AI 初筛结果；不计作人工审核",
    )
    review_waiver.add_argument(
        "--reviewer-id", required=True, help="作出整批弃核决定的真实用户"
    )
    review_waiver.add_argument(
        "--reason", required=True, help="整批弃核决定的原始理由"
    )
    review_waiver.add_argument(
        "--accepted-at",
        default=None,
        help="可选 ISO-8601 接受时间；默认使用当前 UTC 时间",
    )
    review_waiver.add_argument(
        "--confirm",
        action="store_true",
        help="确认接受当前全部 AI facets，且不把该操作计作人工逐项复核",
    )
    review_waiver.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_agent = review_actions.add_parser(
        "ai-agent-label",
        help="由 AI 标注者逐项复核并完成统一标注；不计作人工审核",
    )
    review_agent.add_argument(
        "--input", type=Path, required=True, help="AI 逐项标注 JSON 决策文件"
    )
    review_agent.add_argument("--reviewer-id", required=True)
    review_agent.add_argument("--policy", required=True)
    review_agent.add_argument(
        "--labeled-at", default=None, help="可选 ISO-8601 标注时间"
    )
    review_agent.add_argument(
        "--confirm",
        action="store_true",
        help="确认 AI 标注结果，且不把它计作人工逐项复核",
    )
    review_agent.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_add = review_actions.add_parser(
        "add-equivalent", help="补入新等价证据并生成新标注版本"
    )
    review_add.add_argument("--question", required=True, help="题号")
    review_add.add_argument("--chunk-id", required=True, help="稳定块 ID")
    review_add.add_argument(
        "--facets", required=True, help="逗号分隔的要点 ID，如 F1,F2"
    )
    review_add.add_argument("--reviewer-id", required=True)
    review_add.add_argument("--rationale", required=True)
    review_add.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="可选块文件 JSONL；默认读取当前项目块库",
    )
    review_add.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    review_export = review_actions.add_parser(
        "export", help="导出全方法共用的已审池、待审项和争议项"
    )
    review_export.add_argument(
        "--version", type=int, default=None, help="标注版本号，默认当前版本"
    )
    review_export.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )
    review_export.add_argument("--output", type=Path, default=None)

    review_versions = review_actions.add_parser(
        "versions", help="列出已保存的不可变标注版本"
    )
    review_versions.add_argument(
        "--output-root", type=Path, default=DEFAULT_REVIEW_ROOT
    )

    evidence_review_command = commands.add_parser(
        "evidence-review",
        help="全量 AI 证据复核：盲审导出、合规审计、幂等导入、等价提案与报告",
    )
    evidence_review_actions = evidence_review_command.add_subparsers(
        dest="evidence_review_action", required=True
    )

    evidence_init = evidence_review_actions.add_parser(
        "init", help="初始化或同步某一划分的独立复核状态"
    )
    evidence_init.add_argument(
        "--pool-root",
        type=Path,
        default=Path("data/retrieval/review"),
        help="候选池根目录（含 pool/pool.json）",
    )
    evidence_init.add_argument(
        "--question-root",
        type=Path,
        default=None,
        help="可选题库根目录；提供时校验题目快照与版本",
    )
    evidence_init.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="可选块文件 JSONL；提供时校验块正文与摘要",
    )
    evidence_init.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_init.add_argument("--split", default="dev")
    evidence_init.add_argument("--reviewer-id", default="codex-ai-reviewer")
    evidence_init.add_argument("--model", default="codex")

    evidence_view = evidence_review_actions.add_parser(
        "view", help="导出隐藏检索方式、排名、分数与先前结论的盲审视图"
    )
    evidence_view.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_view.add_argument("--split", default="dev")
    evidence_view.add_argument("--question", default=None)
    evidence_view.add_argument(
        "--questions-file",
        type=Path,
        default=None,
        help="按题号分批导出：JSON 字符串数组或含 question_ids 的对象",
    )
    evidence_view.add_argument("--pending-only", action="store_true")
    evidence_view.add_argument("--output", type=Path, default=None)

    evidence_batches = evidence_review_actions.add_parser(
        "batches",
        help="按题号切分盲审批次，写出逐题输入、格式样例与校验说明",
    )
    evidence_batches.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_batches.add_argument("--split", default="dev")
    evidence_batches.add_argument(
        "--output-dir", type=Path, required=True
    )
    evidence_batches.add_argument(
        "--batch-count", type=int, default=2
    )

    evidence_audit = evidence_review_actions.add_parser(
        "audit-legacy", help="逐项审计旧初筛与旧逐项记录，仅复用合规记录"
    )
    evidence_audit.add_argument(
        "--pool-root",
        type=Path,
        default=Path("data/retrieval/review"),
    )
    evidence_audit.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_audit.add_argument("--split", default="dev")
    evidence_audit.add_argument(
        "--apply-reusable",
        action="store_true",
        help="将通过合规审计的旧逐项记录纳入当前复核状态",
    )

    evidence_import = evidence_review_actions.add_parser(
        "import", help="导入逐项 AI 复核决策（JSON 数组或 decisions 对象）"
    )
    evidence_import.add_argument("--input", type=Path, required=True)
    evidence_import.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_import.add_argument("--split", default="dev")
    evidence_import.add_argument("--reviewer-id", default="codex-ai-reviewer")
    evidence_import.add_argument("--model", default="codex")
    evidence_import.add_argument(
        "--dry-run",
        action="store_true",
        help="完整校验并汇总变化，但不写回复核状态",
    )

    evidence_propose = evidence_review_actions.add_parser(
        "propose", help="写入等价证据提案 sidecar 并对照已确认判例"
    )
    evidence_propose.add_argument("--input", type=Path, required=True)
    evidence_propose.add_argument(
        "--confirmed-cases", type=Path, default=None
    )
    evidence_propose.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_propose.add_argument("--split", default="dev")
    evidence_propose.add_argument("--reviewer-id", default="codex-ai-reviewer")

    evidence_report = evidence_review_actions.add_parser(
        "report", help="生成当前划分的复核 JSON 与 Markdown 报告"
    )
    evidence_report.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_report.add_argument("--split", default="dev")

    evidence_resume = evidence_review_actions.add_parser(
        "resume", help="查看断点恢复所需的待审、过期与待判定项"
    )
    evidence_resume.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_resume.add_argument("--split", default="dev")

    evidence_versions = evidence_review_actions.add_parser(
        "versions", help="列出不可变复核版本"
    )
    evidence_versions.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_EVIDENCE_REVIEW_ROOT,
    )
    evidence_versions.add_argument("--split", default="dev")
    correction_root = (
        PROJECT_ROOT / "data" / "retrieval" / "review-pilot-v4"
    )
    correction_input_default = (
        correction_root / "inputs" / "confirmed-cases.json"
    )
    correction_base_default = (
        correction_root / "annotations" / "review-v0002.json"
    )
    correction_revised_default = (
        correction_root / "annotations" / "review-v0003.json"
    )
    correction_pool_default = correction_root / "pool" / "pool.json"

    label_corrections_command = commands.add_parser(
        "label-corrections",
        help="核对、应用已确认漏标判例，并用固定排名重算修订前后成绩",
    )
    correction_actions = label_corrections_command.add_subparsers(
        dest="correction_action", required=True
    )
    correction_verify = correction_actions.add_parser(
        "verify", help="核对判例原题、块正文、原文引句与基础标注"
    )
    correction_verify.add_argument(
        "--input",
        type=Path,
        default=correction_input_default,
        help="确认判例输入 JSON",
    )
    correction_verify.add_argument(
        "--base-annotation",
        type=Path,
        default=correction_base_default,
        help="原 v2 标注快照",
    )
    correction_verify.add_argument(
        "--revised-annotation",
        type=Path,
        default=None,
        help="可选：核对已生成的 v3 修订快照",
    )
    correction_verify.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    correction_verify.add_argument(
        "--chunks",
        type=Path,
        default=PROJECT_ROOT / "corpus" / "chunks.jsonl",
        help="当前块库 JSONL",
    )
    correction_verify.add_argument(
        "--pool",
        type=Path,
        default=correction_pool_default,
        help="候选池 JSON",
    )
    correction_verify.add_argument(
        "--paper-text-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reference"
            / "corpus"
            / "papers"
            / "text"
        ),
        help="论文原文 TXT 目录",
    )
    correction_verify.add_argument(
        "--require-paper-text",
        action="store_true",
        help="要求原文 TXT 文件存在且引句匹配",
    )

    correction_apply = correction_actions.add_parser(
        "apply", help="从 v2 生成独立修订快照；重复执行保持幂等"
    )
    correction_apply.add_argument(
        "--input",
        type=Path,
        default=correction_input_default,
        help="确认判例输入 JSON",
    )
    correction_apply.add_argument(
        "--base-annotation",
        type=Path,
        default=correction_base_default,
        help="原 v2 标注快照",
    )
    correction_apply.add_argument(
        "--output",
        type=Path,
        default=correction_revised_default,
        help="修订快照输出路径",
    )
    correction_apply.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    correction_apply.add_argument(
        "--chunks",
        type=Path,
        default=PROJECT_ROOT / "corpus" / "chunks.jsonl",
        help="当前块库 JSONL",
    )
    correction_apply.add_argument(
        "--pool",
        type=Path,
        default=correction_pool_default,
        help="候选池 JSON",
    )
    correction_apply.add_argument(
        "--paper-text-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "reference"
            / "corpus"
            / "papers"
            / "text"
        ),
        help="论文原文 TXT 目录",
    )
    correction_apply.add_argument(
        "--require-paper-text",
        action="store_true",
        help="要求原文 TXT 文件存在且引句匹配",
    )

    correction_rescore = correction_actions.add_parser(
        "rescore", help="固定 12 组排名重算 144 条并核对预期变化"
    )
    correction_rescore.add_argument(
        "--input",
        type=Path,
        default=correction_input_default,
        help="确认判例输入 JSON（含 expected_rescore）",
    )
    correction_rescore.add_argument(
        "--base-annotation",
        type=Path,
        default=correction_base_default,
        help="原 v2 标注快照",
    )
    correction_rescore.add_argument(
        "--revised-annotation",
        type=Path,
        default=correction_revised_default,
        help="修订后的 v3 标注快照",
    )
    correction_rescore.add_argument(
        "--evidence-package",
        type=Path,
        default=(
            Path("data") / "retrieval" / "pilot-evidence-agent-v2"
        ),
        help="含固定 12 组排名的 v2 证据包",
    )
    correction_rescore.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "label-corrections-reports",
        help="重算报告输出根目录",
    )

    freeze_root_default = (
        Path("data") / "retrieval" / "label-freeze-pilot-v2"
    )
    freeze_pool_root_default = (
        Path("data") / "retrieval" / "review-pilot-v4"
    )
    freeze_evidence_default = (
        Path("data") / "retrieval" / "pilot-evidence-agent-v2"
    )
    label_freeze_command = commands.add_parser(
        "label-freeze",
        help="合并 T15 确认判例与 T16 全量 AI 复核，冻结标注并统一重算三版本",
    )
    label_freeze_actions = label_freeze_command.add_subparsers(
        dest="label_freeze_action", required=True
    )

    def add_freeze_input_arguments(
        command: ArgumentParser, *, include_frozen_at: bool
    ) -> None:
        command.add_argument(
            "--pool-root",
            type=Path,
            default=freeze_pool_root_default,
            help="候选池根目录（含 pool/pool.json）",
        )
        command.add_argument(
            "--question-root",
            type=Path,
            default=Path("data/retrieval"),
            help="题库根目录",
        )
        command.add_argument(
            "--chunks",
            type=Path,
            default=PROJECT_ROOT / "corpus" / "chunks.jsonl",
            help="当前块库 JSONL",
        )
        command.add_argument(
            "--base-annotation",
            type=Path,
            default=freeze_pool_root_default
            / "annotations"
            / "review-v0002.json",
            help="v2 基础标注快照",
        )
        command.add_argument(
            "--confirmed-cases",
            type=Path,
            default=freeze_pool_root_default / "inputs" / "confirmed-cases.json",
            help="T15 用户已确认判例",
        )
        command.add_argument(
            "--confirmed-annotation",
            type=Path,
            default=freeze_pool_root_default
            / "annotations"
            / "review-v0003.json",
            help="T15 独立修订标注快照",
        )
        command.add_argument(
            "--review-root",
            type=Path,
            default=(
                Path("data")
                / "retrieval"
                / "evidence-review-pilot-v1"
            ),
            help="T16 逐项复核根目录（含 splits/<split>/review_state.json）",
        )
        command.add_argument(
            "--split",
            default="dev",
            help="划分名称",
        )
        command.add_argument(
            "--output-root",
            type=Path,
            default=freeze_root_default,
            help="不可变冻结产物输出根目录",
        )
        command.add_argument(
            "--evidence-package",
            type=Path,
            default=None,
            help=(
                "固定排名证据包，用于缺审时定位受影响配置；"
                "pilot 配置默认使用 pilot 证据包，formal 配置默认不加载"
            ),
        )
        command.add_argument(
            "--source-profile",
            choices=("pilot", "formal"),
            default="pilot",
            help="冻结配置：pilot 用于试验池，formal 用于正式开发/验证划分",
        )
        command.add_argument(
            "--skip-confirmed-cases",
            action="store_true",
            help=(
                "没有 T15 用户确认判例时跳过判例输入；"
                "仅用于正式开发/验证划分，不得把空判例写成已确认"
            ),
        )
        if include_frozen_at:
            command.add_argument(
                "--frozen-at",
                default=None,
                help="可选：显式指定冻结时间；默认沿用复核状态更新时间",
            )

    label_freeze_freeze = label_freeze_actions.add_parser(
        "freeze",
        help="核验输入、合并判例与 AI 复核并写出不可变冻结标注",
    )
    add_freeze_input_arguments(
        label_freeze_freeze, include_frozen_at=True
    )
    label_freeze_freeze.add_argument(
        "--annotation-version",
        type=int,
        default=4,
        help="冻结标注版本号",
    )

    label_freeze_resume = label_freeze_actions.add_parser(
        "resume",
        help="补审后重新读取状态续跑；仍缺项时列出受影响题、块和配置",
    )
    add_freeze_input_arguments(
        label_freeze_resume, include_frozen_at=True
    )
    label_freeze_resume.add_argument(
        "--annotation-version",
        type=int,
        default=4,
        help="冻结标注版本号",
    )

    label_freeze_verify = label_freeze_actions.add_parser(
        "verify",
        help="按原冻结时间重建并核对不可变产物、摘要和来源版本",
    )
    add_freeze_input_arguments(
        label_freeze_verify, include_frozen_at=False
    )
    label_freeze_verify.add_argument(
        "--annotation-version",
        type=int,
        default=4,
        help="冻结标注版本号",
    )
    label_freeze_verify.add_argument(
        "--allow-legacy-split-wording",
        action="store_true",
        help="允许精确匹配正式验证集冻结产物中的已知旧文案",
    )

    label_freeze_rescore = label_freeze_actions.add_parser(
        "rescore",
        help="固定排名对照 v2、T15 修订版和合并冻结版，重算 12 组 × 12 题及 66 对方案",
    )
    label_freeze_rescore.add_argument(
        "--evidence-package",
        type=Path,
        default=freeze_evidence_default,
        help="含固定 12 组排名的证据包",
    )
    label_freeze_rescore.add_argument(
        "--v2-annotation",
        type=Path,
        default=freeze_pool_root_default
        / "annotations"
        / "review-v0002.json",
        help="v2 原始标注",
    )
    label_freeze_rescore.add_argument(
        "--v3-annotation",
        type=Path,
        default=freeze_pool_root_default
        / "annotations"
        / "review-v0003.json",
        help="T15 仅修两项的 v3 标注",
    )
    label_freeze_rescore.add_argument(
        "--merged-annotation",
        type=Path,
        default=freeze_root_default
        / "annotations"
        / "review-v0004.json",
        help="T18 合并冻结标注",
    )
    label_freeze_rescore.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "label-freeze-reports",
        help="重算报告输出根目录",
    )
    label_freeze_rescore.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="可选：另写紧凑摘要 JSON 的路径",
    )
    label_freeze_rescore.add_argument(
        "--stage",
        default="pilot",
        help="评分阶段（pilot/dev/validation）",
    )
    label_freeze_rescore.add_argument(
        "--skip-repeat-check",
        action="store_true",
        help="跳过重复重算一致性检查",
    )

    label_freeze_baseline = label_freeze_actions.add_parser(
        "baseline",
        help="由候选池 initial_facets 生成正式流程的基础标注快照",
    )
    label_freeze_baseline.add_argument(
        "--pool-root",
        type=Path,
        required=True,
        help="候选池根目录（含 pool/pool.json）",
    )
    label_freeze_baseline.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="基础标注输出根目录；省略时写到候选池根目录",
    )
    label_freeze_baseline.add_argument(
        "--question-root",
        type=Path,
        default=None,
        help="可选：题库根目录，用于核对候选池题目快照",
    )
    label_freeze_baseline.add_argument(
        "--split",
        default="dev",
        help="划分名称",
    )
    label_freeze_baseline.add_argument(
        "--annotation-version",
        type=int,
        default=1,
        help="基础标注版本号",
    )
    label_freeze_baseline.add_argument(
        "--generated-at",
        default=None,
        help="可选：显式指定生成时间",
    )

    label_freeze_versions = label_freeze_actions.add_parser(
        "versions", help="列出输出目录中已冻结的标注版本"
    )
    label_freeze_versions.add_argument(
        "--output-root",
        type=Path,
        default=freeze_root_default,
        help="不可变冻结产物根目录",
    )

    score_report_command = commands.add_parser(
        "score-report",
        help="按统一已审池重放留存排名，生成逐题明细、汇总与配对报告",
    )
    score_report_command.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="检索批次目录（含 summary.json），可重复指定多个配置",
    )
    score_report_command.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    score_report_command.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="已导出的已审池 JSON；省略时从 --review-root 读取",
    )
    score_report_command.add_argument(
        "--review-root",
        type=Path,
        default=DEFAULT_REVIEW_ROOT,
        help="候选池、审核状态与标注版本根目录",
    )
    score_report_command.add_argument(
        "--annotation-version",
        type=int,
        default=None,
        help="从 review root 读取指定标注快照，如 2",
    )
    score_report_command.add_argument(
        "--stage",
        choices=("pilot", "dev", "validation"),
        required=True,
        help="报告所属阶段：试验、开发或独立验证",
    )
    score_report_command.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "retrieval-reports",
        help="不可变报告目录根路径",
    )
    score_report_command.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可选：把完整报告写到指定文件，而不是不可变目录",
    )

    pilot_matrix_command = commands.add_parser(
        "pilot-matrix",
        help="核对 12 题×12 配置的 144 组合、候选池、盲审门禁与统一评分",
    )
    pilot_matrix_command.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="试验配置运行目录，可重复指定 12 个",
    )
    pilot_matrix_command.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    pilot_matrix_command.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="已导出的标注快照；省略时读取 review-root/current_annotations.json",
    )
    pilot_matrix_command.add_argument(
        "--review-root",
        type=Path,
        default=Path("data/retrieval/review-pilot-v4"),
        help="候选池与标注版本根目录",
    )
    pilot_matrix_command.add_argument(
        "--snapshot-root",
        type=Path,
        default=None,
        help="可选：解析相对改写快照路径的根目录（证据包根目录）",
    )
    pilot_matrix_command.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "pilot-matrix-reports",
        help="不可变试验矩阵报告输出根目录",
    )

    pilot_evidence_command = commands.add_parser(
        "pilot-evidence",
        help="构建、校验与重放紧凑的 12 题试验矩阵证据包",
    )
    evidence_actions = pilot_evidence_command.add_subparsers(
        dest="evidence_action", required=True
    )
    evidence_build = evidence_actions.add_parser(
        "build", help="打包 12 配置运行、题目、改写快照与盲审材料"
    )
    evidence_build.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="试验配置运行目录，可重复指定 12 个",
    )
    evidence_build.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval"),
        help="题库根目录",
    )
    evidence_build.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="已导出的标注快照；省略时读取 review-root 当前标注",
    )
    evidence_build.add_argument(
        "--review-root",
        type=Path,
        default=Path("data/retrieval/review-pilot-v4"),
        help="候选池与标注版本根目录",
    )
    evidence_build.add_argument(
        "--rewrite-root",
        type=Path,
        default=None,
        help="可选：包含改写运行目录的根目录（如 runs/retrieval/rewrites）",
    )
    evidence_build.add_argument(
        "--output",
        type=Path,
        default=Path("data/retrieval/pilot-evidence"),
        help="证据包输出目录",
    )
    evidence_build.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的非空证据包目录",
    )
    evidence_verify = evidence_actions.add_parser(
        "verify", help="校验证据包文件哈希并重算报告 ID"
    )
    evidence_verify.add_argument(
        "package",
        nargs="?",
        type=Path,
        default=Path("data/retrieval/pilot-evidence"),
        help="证据包目录",
    )
    evidence_replay = evidence_actions.add_parser(
        "replay", help="仅凭证据包重放并写出试验矩阵报告"
    )
    evidence_replay.add_argument(
        "package",
        nargs="?",
        type=Path,
        default=Path("data/retrieval/pilot-evidence"),
        help="证据包目录",
    )
    evidence_replay.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "pilot-matrix-reports",
        help="不可变试验矩阵报告输出根目录",
    )

    formal_evidence_command = commands.add_parser(
        "formal-evidence",
        help="正式开发/验证集证据包的预检、构建、校验与重放",
    )
    formal_actions = formal_evidence_command.add_subparsers(
        dest="formal_action", required=True
    )
    formal_preflight = formal_actions.add_parser(
        "preflight",
        help="核对阶段配置、题目覆盖、P2 改写快照与重排来源",
    )
    formal_preflight.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval/dev"),
        help="题目目录或题库根目录",
    )
    formal_preflight.add_argument(
        "--rewrite-run-dir",
        type=Path,
        required=True,
        help="P2 改写运行目录",
    )
    formal_preflight.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="阶段计分运行目录，可重复指定",
    )
    formal_preflight.add_argument(
        "--stage",
        default="dev",
        help="证据阶段：dev 核对十二配置，validation 核对四配置与 P1-D 支持运行",
    )
    formal_preflight.add_argument(
        "--allow-non-formal",
        action="store_true",
        help="允许用于单元测试或演练的非正式小样本",
    )
    formal_build = formal_actions.add_parser(
        "build",
        help="生成正式证据包并自检",
    )
    formal_build.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="正式证据包输出目录",
    )
    formal_build.add_argument(
        "--question-root",
        type=Path,
        default=Path("data/retrieval/dev"),
        help="题目目录或题库根目录",
    )
    formal_build.add_argument(
        "--rewrite-run-dir",
        type=Path,
        required=True,
        help="P2 改写运行目录",
    )
    formal_build.add_argument(
        "--run",
        dest="run_dirs",
        action="append",
        type=Path,
        required=True,
        help="阶段计分运行目录，可重复指定；validation 阶段另加 P1-D 支持运行",
    )
    formal_build.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="冻结的阶段标注快照",
    )
    formal_build.add_argument(
        "--review-pool-root",
        type=Path,
        default=None,
        help="可选：开发集候选池根目录（打包其紧凑副本）",
    )
    formal_build.add_argument(
        "--approvals",
        type=Path,
        default=None,
        help="可选：实验批准记录路径",
    )
    formal_build.add_argument("--stage", default="dev")
    formal_build.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的非空证据包目录",
    )
    formal_build.add_argument(
        "--allow-formal-overwrite",
        action="store_true",
        help="显式允许替换已存在的正式证据包",
    )
    formal_build.add_argument(
        "--allow-non-formal",
        action="store_true",
        help="允许用于单元测试或演练的非正式小样本",
    )
    formal_verify = formal_actions.add_parser(
        "verify",
        help="校验证据包文件哈希、全量题数和重放报告 ID",
    )
    formal_verify.add_argument("package_dir", type=Path)
    formal_verify.add_argument(
        "--allow-non-formal",
        action="store_true",
        help="按非正式小样本校验证据包",
    )
    formal_replay = formal_actions.add_parser(
        "replay",
        help="仅凭证据包重放统一评分报告",
    )
    formal_replay.add_argument("package_dir", type=Path)
    formal_analyze = formal_actions.add_parser(
        "analyze",
        help="仅凭证据包生成四张实验卡的确定性分析汇总",
    )
    formal_analyze.add_argument("package_dir", type=Path)
    formal_analyze.add_argument("--output", type=Path, default=None)

    validation_plan_command = commands.add_parser(
        "validation-plan",
        help="构建和校验 T12 检索选型分析与 T13 独立验证冻结计划",
    )
    validation_actions = validation_plan_command.add_subparsers(
        dest="validation_action", required=True
    )
    validation_default_plan = (
        PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v1.json"
    )
    validation_default_manifest = (
        validation_default_plan.with_name(
            validation_default_plan.stem + ".manifest.json"
        )
    )
    validation_build = validation_actions.add_parser(
        "build", help="按已核实的 T11 与冻结标注生成不可变选型分析和验证计划"
    )
    validation_build.add_argument(
        "--output",
        type=Path,
        default=validation_default_plan,
        help="验证冻结计划输出路径",
    )
    validation_build.add_argument(
        "--manifest-output",
        type=Path,
        default=validation_default_manifest,
        help="验证冻结计划清单输出路径",
    )
    validation_build.add_argument(
        "--selection-output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "reports"
            / "t12-selection-analysis-v1.json"
        ),
        help="T12 选型分析输出路径",
    )
    validation_build.add_argument(
        "--formal-package",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "formal-dev-v1",
        help="T11 正式开发集证据包目录",
    )
    validation_build.add_argument(
        "--t11-analysis",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "reports"
            / "t11-formal-card-analysis-bdc8768dc6657e57.json"
        ),
        help="T11 四卡确定性分析 JSON",
    )
    validation_build.add_argument(
        "--label-freeze-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "label-freeze-formal-dev-v2"
        ),
        help="开发集冻结标注根目录",
    )
    validation_build.add_argument(
        "--bank-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "bank_manifest.json",
        help="冻结题库清单",
    )
    validation_build.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录",
    )
    validation_build.add_argument(
        "--generated-at",
        default=None,
        help="可选：显式指定生成时间；默认沿用已有计划时间或当前 UTC 时间",
    )
    validation_build.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机 reference/corpus/papers/text 存在并完整核对",
    )

    validation_verify = validation_actions.add_parser(
        "verify", help="核对计划字节、摘要、计划 ID、清单与当前输入重建一致性"
    )
    validation_verify.add_argument(
        "plan",
        nargs="?",
        type=Path,
        default=validation_default_plan,
        help="验证冻结计划路径",
    )
    validation_verify.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可选：验证冻结计划清单路径",
    )
    validation_verify.add_argument(
        "--formal-package",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "formal-dev-v1",
        help="T11 正式开发集证据包目录",
    )
    validation_verify.add_argument(
        "--t11-analysis",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "reports"
            / "t11-formal-card-analysis-bdc8768dc6657e57.json"
        ),
        help="T11 四卡确定性分析 JSON",
    )
    validation_verify.add_argument(
        "--label-freeze-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "label-freeze-formal-dev-v2"
        ),
        help="开发集冻结标注根目录",
    )
    validation_verify.add_argument(
        "--bank-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "bank_manifest.json",
        help="冻结题库清单",
    )
    validation_verify.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录",
    )
    validation_verify.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机 reference/corpus/papers/text 存在并完整核对",
    )

    validation_build_v2 = validation_actions.add_parser(
        "build-v2",
        help="按 VAL-050 题面纠错与 v2 题库生成不可变验证冻结计划 v2",
    )
    validation_build_v2.add_argument(
        "--source-plan",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "retrieval"
        / "validation-plan-v1.json",
        help="已冻结的 v1 验证计划",
    )
    validation_build_v2.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="可选：v1 验证计划清单",
    )
    validation_build_v2.add_argument(
        "--question-root-v1",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval",
        help="v1 题库根目录",
    )
    validation_build_v2.add_argument(
        "--question-root-v2",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "val-v2",
        help="v2 题库根目录",
    )
    validation_build_v2.add_argument(
        "--frozen-bank-manifest",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "frozen"
            / "retrieval-bank-v2"
            / "val.manifest.json"
        ),
        help="retrieval-bank-v2 冻结清单",
    )
    validation_build_v2.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v2.json"
        ),
        help="验证冻结计划 v2 输出路径",
    )
    validation_build_v2.add_argument(
        "--manifest-output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v2.manifest.json"
        ),
        help="验证冻结计划 v2 清单输出路径",
    )
    validation_build_v2.add_argument(
        "--generated-at",
        default=None,
        help="可选：显式指定生成时间",
    )
    validation_build_v2.add_argument(
        "--correction-time",
        default=None,
        help="可选：题面纠错记录时间",
    )
    validation_build_v2.add_argument(
        "--first-use-time",
        default=None,
        help="可选：VAL 首次使用时间；缺省读取记录文件",
    )
    validation_build_v2.add_argument(
        "--first-use-path",
        type=Path,
        default=None,
        help="VAL 首次使用时间记录文件；默认按项目根解析 runs/t13/first-use.txt",
    )
    validation_build_v2.add_argument(
        "--v1-run-root",
        default=None,
        help="v1 原始运行根目录；默认按项目根解析 runs/t13",
    )
    validation_build_v2.add_argument(
        "--v2-run-root",
        default=None,
        help="v2 原始运行根目录；默认按项目根解析 runs/t13-v2",
    )
    validation_build_v2.add_argument(
        "--rerank-cache-root",
        default=None,
        help="重排冻结缓存目录；默认按项目根解析 runs/t13/cache/rerank",
    )
    validation_build_v2.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="项目根目录，用于相对路径解析",
    )
    validation_build_v2.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录，用于 v1 源计划校验",
    )
    validation_build_v2.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机论文正文存在并完整核对",
    )
    validation_build_v2.add_argument(
        "--skip-source-verify",
        action="store_true",
        help="跳过对 v1 源计划的完整重建校验（仅用于测试/诊断）",
    )

    validation_verify_v2 = validation_actions.add_parser(
        "verify-v2",
        help="核对验证冻结计划 v2 字节、摘要、清单与重建一致性",
    )
    validation_verify_v2.add_argument(
        "plan",
        nargs="?",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v2.json"
        ),
        help="验证冻结计划 v2 路径",
    )
    validation_verify_v2.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可选：验证冻结计划 v2 清单路径",
    )
    validation_verify_v2.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="项目根目录，用于相对路径解析",
    )
    validation_verify_v2.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录，用于 v1 源计划校验",
    )
    validation_verify_v2.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机论文正文存在并完整核对",
    )
    validation_verify_v2.add_argument(
        "--skip-source-verify",
        action="store_true",
        help="跳过对 v1 源计划的完整重建校验（仅用于测试/诊断）",
    )

    validation_build_v3 = validation_actions.add_parser(
        "build-v3",
        help="按 VAL-029 要点拆分与 v3 题库生成不可变验证冻结计划 v3",
    )
    validation_build_v3.add_argument(
        "--source-plan",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "retrieval"
        / "validation-plan-v2.json",
        help="已冻结的 v2 验证计划",
    )
    validation_build_v3.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="可选：v2 验证计划清单",
    )
    validation_build_v3.add_argument(
        "--question-root-v1",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval",
        help="v1 题库根目录",
    )
    validation_build_v3.add_argument(
        "--question-root-v2",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "val-v2",
        help="v2 题库根目录",
    )
    validation_build_v3.add_argument(
        "--question-root-v3",
        type=Path,
        default=PROJECT_ROOT / "data" / "retrieval" / "val-v3",
        help="v3 题库根目录",
    )
    validation_build_v3.add_argument(
        "--frozen-bank-v2-manifest",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "frozen"
            / "retrieval-bank-v2"
            / "val.manifest.json"
        ),
        help="retrieval-bank-v2 冻结清单",
    )
    validation_build_v3.add_argument(
        "--frozen-bank-v3-manifest",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "frozen"
            / "retrieval-bank-v3"
            / "val.manifest.json"
        ),
        help="retrieval-bank-v3 冻结清单",
    )
    validation_build_v3.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v3.json"
        ),
        help="验证冻结计划 v3 输出路径",
    )
    validation_build_v3.add_argument(
        "--manifest-output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v3.manifest.json"
        ),
        help="验证冻结计划 v3 清单输出路径",
    )
    validation_build_v3.add_argument(
        "--generated-at",
        default=None,
        help="可选：显式指定生成时间",
    )
    validation_build_v3.add_argument(
        "--revision-time",
        default=None,
        help="可选：v3 题面修订记录时间",
    )
    validation_build_v3.add_argument(
        "--first-use-time",
        default=None,
        help="可选：VAL 首次使用时间；缺省读取 v2 计划或记录文件",
    )
    validation_build_v3.add_argument(
        "--first-use-path",
        type=Path,
        default=None,
        help="VAL 首次使用时间记录文件；默认按项目根解析 runs/t13/first-use.txt",
    )
    validation_build_v3.add_argument(
        "--v1-run-root",
        default=None,
        help="v1 原始运行根目录；默认按项目根解析 runs/t13",
    )
    validation_build_v3.add_argument(
        "--v2-run-root",
        default=None,
        help="v2 原始运行根目录；默认按项目根解析 runs/t13-v2",
    )
    validation_build_v3.add_argument(
        "--v3-run-root",
        default=None,
        help="v3 原始运行根目录；默认按项目根解析 runs/t13-v3",
    )
    validation_build_v3.add_argument(
        "--rerank-cache-root",
        default=None,
        help="重排冻结缓存目录；默认按项目根解析 runs/t13/cache/rerank",
    )
    validation_build_v3.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="项目根目录，用于相对路径解析",
    )
    validation_build_v3.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录，用于 v2/v1 源计划校验",
    )
    validation_build_v3.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机论文正文存在并完整核对",
    )
    validation_build_v3.add_argument(
        "--skip-source-verify",
        action="store_true",
        help="跳过对 v2/v1 源计划的完整重建校验（仅用于测试/诊断）",
    )

    validation_verify_v3 = validation_actions.add_parser(
        "verify-v3",
        help="核对验证冻结计划 v3 字节、摘要、清单与重建一致性",
    )
    validation_verify_v3.add_argument(
        "plan",
        nargs="?",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "retrieval"
            / "validation-plan-v3.json"
        ),
        help="验证冻结计划 v3 路径",
    )
    validation_verify_v3.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可选：验证冻结计划 v3 清单路径",
    )
    validation_verify_v3.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="项目根目录，用于相对路径解析",
    )
    validation_verify_v3.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="语料与配置根目录，用于 v2/v1 源计划校验",
    )
    validation_verify_v3.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机论文正文存在并完整核对",
    )
    validation_verify_v3.add_argument(
        "--skip-source-verify",
        action="store_true",
        help="跳过对 v2/v1 源计划的完整重建校验（仅用于测试/诊断）",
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
    if args.command == "check-evidence":
        from myagent.facet_eval import inspect_question

        try:
            inspect_question(args.question)
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        return 0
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
    if args.command == "questions":
        return _run_questions(args, parser)
    if args.command == "retrieve-batch":
        return _run_retrieve_batch(args, parser)
    if args.command == "rerank-batch":
        return _run_rerank_batch(args, parser)
    if args.command == "rerank-validate":
        return _run_rerank_validate(args, parser)
    if args.command == "rewrite-batch":
        return _run_rewrite_batch(args, parser)
    if args.command == "compare-rewrites":
        return _run_compare_rewrites(args, parser)
    if args.command == "bge-smoke":
        return _run_bge_smoke(args, parser)
    if args.command == "review-pool":
        return _run_review_pool(args, parser)
    if args.command == "evidence-review":
        return _run_evidence_review(args, parser)
    if args.command == "label-corrections":
        return _run_label_corrections(args, parser)
    if args.command == "label-freeze":
        return _run_label_freeze(args, parser)
    if args.command == "score-report":
        return _run_score_report(args, parser)
    if args.command == "pilot-matrix":
        return _run_pilot_matrix(args, parser)
    if args.command == "pilot-evidence":
        return _run_pilot_evidence(args, parser)
    if args.command == "formal-evidence":
        return _run_formal_evidence(args, parser)
    if args.command == "validation-plan":
        return _run_validation_plan(args, parser)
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
    if args.top_k < 1 or args.top_k > 5:
        parser.error("top-k 必须在 1～5 之间")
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

    if retriever is not None:
        chat_retriever = retriever
    else:
        from myagent.retrieval_strategy import StrategyRetriever

        try:
            chat_retriever = StrategyRetriever(
                strategy=args.strategy,
                dense_dir=args.dense_dir,
                model_dir=args.model_dir,
                reranker_model_dir=args.reranker_model_dir,
                config_path=args.config,
                index_path=args.index,
                manifest_path=args.index_manifest,
                chunks_path=args.chunks,
                chunks_manifest_path=args.chunks_manifest,
                chunk_config_path=args.chunk_config,
                metadata_path=args.metadata,
                text_dir=args.text_dir,
            )
        except ValueError as error:
            parser.error(str(error))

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
            top_k=args.top_k,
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
            top_k=args.top_k,
        )
    except (SessionStoreError, TraceStoreError) as error:
        print(f"存档错误：{error}", file=error_stream)
        return 1
    if result["status"] == "error":
        print(format_chat_error(result), file=error_stream)
        return 1
    print(format_chat_result(result), file=output_stream)
    return 0


def _run_questions(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.question_bank import (
        QuestionBankError,
        freeze_split,
        load_split_questions,
        validate_split,
    )
    from myagent.corpus import write_json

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


def _store_options(args: Namespace) -> dict:
    return {
        "chunks_path": args.chunks,
        "manifest_path": args.chunks_manifest,
        "config_path": args.chunk_config,
        "metadata_path": args.metadata,
        "text_dir": args.text_dir,
    }


def _run_vector_search(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.hybrid import CANDIDATES, PaperRetriever

    limit = args.limit or 5
    if limit > CANDIDATES:
        parser.error(f"向量与混合检索最多返回 {CANDIDATES} 个候选")
    bm25_options = None
    if args.mode == "hybrid":
        bm25_options = {
            "index_path": args.index, "manifest_path": args.index_manifest,
            "config_path": args.config,
        }
    try:
        retriever = PaperRetriever(
            args.dense_dir,
            _store_options(args),
            model_dir=args.model_dir,
        )
        result = retriever.search_timed(
            args.query,
            bm25_options=bm25_options,
        )
        hits = result["hits"]
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error) as error:
        parser.error(str(error))
    print(f"{args.mode} 检索：{args.query}")
    timings = result["timings"]
    timing_labels = (
        ("query_tokenize_ms", "查询分词"),
        ("query_encode_ms", "查询编码"),
        ("dense_search_ms", "FAISS 搜索"),
        ("bm25_search_ms", "BM25 搜索"),
        ("fusion_ms", "RRF 融合"),
        ("total_query_ms", "总计"),
    )
    timing_parts = [
        f"{label} {timings[key]:.3f} ms"
        for key, label in timing_labels
        if key in timings
    ]
    print("在线耗时：" + "，".join(timing_parts))
    if args.mode == "hybrid":
        print(f"执行状态：{result.get('status', 'unknown')}")
        channel_status = result.get("channel_status", {})
        for source in ("bm25", "dense"):
            item = channel_status.get(source, {})
            line = (
                f"  通道 {source}：{item.get('status', 'unknown')}"
            )
            if item.get("candidate_count") is not None:
                line += f"，候选 {item['candidate_count']}"
            if item.get("error"):
                line += f"，错误：{item['error']}"
            print(line)
        fusion = result.get("fusion", {})
        print(
            f"RRF：k={fusion.get('rrf_k', 60)}，"
            f"完整并集 {len(fusion.get('union', []))} 块，"
            f"保留前20 {len(fusion.get('top20', []))} 块，"
            f"截断 {len(fusion.get('truncated', []))} 块；"
            f"同分规则：{fusion.get('tie_breaking', '')}"
        )
    for hit in hits[:limit]:
        if args.mode == "hybrid":
            ranks = hit.get("channel_ranks", {})
            contributions = hit.get("channel_contributions", {})
            detail = "，".join(
                (
                    f"{source} 第 {ranks[source]} 名"
                    f"（贡献 {contributions[source]:.9f}）"
                    if ranks.get(source) is not None
                    else f"{source} 缺席（贡献 0）"
                )
                for source in ("dense", "bm25")
            )
            print(
                f"{hit['rank']}. RRF={hit['fusion_score']:.9f}"
                f"（{detail}）"
            )
        else:
            ranks = "，".join(
                f"{source} 第 {rank} 名"
                for source, rank in hit["ranks"].items()
            )
            print(f"{hit['rank']}. score={hit['score']:.6f}（{ranks}）")
        print(f"   chunk_id：{hit['chunk_id']}")
        print(f"   {hit['paper_id']} 第 {hit['line_start']}-{hit['line_end']} 行")
        print(f"   {hit['text'][:320]}")
    return 0


def _run_search(args: Namespace, parser: ArgumentParser) -> int:
    if args.mode in ("dense", "hybrid"):
        return _run_vector_search(args, parser)
    if args.mode == "bm25":
        return _run_bm25_search(args, parser)
    try:
        limit = 10 if args.limit is None else args.limit
        hits = search_papers(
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
    if args.method == "dense":
        from myagent.vector_store import build_index

        try:
            report = build_index(
                args.dense_dir,
                _store_options(args),
                model_dir=args.model_dir,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.error(str(error))
        index = report["index"]
        timings = report["timings"]
        truncation = report["truncation"]
        checkpoint = report["checkpoint"]
        print(
            f"Dense 索引构建完成：{report['chunk_count']} × "
            f"{index['dimension']}，FAISS IndexFlatIP"
        )
        print(
            f"索引文件：{display_path(Path(index['path']))}"
            f"（{index['file_bytes']} 字节；"
            f"向量 {index['vector_bytes']} 字节）"
        )
        print(f"版本指纹：{report['version_sha256']}")
        print(
            "耗时："
            f"快照 {timings['snapshot_seconds']:.3f} 秒，"
            f"模型加载 {timings['model_load_seconds']:.3f} 秒，"
            f"编码 {timings['encode_seconds']:.3f} 秒，"
            f"建索引 {timings['index_build_seconds']:.3f} 秒，"
            f"发布 {timings['publish_seconds']:.3f} 秒，"
            f"总计 {timings['total_seconds']:.3f} 秒"
        )
        print(
            f"输入：最长 {truncation['max_observed_tokens']} tokens，"
            f"上限 {truncation['max_length']}，"
            f"截断 {truncation['truncated_count']} 块"
        )
        print(
            f"检查点：{checkpoint['batch_count']} 批，"
            f"本次编码 {checkpoint['encoded_chunks']} 块，"
            f"复用 {checkpoint['reused_chunks']} 块"
        )
        print(
            "资源：峰值常驻内存 "
            f"{report['resources']['peak_working_set_bytes'] / (1024 * 1024):.1f} MiB"
        )
        return 0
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


def _run_retrieve_batch(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.dense_batch import (
        format_dense_batch_summary,
        run_dense_batch,
    )
    from myagent.hybrid_batch import (
        format_hybrid_batch_summary,
        run_hybrid_batch,
    )
    from myagent.retrieval_batch import (
        format_batch_summary,
        run_bm25_batch,
    )

    if args.protocol == "P2" and args.rewrite_run_dir is None:
        parser.error("P2 检索必须指定 --rewrite-run-dir")
    if args.protocol == "P1" and args.rewrite_run_dir is not None:
        parser.error("--rewrite-run-dir 只能与 --protocol P2 一起使用")
    try:
        common = {
            "questions_dir": args.questions_dir,
            "split": args.split,
            "from_id": args.from_id,
            "to_id": args.to_id,
            "output_dir": args.output_dir,
            "chunks_path": args.chunks,
            "chunks_manifest_path": args.chunks_manifest,
            "chunk_config_path": args.chunk_config,
            "metadata_path": args.metadata,
            "text_dir": args.text_dir,
        }
        if args.method == "dense":
            summary = run_dense_batch(
                **common,
                dense_dir=args.dense_dir,
                model_dir=args.model_dir,
                protocol=args.protocol,
                rewrite_run_dir=args.rewrite_run_dir,
            )
        elif args.method == "hybrid":
            summary = run_hybrid_batch(
                **common,
                dense_dir=args.dense_dir,
                model_dir=args.model_dir,
                config_path=args.config,
                index_path=args.index,
                manifest_path=args.index_manifest,
                protocol=args.protocol,
                rewrite_run_dir=args.rewrite_run_dir,
            )
        else:
            summary = run_bm25_batch(
                **common,
                config_path=args.config,
                index_path=args.index,
                manifest_path=args.index_manifest,
                protocol=args.protocol,
                rewrite_run_dir=args.rewrite_run_dir,
            )
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.error(str(error))
    if args.method == "dense":
        print(format_dense_batch_summary(summary))
    elif args.method == "hybrid":
        print(format_hybrid_batch_summary(summary))
    else:
        print(format_batch_summary(summary))
    return 0 if summary["failed"] == 0 and summary["pending"] == 0 else 1


def _run_rerank_batch(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.rerank import CrossEncoderReranker
    from myagent.rerank_batch import (
        format_rerank_summary,
        run_rerank_batches,
    )

    try:
        reranker = CrossEncoderReranker(
            args.model_dir,
            precision=args.precision,
            max_length=args.max_length,
            batch_size=args.batch_size,
            threads=args.threads,
            download_if_missing=args.download_model,
        )
        result = run_rerank_batches(
            source_run_dirs=args.run_dirs,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            cache_mode=args.cache_mode,
            reranker=reranker,
            chunks_path=args.chunks,
            from_id=args.from_id,
            to_id=args.to_id,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    for summary in result["runs"]:
        print(format_rerank_summary(summary))
        print()
    print(
        f"重排矩阵：{result['matrix_id']}；计划 {result['planned']}，"
        f"完成 {result['completed']}，空结果 {result['empty']}，"
        f"失败 {result['failed']}，待补 {result['pending']}"
    )
    print(f"矩阵文件：{display_path(Path(result['matrix_path']))}")
    return 0 if result["failed"] == 0 and result["pending"] == 0 else 1


def _run_rerank_validate(
    args: Namespace, parser: ArgumentParser
) -> int:
    import gc

    from myagent.rerank import CrossEncoderReranker
    from myagent.rerank_batch import compare_rerank_cache
    from myagent.rerank_validation import (
        check_batch_consistency,
        compare_score_runs,
        load_validation_pairs,
        run_truncation_probe,
        validation_environment,
    )

    try:
        low = CrossEncoderReranker(
            args.model_dir,
            precision="int8",
            max_length=args.max_length,
            batch_size=args.batch_size,
            threads=args.threads,
            download_if_missing=args.download_model,
        )
        pairs = load_validation_pairs(
            args.run_dirs,
            question_id=args.question_id,
            chunks_path=args.chunks,
        )
        low_warmup = low.warmup()
        batch_consistency = check_batch_consistency(low, pairs)
        longest = max(pairs, key=lambda pair: len(pair["text"]))
        truncation = run_truncation_probe(
            low,
            query=longest["query"],
            document=longest["text"],
        )
        first_query = pairs[0]["query"]
        same_query_pairs = [
            pair for pair in pairs if pair["query"] == first_query
        ][:8]
        cache_candidates = [
            {
                "rank": rank,
                "chunk_id": pair["chunk_id"],
                "text": pair["text"],
                "text_chars": len(pair["text"]),
                "text_sha256": pair["text_sha256"],
            }
            for rank, pair in enumerate(same_query_pairs, start=1)
        ]
        cache_comparison = compare_rerank_cache(
            cache_candidates,
            query=first_query,
            reranker=low,
            cache_dir=args.cache_dir,
        )
        low_scores = low.score_pairs(pairs)["scores"]
        low_identity = dict(low.identity)

        precision_comparison: dict | None = None
        high_warmup: dict | None = None
        if args.compare_precision != "none":
            low.session = None
            gc.collect()
            high = CrossEncoderReranker(
                args.model_dir,
                precision=args.compare_precision,
                max_length=args.max_length,
                batch_size=args.batch_size,
                threads=args.threads,
                download_if_missing=args.download_model,
            )
            high_warmup = high.warmup()
            high_scores = high.score_pairs(pairs)["scores"]
            precision_comparison = compare_score_runs(
                pairs,
                low_scores=low_scores,
                high_scores=high_scores,
                low_identity=low_identity,
                high_identity=dict(high.identity),
            )

        report = {
            "schema_version": 1,
            "question_id": args.question_id,
            "pairs": [
                {
                    "query": pair["query"],
                    "chunk_id": pair["chunk_id"],
                    "text_sha256": pair["text_sha256"],
                    "source_run_id": pair.get("source_run_id"),
                    "source_protocol": pair.get("source_protocol"),
                }
                for pair in pairs
            ],
            "warmup": {
                "int8": low_warmup,
                "high_precision": high_warmup,
            },
            "batch_vs_single": batch_consistency,
            "truncation_probe": truncation,
            "cache_comparison": cache_comparison,
            "precision_comparison": precision_comparison,
            "environment": validation_environment(),
            "checks": {
                "batch_scores_match_single": batch_consistency[
                    "max_score_abs_difference"
                ]
                <= 1e-5,
                "batch_order_matches_single": batch_consistency[
                    "rank_order_equal"
                ],
                "truncation_is_finite": truncation["score_finite"],
                "cache_ranking_identical": cache_comparison[
                    "ranking_identical"
                ],
                "cache_top5_identical": cache_comparison[
                    "top5_identical"
                ],
                "high_precision_compared": precision_comparison
                is not None,
            },
        }
        report["status"] = (
            "passed" if all(report["checks"].values()) else "failed"
        )
        from myagent.corpus import write_json

        write_json(args.output, report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"重排验收：{report['status']}")
    print(
        f"配对 {len(pairs)}；批量/逐对最大分差 "
        f"{batch_consistency['max_score_abs_difference']:.9f}"
    )
    print(
        "缓存排序一致："
        f"{cache_comparison['ranking_identical']}；"
        "前五一致："
        f"{cache_comparison['top5_identical']}"
    )
    if precision_comparison is not None:
        print(
            "INT8/高精度最大分差："
            f"{precision_comparison['max_score_abs_difference']:.9f}；"
            "前五集合一致："
            f"{precision_comparison['top5_set_equal']}"
        )
    print(f"验收报告：{display_path(args.output)}")
    return 0 if report["status"] == "passed" else 1


def _run_rewrite_batch(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.query_rewrite import (
        ModelConfigurationError,
        format_rewrite_summary,
        load_local_rewriter,
        load_rewriter_from_env,
        run_rewrite_batch,
    )

    try:
        if args.backend == "local-onnx":
            rewriter = load_local_rewriter(
                args.model_dir,
                download_if_missing=args.download_model,
                threads=args.threads,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            if args.download_model:
                parser.error(
                    "--download-model 只能与 --backend local-onnx 一起使用"
                )
            rewriter = load_rewriter_from_env()
        summary = run_rewrite_batch(
            questions_dir=args.questions_dir,
            split=args.split,
            from_id=args.from_id,
            to_id=args.to_id,
            output_dir=args.output_dir,
            rewriter=rewriter,
        )
    except (
        ModelConfigurationError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        parser.error(str(error))
    print(format_rewrite_summary(summary))
    return 0 if summary["failed"] == 0 and summary["pending"] == 0 else 1


def _run_compare_rewrites(
    args: Namespace, parser: ArgumentParser
) -> int:
    from myagent.query_rewrite import (
        compare_rewrite_runs,
        format_rewrite_comparison,
    )

    try:
        report = compare_rewrite_runs(
            args.p1_run,
            args.p2_run,
            output_path=args.output,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(format_rewrite_comparison(report))
    print(f"对照报告：{display_path(args.output)}")
    return 0 if report["retrieval_config_compatible"] else 1


def _run_bge_smoke(args: Namespace, parser: ArgumentParser) -> int:
    try:
        if args.assemble_parts:
            from myagent.bge import assemble_weight_parts

            stats = assemble_weight_parts(args.model_dir)
            print(
                f"权重分片重组校验通过：{stats['shard_count']} 片，"
                f"{stats['byte_count']} 字节，sha256={stats['sha256']}"
            )
        from myagent.bge_smoke import format_smoke_report, run_bge_smoke

        report = run_bge_smoke(
            model_dir=args.model_dir,
            question_path=args.question,
            chunks_path=args.chunks,
        )
        write_json(args.output, report)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))
    print(format_smoke_report(report))
    print(f"完整 JSON：{display_path(args.output)}")
    return 0


def _read_decision_file(path: Path) -> list[dict]:
    try:
        payload = strict_json_load(Path(path), "决策文件")
    except ValueError as error:
        raise ValueError(f"决策文件格式无效：{error}") from error
    if isinstance(payload, dict):
        payload = payload.get("decisions")
    if not isinstance(payload, list) or any(
        not isinstance(item, dict) for item in payload
    ):
        raise ValueError("决策文件必须是 JSON 数组或含 decisions 数组的对象")
    return payload


def _read_chunk_jsonl(path: Path) -> list[dict]:
    records = read_jsonl_objects(Path(path), "块文件")
    if not records:
        raise ValueError(f"块文件为空：{path}")
    return records


def _run_review_pool(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.review_pool import (
        accept_ai_reviews,
        accept_ai_without_human_review,
        add_equivalent_evidence,
        apply_ai_reviews,
        apply_human_reviews,
        build_blind_view,
        build_candidate_pool,
        build_review_queue_view,
        create_human_review_queue,
        export_reviewed_pool,
        label_with_ai_agent,
        load_annotation_version,
        screen_ai_reviews,
    )

    try:
        if args.review_action == "build":
            chunks = (
                _read_chunk_jsonl(args.chunks)
                if args.chunks is not None
                else None
            )
            pool = build_candidate_pool(
                run_dirs=args.run_dirs,
                question_root=args.question_root,
                output_root=args.output_root,
                chunks=chunks,
            )
            print(
                f"候选池 {pool['pool_version'][:12]}："
                f"{len(pool['questions'])} 题；"
                f"候选去重前 {sum(item['candidate_rows'] for item in pool['questions'].values())}，"
                f"去重后 {sum(item['deduplicated_candidates'] for item in pool['questions'].values())}，"
                f"池外初始正例 {sum(item['initial_positives_outside_pool'] for item in pool['questions'].values())}"
            )
            print(f"候选池文件：{display_path(args.output_root / 'pool' / 'pool.json')}")
            return 0
        if args.review_action == "ai-screen":
            summary = screen_ai_reviews(
                args.output_root,
                dense_dir=args.dense_dir,
            )
            print(
                f"AI 初筛处理 {summary['processed']}，新增 {summary['changed']}；"
                f"模型 {summary.get('semantic_model', {}).get('model')}；"
                f"阈值 {summary.get('thresholds', {})}；"
                f"状态 {summary.get('status_counts', {})}"
            )
            return 0
        if args.review_action == "ai-import":
            decisions = _read_decision_file(args.input)
            summary = apply_ai_reviews(args.output_root, decisions)
            print(
                f"导入 AI 初审 {summary['processed']}，新增 {summary['changed']}；"
                f"状态 {summary['status_counts']}"
            )
            return 0
        if args.review_action == "accept-ai":
            summary = accept_ai_reviews(
                args.output_root,
                reason=args.reason,
            )
            print(
                f"显式接受 AI 初筛 {summary['accepted_pairs']} 项"
                f"（正例 {summary['accepted_positive_pairs']}，"
                f"空集 {summary['accepted_empty_pairs']}）；"
                f"实际人审 {summary['actual_human_reviewed_pairs']}，"
                f"标注版本 v{summary['annotation_version']}"
            )
            return 0
        if args.review_action == "accept-ai-waiver":
            if not args.confirm:
                raise ValueError(
                    "accept-ai-waiver 必须显式传入 --confirm；"
                    "该操作不会把整批接受计作逐项人工复核"
                )
            summary = accept_ai_without_human_review(
                args.output_root,
                reviewer_id=args.reviewer_id,
                reason=args.reason,
                accepted_at=args.accepted_at,
            )
            print(
                f"整批弃核接受 AI {summary['accepted_pairs']} 项"
                f"（正例 {summary['accepted_positive_pairs']}，"
                f"空集 {summary['accepted_empty_pairs']}，"
                f"其中灰区按现有空 facets 接受 "
                f"{summary['uncertain_accepted_as_empty_pairs']}）；"
                f"实际人工审核仍为 "
                f"{summary['actual_human_reviewed_pairs']}，"
                f"标注版本 v{summary['annotation_version']}"
            )
            return 0
        if args.review_action == "ai-agent-label":
            if not args.confirm:
                raise ValueError(
                    "ai-agent-label 必须显式传入 --confirm；"
                    "该操作把 AI 标注与人工复核分开记录"
                )
            summary = label_with_ai_agent(
                args.output_root,
                _read_decision_file(args.input),
                reviewer_id=args.reviewer_id,
                policy=args.policy,
                labeled_at=args.labeled_at,
            )
            print(
                f"AI 标注 {summary['total_pairs']} 项"
                f"（逐项复核 {summary['reviewed_pairs']}，"
                f"接受高置信初筛 {summary['screen_accepted_pairs']}；"
                f"正例 {summary['positive_pairs']}，"
                f"空集 {summary['empty_pairs']}）；"
                f"实际人工审核仍为 0，"
                f"标注版本 v{summary['annotation_version']}"
            )
            return 0
        if args.review_action == "queue":
            result = create_human_review_queue(
                args.output_root,
                seed=args.seed,
                fraction=args.fraction,
                expand_fraction=args.expand_fraction,
            )
            sampling = result["sampling"]
            print(
                f"人工队列：争议 {sampling['dispute_count']}，"
                f"随机抽查 {sampling['sample_count']}，"
                f"合计 {result['stats']['queue_count']}；"
                f"种子 {sampling['seed']}"
            )
            return 0
        if args.review_action == "view":
            if args.queue:
                view = build_review_queue_view(
                    args.output_root, hide_ai=not args.include_ai
                )
            else:
                if not args.question:
                    raise ValueError("单题视图必须指定 --question")
                view = build_blind_view(
                    args.output_root,
                    args.question,
                    include_ai=args.include_ai,
                )
            if args.output is not None:
                write_json(args.output, view)
                print(
                    f"审核视图 {len(view['items'])} 项：{display_path(args.output)}"
                )
            else:
                print(
                    f"审核视图 {len(view['items'])} 项；"
                    "使用 --output 保存完整盲审 JSON。"
                )
            return 0
        if args.review_action == "record":
            decisions = _read_decision_file(args.input)
            summary = apply_human_reviews(
                args.output_root,
                decisions,
                agreement_threshold=args.agreement_threshold,
                min_sample_reviews=args.min_sample_reviews,
            )
            print(
                f"人工记录 {summary['processed']}；"
                f"实际人审 {summary['actual_human_reviewed_pairs']}，"
                f"抽查完成 {summary['completed_sample_pairs']}，"
                f"完全一致率 {summary['sample_agreement_rate']}；"
                f"系统性扩大复核 {summary['systematic_expansion_added']}"
            )
            return 0
        if args.review_action == "add-equivalent":
            chunks = (
                _read_chunk_jsonl(args.chunks)
                if args.chunks is not None
                else None
            )
            facets = [
                item.strip()
                for item in args.facets.split(",")
                if item.strip()
            ]
            result = add_equivalent_evidence(
                args.output_root,
                question_id=args.question,
                chunk_id=args.chunk_id,
                facets=facets,
                reviewer_id=args.reviewer_id,
                rationale=args.rationale,
                chunks=chunks,
            )
            print(
                f"等价证据 {'已更新' if result['changed'] else '无变化'}；"
                f"标注版本 v{result['annotation_version']}，"
                f"候选池 {result['pool_version'][:12]}"
            )
            return 0
        if args.review_action == "export":
            payload = export_reviewed_pool(
                args.output_root, version=args.version
            )
            if args.output is not None:
                write_json(args.output, payload)
                print(f"已审池：{display_path(args.output)}")
            else:
                print(
                    f"标注版本 v{payload['annotation_version']}；"
                    f"已审块 {sum(len(value) for value in payload['reviewed_pool'].values())}，"
                    f"待审块 {sum(len(value) for value in payload['pending'].values())}，"
                    f"争议块 {sum(len(value) for value in payload['disputed'].values())}"
                )
            return 0
        if args.review_action == "versions":
            directory = args.output_root / "annotations"
            files = sorted(directory.glob("review-v*.json"))
            if not files:
                print("尚无标注版本")
            for path in files:
                version = int(path.stem.split("-v")[-1])
                payload = load_annotation_version(args.output_root, version)
                print(
                    f"v{version}：{payload['reason']}；"
                    f"pool={payload['pool_version'][:12]}"
                )
            return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    parser.error(f"未知 review-pool 操作：{args.review_action}")
    return 2


def _read_evidence_list(
    path: Path, *, plural_key: str, singular_key: str
) -> list[dict]:
    try:
        payload = strict_json_load(Path(path), "证据列表")
    except ValueError as error:
        raise ValueError(f"JSON 文件格式无效：{path}（{error}）") from error
    if isinstance(payload, dict):
        for key in (plural_key, singular_key, "items"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or any(
        not isinstance(item, dict) for item in payload
    ):
        raise ValueError(
            f"文件必须是 JSON 数组或含 {plural_key} 数组的对象：{path}"
        )
    return payload


def _read_question_ids_file(path: Path) -> list[str]:
    try:
        payload = strict_json_load(Path(path), "题号列表")
    except ValueError as error:
        raise ValueError(f"JSON 文件格式无效：{path}（{error}）") from error
    if isinstance(payload, dict):
        for key in ("question_ids", "questions", "ids"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or any(
        not isinstance(item, str) for item in payload
    ):
        raise ValueError(
            f"题号文件必须是 JSON 字符串数组或含 question_ids 的对象：{path}"
        )
    return [item.strip() for item in payload if item.strip()]


def _run_evidence_review(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.evidence_review import (
        add_equivalent_evidence_proposals,
        apply_reusable_legacy_reviews,
        audit_legacy_annotations,
        export_blind_view,
        export_blind_batches,
        import_review_decisions,
        initialize_review,
        list_review_versions,
        resume_review,
        write_review_report,
    )

    try:
        if args.evidence_review_action == "init":
            summary = initialize_review(
                args.pool_root,
                args.output_root,
                split=args.split,
                question_root=args.question_root,
                chunks=args.chunks,
                reviewer_id=args.reviewer_id,
                model=args.model,
            )
            print(
                f"证据复核 {summary['split']}："
                f"分母 {summary['total_pairs']}，"
                f"支持 {summary['supported_pairs']}，"
                f"无支持 {summary['reviewed_no_support_pairs']}，"
                f"待判 {summary['unresolved_pairs']}，"
                f"待审 {summary['pending_pairs']}，"
                f"过期 {summary['stale_pairs']}；"
                f"复核版本 v{summary['review_version']}，"
                f"同步变化 {'是' if summary['state_changed'] else '否'}"
            )
            print(
                f"状态文件：{display_path(args.output_root / 'splits' / args.split / 'review_state.json')}"
            )
            return 0
        if args.evidence_review_action == "view":
            question_ids = None
            if args.questions_file is not None:
                if args.question is not None:
                    raise ValueError(
                        "--question 与 --questions-file 不能同时使用"
                    )
                question_ids = _read_question_ids_file(args.questions_file)
            view = export_blind_view(
                args.output_root,
                args.split,
                question_id=args.question,
                question_ids=question_ids,
                pending_only=args.pending_only,
                output=args.output,
            )
            item_count = len(view["items"])
            if args.output is not None:
                print(
                    f"盲审视图 {item_count} 项：{display_path(args.output)}"
                )
            else:
                print(
                    f"盲审视图 {item_count} 项；使用 --output 保存完整盲审 JSON"
                )
            return 0
        if args.evidence_review_action == "batches":
            result = export_blind_batches(
                args.output_root,
                args.split,
                output_dir=args.output_dir,
                batch_count=args.batch_count,
            )
            print(
                f"盲审批次 {result['batch_count']} 个："
                f"题目 {result['question_count']}，"
                f"题块对 {result['item_count']}；"
                f"输出 {display_path(Path(result['output_dir']))}"
            )
            for batch in result["batches"]:
                print(
                    f"- {batch['batch_id']}："
                    f"{batch['first_question_id']}～"
                    f"{batch['last_question_id']}，"
                    f"题目 {batch['question_count']}，"
                    f"项 {batch['item_count']}"
                )
            return 0
        if args.evidence_review_action == "audit-legacy":
            audit = audit_legacy_annotations(
                args.pool_root,
                output_root=args.output_root,
                split=args.split,
            )
            summary = audit["summary"]
            print(
                f"旧记录审计：共 {summary['total_pairs']} 项，"
                f"沿用初筛 {summary['legacy_screen_accepted']}，"
                f"旧逐项 {summary['legacy_adjudicated']}，"
                f"可复用 {summary['reusable']}，"
                f"需重审 {summary['new_review_required']}"
            )
            if args.apply_reusable:
                reused = apply_reusable_legacy_reviews(
                    args.output_root,
                    args.split,
                    pool_root=args.pool_root,
                    audit=audit,
                )
                print(
                    f"已复用合规旧记录 {reused['reused']} 项；"
                    f"复核版本 v{reused['review_version']}"
                )
            return 0
        if args.evidence_review_action == "import":
            decisions = _read_evidence_list(
                args.input, plural_key="decisions", singular_key="decision"
            )
            summary = import_review_decisions(
                args.output_root,
                args.split,
                decisions,
                reviewer_id=args.reviewer_id,
                model=args.model,
                dry_run=args.dry_run,
            )
            counts = summary["counts"]
            prefix = "预检逐项复核（未写入）" if args.dry_run else "导入逐项复核"
            print(
                f"{prefix} {summary['processed']} 项："
                f"新增/更新 {summary['changed']}，"
                f"无变化 {summary['unchanged']}，"
                f"批内重复 {summary['duplicate_ignored']}；"
                f"支持 {counts['supported_pairs']}，"
                f"无支持 {counts['reviewed_no_support_pairs']}，"
                f"待判 {counts['unresolved_pairs']}，"
                f"待审 {counts['pending_pairs']}，"
                f"过期 {counts['stale_pairs']}；"
                f"完成率 {counts['completed_review_coverage']:.2%}，"
                f"复核版本 v{summary['review_version']}"
            )
            return 0
        if args.evidence_review_action == "propose":
            proposals = _read_evidence_list(
                args.input,
                plural_key="proposals",
                singular_key="proposal",
            )
            confirmed = (
                _read_evidence_list(
                    args.confirmed_cases,
                    plural_key="confirmed_cases",
                    singular_key="confirmed_case",
                )
                if args.confirmed_cases is not None
                else None
            )
            summary = add_equivalent_evidence_proposals(
                args.output_root,
                args.split,
                proposals,
                reviewer_id=args.reviewer_id,
                confirmed_cases=confirmed,
            )
            line = (
                f"等价证据提案：共 {summary['total_proposals']} 项，"
                f"本次变化 {summary['changed']}，"
                f"提案版本 v{summary['version']}"
            )
            if summary["confirmed_case_summary"] is not None:
                confirmed_summary = summary["confirmed_case_summary"]
                line += (
                    f"；确认判例 {confirmed_summary['confirmed_cases']}，"
                    f"一致 {confirmed_summary['matches']}，"
                    f"差异 {confirmed_summary['differences']}"
                )
            print(line)
            return 0
        if args.evidence_review_action == "report":
            report = write_review_report(args.output_root, args.split)
            summary = report["summary"]
            print(
                f"复核报告：{summary['total_pairs']} 项，"
                f"完成 {summary['completed_review_pairs']}，"
                f"待判 {summary['unresolved_pairs']}，"
                f"待审 {summary['pending_pairs']}，"
                f"过期 {summary['stale_pairs']}，"
                f"改判 {summary['changed_from_v2_pairs']}，"
                f"等价提案 {summary['equivalent_evidence_proposals']}，"
                f"实际人工 0"
            )
            print(
                f"结果文档：{display_path(args.output_root / 'splits' / args.split / 'report.md')}；"
                f"JSON：{display_path(args.output_root / 'splits' / args.split / 'report.json')}"
            )
            return 0
        if args.evidence_review_action == "resume":
            summary = resume_review(args.output_root, args.split)
            print(
                f"断点恢复：待审 {len(summary['pending'])}，"
                f"过期 {len(summary['stale'])}，"
                f"待判 {len(summary['unresolved'])}，"
                f"复核版本 v{summary['review_version']}"
            )
            return 0
        if args.evidence_review_action == "versions":
            versions = list_review_versions(args.output_root, args.split)
            if not versions:
                print("尚无复核版本")
            for item in versions:
                counts = item.get("counts", {})
                print(
                    f"v{item['version']}：池 {str(item['pool_version'])[:12]}，"
                    f"完成 {counts.get('completed_review_pairs', 0)}/"
                    f"{counts.get('total_pairs', 0)}，{item.get('updated_at', '')}"
                )
            return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    parser.error(
        f"未知 evidence-review 操作：{args.evidence_review_action}"
    )
    return 2


def _run_label_corrections(
    args: Namespace, parser: ArgumentParser
) -> int:
    from myagent.pilot_label_corrections import (
        apply_confirmed_cases,
        compare_fixed_ranking_rescores,
        format_apply_result,
        format_confirmed_validation,
        format_rescore_result,
        load_json_object,
        validate_confirmed_cases,
        verify_confirmed_revision,
        write_rescore_results,
    )

    try:
        if args.correction_action == "verify":
            cases = load_json_object(args.input, "判例输入")
            base = load_json_object(
                args.base_annotation, "原标注"
            )
            if args.revised_annotation is not None:
                result = verify_confirmed_revision(
                    cases,
                    base_annotation=base,
                    revised_annotation=args.revised_annotation,
                    question_root=args.question_root,
                    chunks_path=args.chunks,
                    pool_path=args.pool,
                    paper_text_root=args.paper_text_root,
                    require_paper_text=args.require_paper_text,
                )
            else:
                result = validate_confirmed_cases(
                    cases,
                    base_annotation=base,
                    question_root=args.question_root,
                    chunks_path=args.chunks,
                    pool_path=args.pool,
                    paper_text_root=args.paper_text_root,
                    require_paper_text=args.require_paper_text,
                )
            print(format_confirmed_validation(result))
            return 0 if result.get("ok") else 2

        if args.correction_action == "apply":
            result = apply_confirmed_cases(
                args.input,
                base_annotation=args.base_annotation,
                question_root=args.question_root,
                chunks_path=args.chunks,
                pool_path=args.pool,
                paper_text_root=args.paper_text_root,
                require_paper_text=args.require_paper_text,
                output_path=args.output,
            )
            print(format_apply_result(result))
            return 0 if result.get("ok") else 2

        if args.correction_action == "rescore":
            cases = load_json_object(args.input, "判例输入")
            result = compare_fixed_ranking_rescores(
                args.evidence_package,
                base_annotation=args.base_annotation,
                revised_annotation=args.revised_annotation,
                cases_payload=cases,
            )
            written = write_rescore_results(
                result, output_root=args.output_root
            )
            print(format_rescore_result(result))
            print(
                f"重算报告：{display_path(written['comparison_path'])}"
            )
            print(
                f"结果说明：{display_path(written['results_path'])}"
            )
            print(
                f"文件清单：{display_path(written['manifest_path'])}"
            )
            return 0 if result["comparison"].get("all_ok") else 2
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2
    parser.error(
        f"未知 label-corrections 操作：{args.correction_action}"
    )
    return 2


def _run_label_freeze(
    args: Namespace, parser: ArgumentParser
) -> int:
    from myagent.label_freeze import (
        build_pool_baseline_annotation,
        build_frozen_annotation,
        format_freeze_result,
        format_verify_result,
        list_frozen_versions,
        read_frozen_timestamp,
        verify_frozen_artifacts,
        write_frozen_artifacts,
    )

    try:
        if args.label_freeze_action == "baseline":
            result = build_pool_baseline_annotation(
                args.pool_root,
                split=args.split,
                annotation_version=args.annotation_version,
                output_root=args.output_root,
                question_root=args.question_root,
                generated_at=args.generated_at,
            )
            print(
                f"基础标注 v{result['annotation_version']}："
                f"{result['question_count']} 题，"
                f"{result['pair_count']} 题块对，"
                f"初始正例 {result['positive_pairs']}，"
                f"空集 {result['non_positive_pairs']}"
            )
            print(f"标注文件：{display_path(Path(result['annotation_path']))}")
            print(
                f"当前标注：{display_path(Path(result['current_path']))}"
            )
            return 0

        if args.label_freeze_action in {"freeze", "resume", "verify"}:
            frozen_at = (
                getattr(args, "frozen_at", None)
                if args.label_freeze_action != "verify"
                else read_frozen_timestamp(args.output_root)
            )
            if args.label_freeze_action == "verify" and frozen_at is None:
                parser.error(
                    f"找不到已冻结产物或冻结时间：{args.output_root}"
                )
                return 2
            confirmed_cases = (
                None
                if args.skip_confirmed_cases
                else args.confirmed_cases
            )
            confirmed_annotation = (
                None
                if args.skip_confirmed_cases
                else args.confirmed_annotation
            )
            evidence_stage = (
                "pilot"
                if args.source_profile == "pilot"
                else (
                    "validation"
                    if args.split == "val"
                    else "dev"
                )
            )
            evidence_package = args.evidence_package
            if evidence_package is None and args.source_profile == "pilot":
                evidence_package = freeze_evidence_default
            result = build_frozen_annotation(
                pool_root=args.pool_root,
                question_root=args.question_root,
                chunks_path=args.chunks,
                base_annotation=args.base_annotation,
                confirmed_cases=confirmed_cases,
                confirmed_annotation=confirmed_annotation,
                review_root=args.review_root,
                split=args.split,
                annotation_version=args.annotation_version,
                frozen_at=frozen_at,
                evidence_package=evidence_package,
                evidence_stage=evidence_stage,
                source_profile=args.source_profile,
            )
            if args.label_freeze_action == "verify":
                verified = verify_frozen_artifacts(
                    result,
                    output_root=args.output_root,
                    allow_legacy_split_wording=(
                        args.allow_legacy_split_wording
                    ),
                )
                print(format_freeze_result(result))
                print(format_verify_result(verified))
                return 0 if verified["ok"] else 2
            written = write_frozen_artifacts(
                result, output_root=args.output_root
            )
            print(format_freeze_result(result, written))
            return 0 if result["ok"] and written["ok"] else 2

        if args.label_freeze_action == "rescore":
            from myagent.label_rescore import (
                build_label_freeze_rescore,
                format_rescore_result,
                write_label_rescore_results,
            )

            result = build_label_freeze_rescore(
                evidence_package=args.evidence_package,
                v2_annotation=args.v2_annotation,
                v3_annotation=args.v3_annotation,
                merged_annotation=args.merged_annotation,
                stage=args.stage,
                verify_repeatability=not args.skip_repeat_check,
            )
            written = write_label_rescore_results(
                result,
                output_root=args.output_root,
                summary_path=args.summary_output,
            )
            print(format_rescore_result(result))
            print(f"重算报告：{display_path(written['report_path'])}")
            print(f"结果说明：{display_path(written['markdown_path'])}")
            print(f"文件清单：{display_path(written['manifest_path'])}")
            if written.get("summary_path"):
                print(
                    f"紧凑摘要：{display_path(written['summary_path'])}"
                )
            return 0 if result["ok"] else 2

        if args.label_freeze_action == "versions":
            info = list_frozen_versions(args.output_root)
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0 if info.get("versions") else 2
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2
    parser.error(
        f"未知 label-freeze 操作：{args.label_freeze_action}"
    )
    return 2


def _run_score_report(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.scoring_report import (
        build_retrieval_report,
        format_retrieval_report,
        write_retrieval_report,
    )

    try:
        annotations = args.annotations
        if annotations is None:
            if args.annotation_version is not None:
                annotations = (
                    args.review_root
                    / "annotations"
                    / f"review-v{args.annotation_version:04d}.json"
                )
                if not annotations.is_file():
                    raise FileNotFoundError(
                        f"标注版本不存在：v{args.annotation_version}"
                    )
            else:
                candidates = (
                    args.review_root / "current_annotations.json",
                    args.review_root / "reviewed_pool.json",
                )
                annotations = next(
                    (path for path in candidates if path.is_file()), None
                )
                if annotations is None:
                    raise FileNotFoundError(
                        f"未找到当前已审池：{args.review_root}"
                    )
        report = build_retrieval_report(
            args.run_dirs,
            question_root=args.question_root,
            annotations=annotations,
            stage=args.stage,
        )
        written = write_retrieval_report(
            report,
            output_root=args.output_root,
            output=args.output,
        )
        print(format_retrieval_report(report))
        print(f"完整报告：{display_path(written['report_path'])}")
        print(f"报告清单：{display_path(written['manifest_path'])}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2


def _resolve_review_annotations(
    review_root: Path, annotations: Path | None
) -> Path:
    if annotations is not None:
        return annotations
    candidates = (
        review_root / "current_annotations.json",
        review_root / "reviewed_pool.json",
    )
    resolved = next(
        (path for path in candidates if path.is_file()), None
    )
    if resolved is None:
        raise FileNotFoundError(f"未找到当前已审池：{review_root}")
    return resolved


def _run_pilot_matrix(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.pilot_matrix import (
        build_pilot_matrix_report,
        format_pilot_matrix_report,
        write_pilot_matrix_report,
    )

    try:
        annotations = _resolve_review_annotations(
            args.review_root, args.annotations
        )
        report = build_pilot_matrix_report(
            args.run_dirs,
            question_root=args.question_root,
            annotations=annotations,
            review_root=args.review_root,
            snapshot_root=args.snapshot_root,
        )
        written = write_pilot_matrix_report(
            report,
            output_root=args.output_root,
        )
        print(format_pilot_matrix_report(report))
        print(f"完整报告：{display_path(written['report_path'])}")
        print(f"报告清单：{display_path(written['manifest_path'])}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2


def _run_pilot_evidence(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.pilot_evidence import (
        build_pilot_evidence_package,
        format_pilot_evidence_verification,
        replay_pilot_evidence,
        verify_pilot_evidence,
    )
    from myagent.pilot_matrix import (
        format_pilot_matrix_report,
        write_pilot_matrix_report,
    )

    try:
        if args.evidence_action == "build":
            annotations = _resolve_review_annotations(
                args.review_root, args.annotations
            )
            built = build_pilot_evidence_package(
                args.output,
                run_dirs=args.run_dirs,
                question_root=args.question_root,
                annotations=annotations,
                review_root=args.review_root,
                rewrite_root=args.rewrite_root,
                overwrite=args.overwrite,
            )
            print(f"证据包：{display_path(built['package_dir'])}")
            print(
                f"文件 {built['file_count']} 个，共 "
                f"{built['total_bytes']} 字节"
            )
            print(
                f"配置 {built['run_count']} 个，题目 "
                f"{built['question_count']} 道，改写运行 "
                f"{len(built['rewrite_run_ids'])} 个"
            )
            print(f"期望报告 ID：{built['expected_report_id']}")
            print("证据包自检：通过")
            return 0
        if args.evidence_action == "verify":
            verification = verify_pilot_evidence(args.package)
            print(format_pilot_evidence_verification(verification))
            return 0 if verification["ok"] else 1
        if args.evidence_action == "replay":
            report = replay_pilot_evidence(args.package)
            written = write_pilot_matrix_report(
                report,
                output_root=args.output_root,
            )
            print(format_pilot_matrix_report(report))
            print(f"完整报告：{display_path(written['report_path'])}")
            print(f"报告清单：{display_path(written['manifest_path'])}")
            return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2
    parser.error(f"未知 pilot-evidence 操作：{args.evidence_action}")
    return 2


def _run_formal_evidence(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.formal_evidence import (
        build_formal_evidence_package,
        format_formal_verification,
        format_preflight,
        preflight_formal_evidence,
        replay_formal_evidence,
        verify_formal_evidence,
    )

    try:
        if args.formal_action == "preflight":
            result = preflight_formal_evidence(
                args.run_dirs,
                question_root=args.question_root,
                rewrite_run_dir=args.rewrite_run_dir,
                stage=args.stage,
                formal=not args.allow_non_formal,
            )
            print(format_preflight(result))
            return 0 if result["ok"] else 1
        if args.formal_action == "build":
            built = build_formal_evidence_package(
                args.output_dir,
                run_dirs=args.run_dirs,
                question_root=args.question_root,
                annotations=args.annotations,
                rewrite_run_dir=args.rewrite_run_dir,
                review_pool_root=args.review_pool_root,
                approvals=args.approvals,
                stage=args.stage,
                overwrite=args.overwrite,
                formal=not args.allow_non_formal,
                allow_formal_overwrite=args.allow_formal_overwrite,
            )
            print(
                f"正式证据包：{display_path(Path(built['package_dir']))}"
            )
            print(
                f"题目 {built['question_count']} 道，"
                f"配置 {built['run_count']} 组，"
                f"文件 {built['file_count']} 个，"
                f"共 {built['total_bytes']} 字节"
            )
            print(f"期望报告 ID：{built['expected_report_id']}")
            print("证据包自检：通过")
            return 0
        if args.formal_action == "verify":
            result = verify_formal_evidence(
                args.package_dir,
                formal=not args.allow_non_formal,
            )
            print(format_formal_verification(result))
            return 0 if result["ok"] else 1
        if args.formal_action == "replay":
            report = replay_formal_evidence(args.package_dir)
            print(
                f"重放报告：{report.get('report_id')}；"
                f"配置 {len(report.get('configs') or [])}，"
                f"逐题 {len(report.get('question_results') or [])}"
            )
            return 0
        if args.formal_action == "analyze":
            from myagent.formal_evidence import (
                _normalize_stage,
                load_formal_manifest,
            )

            manifest = load_formal_manifest(args.package_dir)
            normalized_stage = _normalize_stage(
                manifest.get("stage") or "dev"
            )
            if normalized_stage == "validation":
                from myagent.validation_analysis import (
                    build_validation_analysis,
                )

                analysis = build_validation_analysis(args.package_dir)
                label = "验证集分析"
            else:
                from myagent.formal_analysis import build_formal_analysis

                analysis = build_formal_analysis(args.package_dir)
                label = "卡片分析"
            if args.output is not None:
                text = (
                    json.dumps(analysis, ensure_ascii=False, indent=2)
                    + "\n"
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    text, encoding="utf-8", newline="\n"
                )
                print(
                    f"{label}：{display_path(args.output)}；"
                    f"报告 {analysis.get('report_id')}"
                )
            else:
                print(
                    json.dumps(
                        analysis, ensure_ascii=False, indent=2
                    )
                )
            return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2
    parser.error(f"未知 formal-evidence 操作：{args.formal_action}")
    return 2


def _run_validation_plan(
    args: Namespace, parser: ArgumentParser
) -> int:
    from myagent.validation_plan import (
        build_validation_plan,
        format_build_result,
        format_verify_result,
        verify_validation_plan,
    )
    from myagent.validation_revision import (
        build_validation_plan_v2,
        build_validation_plan_v3,
        format_build_v2_result,
        format_build_v3_result,
        format_verify_v2_result,
        format_verify_v3_result,
        verify_validation_plan_v2,
        verify_validation_plan_v3,
    )

    try:
        if args.validation_action == "build":
            result = build_validation_plan(
                output_path=args.output,
                manifest_path=args.manifest_output,
                selection_output=args.selection_output,
                formal_package=args.formal_package,
                t11_analysis_path=args.t11_analysis,
                label_freeze_root=args.label_freeze_root,
                bank_manifest_path=args.bank_manifest,
                source_root=args.source_root,
                generated_at=args.generated_at,
                require_local_text=args.require_local_text,
            )
            print(format_build_result(result))
            return 0
        if args.validation_action == "verify":
            result = verify_validation_plan(
                args.plan,
                manifest_path=args.manifest,
                formal_package=args.formal_package,
                t11_analysis_path=args.t11_analysis,
                label_freeze_root=args.label_freeze_root,
                bank_manifest_path=args.bank_manifest,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
            )
            print(format_verify_result(result))
            return 0 if result["ok"] else 1
        if args.validation_action == "build-v2":
            result = build_validation_plan_v2(
                source_plan_path=args.source_plan,
                source_manifest_path=args.source_manifest,
                question_root_v1=args.question_root_v1,
                question_root_v2=args.question_root_v2,
                frozen_bank_v2_manifest_path=args.frozen_bank_manifest,
                output_path=args.output,
                manifest_path=args.manifest_output,
                generated_at=args.generated_at,
                correction_time=args.correction_time,
                first_use_time=args.first_use_time,
                first_use_path=args.first_use_path,
                v1_run_root=args.v1_run_root,
                v2_run_root=args.v2_run_root,
                rerank_cache_root=args.rerank_cache_root,
                project_root=args.project_root,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
                verify_source=not args.skip_source_verify,
            )
            print(format_build_v2_result(result))
            return 0
        if args.validation_action == "verify-v2":
            result = verify_validation_plan_v2(
                args.plan,
                manifest_path=args.manifest,
                project_root=args.project_root,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
                verify_source=not args.skip_source_verify,
            )
            print(format_verify_v2_result(result))
            return 0 if result["ok"] else 1
        if args.validation_action == "build-v3":
            result = build_validation_plan_v3(
                source_plan_path=args.source_plan,
                source_manifest_path=args.source_manifest,
                question_root_v1=args.question_root_v1,
                question_root_v2=args.question_root_v2,
                question_root_v3=args.question_root_v3,
                frozen_bank_v2_manifest_path=args.frozen_bank_v2_manifest,
                frozen_bank_v3_manifest_path=args.frozen_bank_v3_manifest,
                output_path=args.output,
                manifest_path=args.manifest_output,
                generated_at=args.generated_at,
                revision_time=args.revision_time,
                first_use_time=args.first_use_time,
                first_use_path=args.first_use_path,
                v1_run_root=args.v1_run_root,
                v2_run_root=args.v2_run_root,
                v3_run_root=args.v3_run_root,
                rerank_cache_root=args.rerank_cache_root,
                project_root=args.project_root,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
                verify_source=not args.skip_source_verify,
            )
            print(format_build_v3_result(result))
            return 0
        if args.validation_action == "verify-v3":
            result = verify_validation_plan_v3(
                args.plan,
                manifest_path=args.manifest,
                project_root=args.project_root,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
                verify_source=not args.skip_source_verify,
            )
            print(format_verify_v3_result(result))
            return 0 if result["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
        return 2
    parser.error(f"未知 validation-plan 操作：{args.validation_action}")
    return 2
