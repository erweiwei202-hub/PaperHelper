"""固定流程问答命令。"""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any

from myagent.chat.interactive import run_interactive_chat
from myagent.chat.pipeline import chat, format_chat_error, format_chat_result
from myagent.chat.session import (
    DEFAULT_SESSION_DIR,
    SessionInputError,
    SessionStore,
    SessionStoreError,
    normalize_session_id,
)
from myagent.chat.trace import DEFAULT_TRACE_DIR, TraceStore, TraceStoreError
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.corpus.loader import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.llm.client import (
    ModelConfigurationError,
    OpenAICompatibleClient,
    load_model_config,
)
from myagent.retrieval.bge import MODEL_DIR
from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
)
from myagent.retrieval.rerank import MODEL_DIR as DEFAULT_RERANK_MODEL_DIR
from myagent.retrieval.strategy import DEFAULT_STRATEGY, STRATEGY_CHOICES


def register_parsers(commands: Any, positive_integer: Any) -> None:
    command = commands.add_parser(
        "chat",
        help=(
            "运行论文问答（NLU → Retrieve → Generate）："
            "默认使用验证后选定的 P1-DR，指定 --message 为单条模式，省略则进入交互模式"
        ),
    )
    command.add_argument("--message", default=None, help="本轮用户消息；省略时进入交互模式")
    command.add_argument("--session", default=None, help="要恢复或新建的会话 ID")
    command.add_argument("--session-dir", type=Path, default=None, help="会话存档目录")
    command.add_argument("--trace-dir", type=Path, default=None, help="轮次追踪 JSONL 目录")
    command.add_argument(
        "--strategy",
        default=DEFAULT_STRATEGY,
        help="检索路径：" + "、".join(STRATEGY_CHOICES),
    )
    command.add_argument("--top-k", type=positive_integer, default=5, help="最终证据数上限")
    command.add_argument(
        "--dense-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "dense",
        help="FAISS 向量索引与检查点目录",
    )
    command.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="BGE-M3 模型目录")
    command.add_argument(
        "--reranker-model-dir",
        type=Path,
        default=DEFAULT_RERANK_MODEL_DIR,
        help="bge-reranker-v2-m3 模型目录",
    )
    command.add_argument(
        "--config", type=Path, default=DEFAULT_BM25_CONFIG_PATH, help="BM25 配置文件"
    )
    command.add_argument(
        "--index", type=Path, default=DEFAULT_BM25_INDEX_PATH, help="BM25 SQLite 索引"
    )
    command.add_argument(
        "--index-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单",
    )
    command.add_argument(
        "--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="块文件路径"
    )
    command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单路径",
    )
    command.add_argument(
        "--chunk-config", type=Path, default=DEFAULT_CONFIG_PATH, help="分块配置路径"
    )
    command.add_argument(
        "--metadata", type=Path, default=DEFAULT_METADATA_PATH, help="论文元数据路径"
    )
    command.add_argument(
        "--text-dir", type=Path, default=DEFAULT_TEXT_DIR, help="论文 TXT 目录"
    )


def run_chat(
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
    if single_message and (not isinstance(args.message, str) or not args.message.strip()):
        parser.error("消息不能为空，请输入论文相关问题。")
    if args.top_k < 1 or args.top_k > 5:
        parser.error("top-k 必须在 1～5 之间")
    resolved_session_id = None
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
        from myagent.retrieval.strategy import StrategyRetriever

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
        configured_trace_dir = args.trace_dir if args.trace_dir is not None else trace_dir
        active_trace_store = TraceStore(
            configured_trace_dir if configured_trace_dir is not None else DEFAULT_TRACE_DIR
        )
    if not single_message:
        active_store = session_store
        if active_store is None:
            configured_dir = (
                args.session_dir if args.session_dir is not None else session_dir
            )
            active_store = SessionStore(
                configured_dir if configured_dir is not None else DEFAULT_SESSION_DIR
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
        configured_dir = args.session_dir if args.session_dir is not None else session_dir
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
