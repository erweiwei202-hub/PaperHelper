"""交互式论文问答循环：共用三段流程并在本地处理 /corpus /trace /new /exit。"""

from __future__ import annotations

import sys
from typing import Any, Callable, TextIO

from myagent.chat import (
    ChatInputError,
    chat,
    format_chat_error,
    format_chat_result,
)
from myagent.retrieval import DEFAULT_TOP_K
from myagent.chat.client import (
    ModelConfigurationError,
    OpenAICompatibleClient,
    load_model_config,
)
from myagent.retrieval.diagnostics import (
    format_corpus_status,
    infer_retriever_paths,
    inspect_corpus_status,
)
from myagent.chat.session import (
    SessionInputError,
    SessionStore,
    SessionStoreError,
    new_session_id,
    normalize_session_id,
)
from myagent.chat.trace import (
    DEFAULT_RECENT_TRACE_TURNS,
    TraceStore,
    TraceStoreError,
    format_trace_records,
)


def _print(
    text: str,
    stream: TextIO,
) -> None:
    print(text, file=stream)


def _default_corpus_status_provider(
    retriever: Any,
) -> Callable[[], dict[str, Any]]:
    def provider() -> dict[str, Any]:
        paths = infer_retriever_paths(retriever)
        return inspect_corpus_status(**paths)

    return provider


def _parse_trace_limit(argument: str | None) -> int | None:
    if argument is None or not argument.strip():
        return DEFAULT_RECENT_TRACE_TURNS
    text = argument.strip()
    if text.lower() in {"all", "全部"}:
        return None
    if not text.isdigit():
        raise ValueError("用法：/trace 或 /trace <显示最近轮数> 或 /trace all")
    value = int(text)
    if value < 1:
        raise ValueError("/trace 的显示轮数必须大于 0")
    return value


def run_interactive_chat(
    *,
    model: Any = None,
    retriever: Any,
    session_store: SessionStore,
    trace_store: TraceStore,
    session_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
    error_stream: TextIO | None = None,
    corpus_status_provider: Callable[[], dict[str, Any]] | None = None,
) -> int:
    """运行交互式问答循环；所有命令在本地处理，单轮流程与单条消息一致。"""
    input_stream = input_stream if input_stream is not None else sys.stdin
    output_stream = output_stream if output_stream is not None else sys.stdout
    error_stream = error_stream if error_stream is not None else sys.stderr
    if session_id is None:
        current_session_id = new_session_id()
    else:
        try:
            current_session_id = normalize_session_id(session_id)
        except SessionInputError as error:
            _print(f"会话错误：{error}", error_stream)
            return 1
    status_provider = (
        corpus_status_provider
        if corpus_status_provider is not None
        else _default_corpus_status_provider(retriever)
    )
    is_tty = bool(
        getattr(input_stream, "isatty", lambda: False)()
    )
    active_model = model
    _print(
        "交互式论文问答（/corpus 语料与索引状态，/trace 当前会话追踪，"
        "/new 切换空会话，/exit 退出）",
        output_stream,
    )
    _print(f"当前会话：{current_session_id}", output_stream)

    while True:
        if is_tty:
            output_stream.write("论文问答> ")
            output_stream.flush()
        line = input_stream.readline()
        if line == "":
            _print("已退出交互模式。", output_stream)
            return 0
        text = line.strip()
        if not text:
            _print(
                "请输入论文问题，或使用 /corpus、/trace、/new、/exit。",
                output_stream,
            )
            continue
        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            command = parts[0].lower()
            argument = parts[1] if len(parts) > 1 else None
            if command == "/exit":
                _print("已退出交互模式。", output_stream)
                return 0
            if command == "/new":
                current_session_id = new_session_id()
                _print(
                    f"已切换到新会话：{current_session_id}（空会话，历史为空）。",
                    output_stream,
                )
                continue
            if command == "/corpus":
                try:
                    status = status_provider()
                except Exception as error:
                    _print(f"语料诊断失败：{error}", error_stream)
                    continue
                _print(format_corpus_status(status), output_stream)
                continue
            if command == "/trace":
                try:
                    limit = _parse_trace_limit(argument)
                except ValueError as error:
                    _print(str(error), output_stream)
                    continue
                try:
                    records = trace_store.load(current_session_id)
                except TraceStoreError as error:
                    _print(f"追踪读取错误：{error}", error_stream)
                    continue
                _print(
                    format_trace_records(
                        records,
                        session_id=current_session_id,
                        limit=limit,
                    ),
                    output_stream,
                )
                continue
            _print(
                f"未知命令：{command}。可用命令：/corpus、/trace、/new、/exit。",
                output_stream,
            )
            continue
        if active_model is None:
            try:
                active_model = OpenAICompatibleClient(load_model_config())
            except ModelConfigurationError as error:
                _print(f"模型配置错误：{error}", error_stream)
                continue
        try:
            result = chat(
                text,
                model=active_model,
                retriever=retriever,
                session_id=current_session_id,
                session_store=session_store,
                trace_store=trace_store,
                top_k=top_k,
            )
        except (SessionStoreError, TraceStoreError) as error:
            _print(f"存档错误：{error}", error_stream)
            continue
        except ChatInputError as error:
            _print(str(error), error_stream)
            continue
        if result.get("status") == "error":
            _print(format_chat_error(result), error_stream)
        else:
            _print(format_chat_result(result), output_stream)
