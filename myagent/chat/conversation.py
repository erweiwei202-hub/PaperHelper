"""会话层：协调一轮问答与会话、追踪存档。"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.chat.pipeline import ChatInputError, run_chat_turn
from myagent.chat.session import (
    SessionInputError,
    SessionStore,
    new_session_id,
    normalize_session_id,
)
from myagent.chat.trace import TraceStore
from myagent.retrieval import DEFAULT_TOP_K


def chat(
    message: str,
    *,
    model: Any = None,
    retriever: Any = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    session_id: str | None = None,
    session_store: SessionStore | None = None,
    session_dir: Path | str | None = None,
    trace_store: TraceStore | None = None,
    trace_dir: Path | str | None = None,
    top_k: int = DEFAULT_TOP_K,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """执行三段问答，并可选写入会话存档与追踪 JSONL。"""
    if session_store is None and session_dir is not None:
        session_store = SessionStore(session_dir)
    if trace_store is None and trace_dir is not None:
        trace_store = TraceStore(trace_dir)
    if session_store is not None:
        if history is not None:
            raise ChatInputError("使用会话存档时不能同时传入 history。")
        if session_id is None:
            resolved_session_id = new_session_id()
        else:
            try:
                resolved_session_id = normalize_session_id(session_id)
            except SessionInputError as error:
                raise ChatInputError(str(error)) from error
        session = session_store.load(resolved_session_id)
        stored_history = session_store.history_for(session)
        result = run_chat_turn(
            message,
            model=model,
            retriever=retriever,
            history=stored_history,
            session_id=resolved_session_id,
            top_k=top_k,
            turn_id=turn_id,
        )
        session_path = session_store.path_for(resolved_session_id)
        session_snapshot = _capture_file_snapshot(session_path)
        trace_path: Path | None = None
        trace_snapshot: tuple[bool | None, bytes | None] | None = None
        if trace_store is not None:
            trace_path = trace_store.path_for(resolved_session_id)
            trace_snapshot = _capture_file_snapshot(trace_path)
        try:
            session_store.append_result(resolved_session_id, result)
            if trace_store is not None:
                trace_store.append_result(resolved_session_id, result)
        except Exception as error:
            rollback_problems: list[str] = []
            for path, snapshot in (
                (session_path, session_snapshot),
                (
                    trace_path,
                    trace_snapshot,
                ),
            ):
                if path is None or snapshot is None:
                    continue
                try:
                    _restore_if_changed(path, *snapshot)
                except OSError as rollback_error:
                    rollback_problems.append(
                        f"{path}：{rollback_error}"
                    )
            if rollback_problems:
                note = "；回滚失败：" + "；".join(rollback_problems)
                if hasattr(error, "message"):
                    error.message = f"{error.message}{note}"
                error.args = (f"{error}{note}",)
            raise
        return result
    trace_session_id = session_id
    if trace_store is not None:
        if trace_session_id is None:
            trace_session_id = new_session_id()
        else:
            try:
                trace_session_id = normalize_session_id(trace_session_id)
            except SessionInputError as error:
                raise ChatInputError(str(error)) from error
    result = run_chat_turn(
        message,
        model=model,
        retriever=retriever,
        history=history,
        session_id=trace_session_id,
        top_k=top_k,
        turn_id=turn_id,
    )
    if trace_store is not None and trace_session_id is not None:
        trace_store.append_result(trace_session_id, result)
    return result


def _capture_file_snapshot(
    path: Path,
) -> tuple[bool | None, bytes | None]:
    try:
        return True, path.read_bytes()
    except FileNotFoundError:
        return False, None
    except OSError:
        return None, None


def _restore_if_changed(
    path: Path, existed: bool | None, content: bytes | None
) -> None:
    if existed is None:
        return
    if existed and content is not None:
        try:
            if path.exists() and path.read_bytes() == content:
                return
        except OSError:
            pass
    else:
        try:
            if not path.exists():
                return
        except OSError:
            pass
    _restore_file_snapshot(path, existed, content)


def _restore_file_snapshot(
    path: Path, existed: bool | None, content: bytes | None
) -> None:
    if existed is None:
        return
    if not existed:
        try:
            path.unlink()
        except FileNotFoundError:
            return
        return
    if content is None:
        return
    fd: int | None = None
    temp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".rollback",
            dir=str(path.parent),
        )
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
