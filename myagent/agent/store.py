"""论文 Agent 的会话、尝试与外部追踪存档。

会话存档保存一个用户轮次下的全部模型/工具尝试；追踪 JSONL 追加保存可观察
的执行事件。两者都以 ``session_id`` 隔离。未完成的尝试只允许更新为终态，
终态中的模型请求和工具调用不再改写；每个轮次最多选择一个计分尝试。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Iterator

from myagent.agent.usage import summarize_agent_usage
from myagent.corpus import PROJECT_ROOT
from myagent.common.safety import (
    SessionInputError,
    known_secrets,
    normalize_session_id,
    safe_storage_path,
    sanitize_value,
)


AGENT_SESSION_SCHEMA_VERSION = 1
AGENT_TRACE_SCHEMA_VERSION = 1
DEFAULT_AGENT_RUN_DIR = PROJECT_ROOT / "runs" / "paper-agent"

_ATTEMPT_STATUSES = {"running", "ok", "error", "interrupted", "cancelled"}
_ACTIONS = {
    "answer",
    "partial_answer",
    "clarify",
    "capability",
    "out_of_scope",
    "insufficient_evidence",
    "budget_exhausted",
    "error",
    "interrupted",
}
_SCORABLE_ACTIONS = _ACTIONS - {
    "budget_exhausted",
    "error",
    "interrupted",
}
_TRACE_EVENT_TYPES = {
    "turn_started",
    "attempt_started",
    "model_request",
    "tool_call",
    "citation_validation",
    "attempt_completed",
    "attempt_selected",
}
_LOCAL_LOCKS: dict[str, threading.Lock] = {}
_LOCAL_LOCKS_GUARD = threading.Lock()


class AgentStoreError(RuntimeError):
    """存档损坏、版本不兼容或违反状态转换约束。"""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        session_id: str | None = None,
        path: Path | None = None,
    ) -> None:
        self.kind = kind
        self.message = message
        self.session_id = session_id
        self.path = Path(path) if path is not None else None
        super().__init__(message)


def _serialized_session_write(method: Any) -> Any:
    """为修改会话的方法包上会话级锁，覆盖完整的读取、修改和保存。"""

    @wraps(method)
    def wrapped(self: AgentSessionStore, *args: Any, **kwargs: Any) -> Any:
        session_id = args[0] if args else kwargs["session_id"]
        with self._session_lock(str(session_id)):
            return method(self, *args, **kwargs)

    return wrapped


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 不能为空")
    return value.strip()


def _require_time(value: Any, label: str) -> str:
    return _require_text(value, label)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} 必须是对象")
    return value


def _require_sequence(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} 必须是数组")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 中存在重复键：{key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON 不允许非有限数值：{value}")


def _loads_strict(raw: str) -> Any:
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cumulative_usage(requests: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_agent_usage(requests)


def _recovery_scoring_eligible(attempt: Mapping[str, Any]) -> bool:
    if attempt.get("status") != "ok":
        return False
    if attempt.get("action") not in _SCORABLE_ACTIONS:
        return False
    config = attempt.get("config")
    budget = attempt.get("budget")
    if not isinstance(config, Mapping) or not isinstance(budget, Mapping):
        return True
    for limit_key, count_key in (
        ("max_model_calls", "model_calls"),
        ("max_searches", "search_calls"),
        ("max_tool_calls", "tool_calls"),
    ):
        limit = config.get(limit_key)
        count = budget.get(count_key)
        if (
            isinstance(limit, int)
            and not isinstance(limit, bool)
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count > limit
        ):
            return False
    max_calls = config.get("max_model_calls")
    max_tools = config.get("max_tool_calls")
    if isinstance(max_calls, int) and len(attempt.get("model_requests", [])) > max_calls:
        return False
    if isinstance(max_tools, int) and len(attempt.get("tool_calls", [])) > max_tools:
        return False
    max_seconds = config.get("max_turn_seconds")
    started_at = attempt.get("started_at")
    completed_at = attempt.get("completed_at")
    if (
        isinstance(max_seconds, (int, float))
        and not isinstance(max_seconds, bool)
        and isinstance(started_at, str)
        and isinstance(completed_at, str)
    ):
        try:
            elapsed = (
                datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
                - datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            ).total_seconds()
        except ValueError:
            return False
        if elapsed > float(max_seconds):
            return False
    return True


def _corrupt(
    path: Path, session_id: str, detail: str
) -> AgentStoreError:
    return AgentStoreError(
        "corrupt_archive",
        f"Agent 存档损坏：{path}（{detail}）；原存档未改动。",
        session_id=session_id,
        path=path,
    )


def _validate_model_request(
    request: Any,
    *,
    position: int,
    seen_request_ids: set[str],
) -> dict[str, Any]:
    item = _require_mapping(request, f"第 {position} 个模型请求")
    request_id = _require_text(item.get("request_id"), "request_id")
    if request_id in seen_request_ids:
        raise ValueError(f"request_id 重复：{request_id}")
    seen_request_ids.add(request_id)
    sequence = item.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValueError(f"模型请求 {request_id} 的 sequence 必须是正整数")
    messages = _require_sequence(item.get("messages"), "messages")
    if any(not isinstance(message, Mapping) for message in messages):
        raise ValueError(f"模型请求 {request_id} 的 messages 必须全是对象")
    evidence_ids = _require_sequence(
        item.get("visible_evidence_ids", []), "visible_evidence_ids"
    )
    if any(not isinstance(evidence_id, str) for evidence_id in evidence_ids):
        raise ValueError("visible_evidence_ids 必须全是字符串")
    status = item.get("status")
    if status not in {"running", "ok", "error"}:
        raise ValueError(f"模型请求 {request_id} 的状态非法")
    if status != "running":
        for key in ("response", "elapsed_ms"):
            if key not in item:
                raise ValueError(
                    f"已完成的模型请求 {request_id} 缺少 {key}"
                )
    return copy.deepcopy(dict(item))


def _validate_tool_call(
    call: Any,
    *,
    position: int,
    seen_call_ids: set[str],
) -> dict[str, Any]:
    item = _require_mapping(call, f"第 {position} 个工具调用")
    call_id = _require_text(item.get("tool_call_id"), "tool_call_id")
    if call_id in seen_call_ids:
        raise ValueError(f"tool_call_id 重复：{call_id}")
    seen_call_ids.add(call_id)
    name = _require_text(item.get("name"), "工具名称")
    if (
        name not in {"search_papers", "retrieve_chunk"}
        and item.get("status") != "blocked"
    ):
        raise ValueError(f"工具不在论文白名单内：{name}")
    _require_mapping(item.get("arguments"), "arguments")
    request_sequence = item.get("request_sequence")
    if (
        isinstance(request_sequence, bool)
        or not isinstance(request_sequence, int)
        or request_sequence < 1
    ):
        raise ValueError(f"工具 {call_id} 的 request_sequence 必须是正整数")
    status = item.get("status")
    if status not in {"running", "ok", "error", "blocked"}:
        raise ValueError(f"工具 {call_id} 的状态非法")
    if status != "running":
        for key in ("raw_result", "visible_result", "elapsed_ms"):
            if key not in item:
                raise ValueError(f"已结束的工具调用 {call_id} 缺少 {key}")
    return copy.deepcopy(dict(item))


def _validate_citation(
    citation: Any, *, position: int, session_id: str
) -> dict[str, Any]:
    item = _require_mapping(citation, f"第 {position} 条引用")
    _require_text(item.get("chunk_id"), "chunk_id")
    if item.get("source_session_id") != session_id:
        raise ValueError("引用必须属于当前会话")
    if item.get("source_turn_id") is not None:
        _require_text(item.get("source_turn_id"), "source_turn_id")
    return copy.deepcopy(dict(item))


def _validate_attempt(
    attempt: Any, *, session_id: str
) -> dict[str, Any]:
    item = _require_mapping(attempt, "attempt")
    attempt_id = _require_text(item.get("attempt_id"), "attempt_id")
    status = item.get("status")
    if status not in _ATTEMPT_STATUSES:
        raise ValueError(f"尝试 {attempt_id} 的状态非法")
    started_at = _require_time(item.get("started_at"), "started_at")
    completed_at = item.get("completed_at")
    if status == "running":
        if completed_at is not None:
            raise ValueError(f"进行中的尝试 {attempt_id} 不能有 completed_at")
    else:
        _require_time(completed_at, "attempt.completed_at")
    config = _require_mapping(item.get("config", {}), "attempt.config")
    budget = _require_mapping(item.get("budget", {}), "attempt.budget")
    action = item.get("action")
    if status != "running" and action not in _ACTIONS:
        raise ValueError(f"终态尝试 {attempt_id} 的 action 非法")

    seen_requests: set[str] = set()
    requests = [
        _validate_model_request(
            request,
            position=position,
            seen_request_ids=seen_requests,
        )
        for position, request in enumerate(
            _require_sequence(
                item.get("model_requests", []), "model_requests"
            ),
            start=1,
        )
    ]
    seen_calls: set[str] = set()
    tool_calls = [
        _validate_tool_call(
            call,
            position=position,
            seen_call_ids=seen_calls,
        )
        for position, call in enumerate(
            _require_sequence(item.get("tool_calls", []), "tool_calls"),
            start=1,
        )
    ]
    known_call_ids = {call["tool_call_id"] for call in tool_calls}
    if status != "running":
        for request in requests:
            for call in request.get("tool_calls", []):
                call_id = _require_text(
                    call.get("tool_call_id")
                    if isinstance(call, Mapping)
                    else None,
                    "request.tool_call_id",
                )
                if call_id not in known_call_ids:
                    raise ValueError(
                        f"模型请求 {request['request_id']} "
                        f"引用了未知工具调用 {call_id}"
                    )
    for call in tool_calls:
        sequences = {request["sequence"] for request in requests}
        if call["request_sequence"] not in sequences:
            raise ValueError(
                f"工具 {call['tool_call_id']} 引用了不存在的请求序号"
            )
    if status != "running":
        if any(
            request["status"] == "running" for request in requests
        ):
            raise ValueError("终态尝试中不能保留 running 模型请求")
        if any(call["status"] == "running" for call in tool_calls):
            raise ValueError("终态尝试中不能保留 running 工具调用")

    citations = [
        _validate_citation(
            citation, position=position, session_id=session_id
        )
        for position, citation in enumerate(
            _require_sequence(item.get("citations", []), "citations"),
            start=1,
        )
    ]
    evidence = _require_sequence(item.get("evidence", []), "evidence")
    for position, raw_evidence in enumerate(evidence, start=1):
        entry = _require_mapping(raw_evidence, f"第 {position} 条证据")
        _require_text(entry.get("chunk_id"), "evidence.chunk_id")
        if entry.get("source_session_id") != session_id:
            raise ValueError("可见证据必须属于当前会话")

    usage = _require_mapping(item.get("usage", {}), "usage")
    validation = item.get("citation_validation")
    if validation is not None:
        _require_mapping(validation, "citation_validation")
    return {
        **copy.deepcopy(dict(item)),
        "attempt_id": attempt_id,
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "config": copy.deepcopy(dict(config)),
        "config_sha256": item.get("config_sha256")
        or _canonical_digest(config),
        "budget": copy.deepcopy(dict(budget)),
        "model_requests": requests,
        "tool_calls": tool_calls,
        "evidence": copy.deepcopy(evidence),
        "citations": citations,
        "usage": copy.deepcopy(dict(usage)),
        "termination_events": copy.deepcopy(
            _require_sequence(
                item.get("termination_events", []), "termination_events"
            )
        ),
        "error": copy.deepcopy(item.get("error")),
    }


def _validate_turn(
    turn: Any, *, session_id: str, position: int
) -> dict[str, Any]:
    item = _require_mapping(turn, f"第 {position} 个用户轮次")
    turn_id = _require_text(item.get("turn_id"), "turn_id")
    message = _require_text(item.get("message"), "message")
    created_at = _require_time(item.get("created_at"), "created_at")
    config = _require_mapping(item.get("config", {}), "turn.config")
    attempts = [
        _validate_attempt(attempt, session_id=session_id)
        for attempt in _require_sequence(item.get("attempts", []), "attempts")
    ]
    attempt_ids = [attempt["attempt_id"] for attempt in attempts]
    if len(attempt_ids) != len(set(attempt_ids)):
        raise ValueError(f"轮次 {turn_id} 的 attempt_id 重复")
    selected = item.get("scoring_attempt_id")
    if selected is not None and selected not in attempt_ids:
        raise ValueError(f"轮次 {turn_id} 的计分尝试不存在")
    if selected is not None:
        selected_attempt = next(
            attempt for attempt in attempts if attempt["attempt_id"] == selected
        )
        if selected_attempt["status"] == "running":
            raise ValueError("进行中的尝试不能被计分")
    return {
        **copy.deepcopy(dict(item)),
        "turn_id": turn_id,
        "message": message,
        "created_at": created_at,
        "config": copy.deepcopy(dict(config)),
        "attempts": attempts,
        "scoring_attempt_id": selected,
    }


def _validate_archive(
    payload: Any, *, expected_session_id: str, path: Path
) -> dict[str, Any]:
    try:
        item = _require_mapping(payload, "会话存档")
        version = item.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("缺少整数 schema_version")
        if version != AGENT_SESSION_SCHEMA_VERSION:
            raise AgentStoreError(
                "unsupported_version",
                (
                    f"Agent 会话版本不兼容：{path} 的 schema_version={version}，"
                    f"当前仅支持 {AGENT_SESSION_SCHEMA_VERSION}；原存档未改动。"
                ),
                session_id=expected_session_id,
                path=path,
            )
        if item.get("session_id") != expected_session_id:
            raise ValueError("session_id 与请求的会话不一致")
        created_at = _require_time(item.get("created_at"), "created_at")
        updated_at = _require_time(item.get("updated_at"), "updated_at")
        turns = [
            _validate_turn(
                turn,
                session_id=expected_session_id,
                position=position,
            )
            for position, turn in enumerate(
                _require_sequence(item.get("turns"), "turns"), start=1
            )
        ]
    except AgentStoreError:
        raise
    except (TypeError, ValueError) as error:
        raise _corrupt(path, expected_session_id, str(error)) from error
    turn_ids = [turn["turn_id"] for turn in turns]
    if len(turn_ids) != len(set(turn_ids)):
        raise _corrupt(path, expected_session_id, "turn_id 重复")
    return {
        "schema_version": AGENT_SESSION_SCHEMA_VERSION,
        "session_id": expected_session_id,
        "created_at": created_at,
        "updated_at": updated_at,
        "turns": turns,
    }


class AgentSessionStore:
    """原子保存按会话隔离的 Agent 轮次与尝试。"""

    def __init__(
        self, run_dir: Path | str = DEFAULT_AGENT_RUN_DIR
    ) -> None:
        self.run_dir = Path(run_dir)
        self.session_dir = self.run_dir / "sessions"
        self.trace_dir = self.run_dir / "traces"

    def path_for(self, session_id: str) -> Path:
        normalized = normalize_session_id(session_id)
        return safe_storage_path(self.session_dir, normalized, ".json")

    def trace_path_for(self, session_id: str) -> Path:
        normalized = normalize_session_id(session_id)
        return safe_storage_path(self.trace_dir, normalized, ".jsonl")

    @contextmanager
    def _session_lock(self, session_id: str) -> Iterator[None]:
        """在进程内线程和不同进程之间串行化同一会话的读改写。"""
        normalized = normalize_session_id(session_id)
        lock_path = self.path_for(normalized).with_suffix(".lock")
        key = str(lock_path.resolve())
        with _LOCAL_LOCKS_GUARD:
            local_lock = _LOCAL_LOCKS.setdefault(key, threading.Lock())
        with local_lock:
            handle: Any = None
            locked = False
            try:
                try:
                    lock_path.parent.mkdir(parents=True, exist_ok=True)
                    handle = open(lock_path, "a+b")
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0, os.SEEK_END)
                        if handle.tell() == 0:
                            handle.write(b"\0")
                            handle.flush()
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                except OSError as error:
                    raise AgentStoreError(
                        "lock_failed",
                        f"锁定 Agent 会话失败：{lock_path}（{error}）",
                        session_id=normalized,
                        path=lock_path,
                    ) from error
                locked = True
                yield
            finally:
                if handle is not None:
                    if locked:
                        try:
                            if os.name == "nt":
                                import msvcrt

                                handle.seek(0)
                                msvcrt.locking(
                                    handle.fileno(), msvcrt.LK_UNLCK, 1
                                )
                            else:
                                import fcntl

                                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
                    handle.close()

    def _new_session(self, session_id: str) -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": AGENT_SESSION_SCHEMA_VERSION,
            "session_id": session_id,
            "created_at": now,
            "updated_at": now,
            "turns": [],
        }

    def load(
        self, session_id: str, *, extra_secrets: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        normalized = normalize_session_id(session_id)
        path = self.path_for(normalized)
        if not path.exists():
            return self._new_session(normalized)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise AgentStoreError(
                "load_failed",
                f"读取 Agent 会话失败：{path}（{error}）；原存档未改动。",
                session_id=normalized,
                path=path,
            ) from error
        try:
            payload = _loads_strict(raw)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            raise _corrupt(path, normalized, f"不是合法 JSON：{error}") from error
        archive = _validate_archive(
            payload,
            expected_session_id=normalized,
            path=path,
        )
        return sanitize_value(
            archive, known_secrets(*extra_secrets)
        )

    def _save(
        self,
        session: Mapping[str, Any],
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> Path:
        normalized = normalize_session_id(str(session["session_id"]))
        path = self.path_for(normalized)
        cleaned = sanitize_value(
            copy.deepcopy(dict(session)),
            known_secrets(*extra_secrets),
        )
        try:
            validated = _validate_archive(
                cleaned,
                expected_session_id=normalized,
                path=path,
            )
        except AgentStoreError as error:
            if error.kind != "corrupt_archive":
                raise
            raise AgentStoreError(
                "invalid_record",
                f"拒绝写入无效 Agent 会话记录：{error.message}",
                session_id=normalized,
                path=path,
            ) from error
        temp_path: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                fd = -1
                json.dump(
                    validated,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(1, 6):
                try:
                    os.replace(temp_path, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.05 * attempt)
            temp_path = None
        except (OSError, TypeError, ValueError) as error:
            raise AgentStoreError(
                "save_failed",
                f"保存 Agent 会话失败：{path}（{error}）；原存档已保留。",
                session_id=normalized,
                path=path,
            ) from error
        finally:
            if "fd" in locals() and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
        return path

    @staticmethod
    def _find_turn(
        session: Mapping[str, Any], turn_id: str
    ) -> dict[str, Any]:
        for turn in session["turns"]:
            if turn["turn_id"] == turn_id:
                return turn
        raise AgentStoreError(
            "turn_not_found", f"会话中不存在轮次 {turn_id}"
        )

    @staticmethod
    def _find_attempt(
        turn: Mapping[str, Any], attempt_id: str
    ) -> dict[str, Any]:
        for attempt in turn["attempts"]:
            if attempt["attempt_id"] == attempt_id:
                return attempt
        raise AgentStoreError(
            "attempt_not_found", f"轮次中不存在尝试 {attempt_id}"
        )

    @_serialized_session_write
    def begin_attempt(
        self,
        session_id: str,
        message: str | None = None,
        *,
        config: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        turn_id: str | None = None,
        attempt_id: str | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """为当前输入或重试创建一次尝试，并立即原子落盘。"""
        normalized = normalize_session_id(session_id)
        session = self.load(normalized, extra_secrets=extra_secrets)
        now = _utc_now()
        turn: dict[str, Any] | None = None
        if turn_id is not None:
            normalized_turn_id = _require_text(turn_id, "turn_id")
            try:
                turn = self._find_turn(session, normalized_turn_id)
            except AgentStoreError as error:
                if error.kind != "turn_not_found":
                    raise
            if turn is not None:
                turn_id = normalized_turn_id
                if message is not None:
                    cleaned_message = _require_text(message, "message")
                    if cleaned_message != turn["message"]:
                        raise AgentStoreError(
                            "turn_message_mismatch",
                            (
                                f"轮次 {turn_id} 的原问是 {turn['message']!r}，"
                                f"拒绝使用 {cleaned_message!r} 启动重试。"
                            ),
                            session_id=normalized,
                        )
                if turn.get("scoring_attempt_id") is not None:
                    raise AgentStoreError(
                        "turn_already_scored",
                        (
                            f"轮次 {turn_id} 已有计分尝试 "
                            f"{turn['scoring_attempt_id']}，拒绝启动新执行。"
                        ),
                        session_id=normalized,
                    )
        if turn is None:
            cleaned_message = _require_text(message, "message")
            if turn_id is None:
                turn_id = _new_id("turn")
            else:
                turn_id = str(turn_id).strip()
            if any(item["turn_id"] == turn_id for item in session["turns"]):
                raise ValueError(f"turn_id 重复：{turn_id}")
            turn = {
                "turn_id": turn_id,
                "message": cleaned_message,
                "created_at": now,
                "config": copy.deepcopy(dict(config or {})),
                "attempts": [],
                "scoring_attempt_id": None,
            }
            session["turns"].append(turn)
        attempt_id = attempt_id or _new_id("attempt")
        _require_text(attempt_id, "attempt_id")
        if any(
            attempt["attempt_id"] == attempt_id
            for existing_turn in session["turns"]
            for attempt in existing_turn["attempts"]
        ):
            raise ValueError(f"attempt_id 重复：{attempt_id}")
        attempt = {
            "attempt_id": attempt_id,
            "status": "running",
            "started_at": now,
            "completed_at": None,
            "config": copy.deepcopy(dict(config or {})),
            "config_sha256": _canonical_digest(dict(config or {})),
            "budget": copy.deepcopy(dict(budget or {})),
            "action": None,
            "answer": "",
            "gaps": [],
            "model_requests": [],
            "tool_calls": [],
            "evidence": [],
            "citations": [],
            "rejected_claims": [],
            "citation_validation": None,
            "usage": {
                "available": False,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "known_subtotals": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
                "request_count": 0,
                "complete_request_count": 0,
            },
            "termination_events": [],
            "error": None,
        }
        turn["attempts"].append(attempt)
        session["updated_at"] = now
        self._save(session, extra_secrets=extra_secrets)
        return {
            "session_id": normalized,
            "turn_id": turn_id,
            "attempt_id": attempt_id,
            "message": turn["message"],
            "started_at": now,
            "config_sha256": attempt["config_sha256"],
        }

    def _mutable_attempt(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        normalized = normalize_session_id(session_id)
        session = self.load(normalized, extra_secrets=extra_secrets)
        turn = self._find_turn(session, _require_text(turn_id, "turn_id"))
        attempt = self._find_attempt(turn, _require_text(attempt_id, "attempt_id"))
        if attempt["status"] != "running":
            raise AgentStoreError(
                "attempt_closed",
                f"尝试 {attempt_id} 已结束，不能继续写入。",
                session_id=normalized,
            )
        return session, turn, attempt

    @_serialized_session_write
    def append_model_request(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        request: Mapping[str, Any],
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> str:
        session, _turn, attempt = self._mutable_attempt(
            session_id,
            turn_id,
            attempt_id,
            extra_secrets=extra_secrets,
        )
        item = copy.deepcopy(dict(request))
        item.setdefault("request_id", _new_id("request"))
        item.setdefault(
            "sequence", len(attempt["model_requests"]) + 1
        )
        item.setdefault("status", "ok")
        attempt["model_requests"].append(item)
        attempt["usage"] = _cumulative_usage(attempt["model_requests"])
        session["updated_at"] = _utc_now()
        self._save(session, extra_secrets=extra_secrets)
        return item["request_id"]

    @_serialized_session_write
    def record_tool_call(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        tool_call: Mapping[str, Any],
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> str:
        session, _turn, attempt = self._mutable_attempt(
            session_id,
            turn_id,
            attempt_id,
            extra_secrets=extra_secrets,
        )
        item = copy.deepcopy(dict(tool_call))
        item.setdefault("tool_call_id", _new_id("tool"))
        item.setdefault("status", "ok")
        attempt["tool_calls"].append(item)
        session["updated_at"] = _utc_now()
        self._save(session, extra_secrets=extra_secrets)
        return item["tool_call_id"]

    @_serialized_session_write
    def complete_attempt(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        result: Mapping[str, Any],
        *,
        select_scoring: bool = False,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """把一次尝试封存为终态；终态记录之后不再接受追加写入。"""
        session, turn, attempt = self._mutable_attempt(
            session_id,
            turn_id,
            attempt_id,
            extra_secrets=extra_secrets,
        )
        payload = copy.deepcopy(dict(result))
        status = payload.pop("status", None)
        protected = {
            "attempt_id",
            "started_at",
            "completed_at",
            "config",
            "config_sha256",
        }
        changed_protected = protected.intersection(payload)
        if changed_protected:
            names = "、".join(sorted(changed_protected))
            raise ValueError(f"尝试身份与时间字段不能由终态结果改写：{names}")
        if status not in {"ok", "error", "cancelled"}:
            raise ValueError("尝试终态必须是 ok、error 或 cancelled")
        action = payload.pop(
            "action", "error" if status in {"error", "cancelled"} else "answer"
        )
        if action not in _ACTIONS:
            raise ValueError(f"终止动作非法：{action}")
        now = _utc_now()
        attempt.update(payload)
        attempt["status"] = status
        attempt["action"] = action
        attempt["completed_at"] = now
        if select_scoring:
            if status != "ok" or action not in _SCORABLE_ACTIONS:
                raise ValueError("只有正常完成的尝试可以自动选择计分")
            existing = turn.get("scoring_attempt_id")
            if existing is None or existing == attempt_id:
                turn["scoring_attempt_id"] = attempt_id
        attempt["budget"] = {
            **attempt.get("budget", {}),
            **copy.deepcopy(dict(result.get("budget", {}))),
        }
        session["updated_at"] = now
        self._save(session, extra_secrets=extra_secrets)
        completed = copy.deepcopy(attempt)
        completed["selected_for_scoring"] = (
            turn.get("scoring_attempt_id") == attempt_id
        )
        return completed

    @_serialized_session_write
    def select_scoring_attempt(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        """选择唯一计分尝试；已有选择时拒绝悄悄替换。"""
        normalized = normalize_session_id(session_id)
        session = self.load(normalized, extra_secrets=extra_secrets)
        turn = self._find_turn(session, _require_text(turn_id, "turn_id"))
        attempt = self._find_attempt(
            turn, _require_text(attempt_id, "attempt_id")
        )
        existing = turn.get("scoring_attempt_id")
        if existing is not None:
            if existing == attempt_id:
                return
            raise AgentStoreError(
                "scoring_attempt_already_selected",
                (
                    f"轮次 {turn_id} 已选择计分尝试 {existing}，"
                    f"拒绝替换为 {attempt_id}。"
                ),
                session_id=normalized,
            )
        if attempt["status"] != "ok":
            raise AgentStoreError(
                "attempt_not_eligible",
                f"尝试 {attempt_id} 不是成功终态，不能计分。",
                session_id=normalized,
            )
        turn["scoring_attempt_id"] = attempt_id
        session["updated_at"] = _utc_now()
        self._save(session, extra_secrets=extra_secrets)

    @_serialized_session_write
    def recover(
        self,
        session_id: str,
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """封存崩溃时仍为 running 的尝试，并返回已确认的历史轮次。"""
        normalized = normalize_session_id(session_id)
        session = self.load(normalized, extra_secrets=extra_secrets)
        interrupted: list[dict[str, str]] = []
        now = _utc_now()
        changed = False
        for turn in session["turns"]:
            for attempt in turn["attempts"]:
                if attempt["status"] != "running":
                    continue
                attempt["status"] = "interrupted"
                attempt["action"] = "interrupted"
                attempt["completed_at"] = now
                for request in attempt.get("model_requests", []):
                    if request.get("status") == "running":
                        request["status"] = "error"
                        request.setdefault("response", None)
                        request.setdefault("elapsed_ms", 0.0)
                        request["error"] = {
                            "kind": "interrupted",
                            "message": "恢复时请求仍未返回。",
                        }
                for call in attempt.get("tool_calls", []):
                    if call.get("status") == "running":
                        call["status"] = "error"
                        call.setdefault("raw_result", None)
                        call.setdefault("visible_result", None)
                        call.setdefault("elapsed_ms", 0.0)
                        call["error"] = {
                            "kind": "interrupted",
                            "message": "恢复时工具调用仍未完成。",
                        }
                attempt["termination_events"] = [
                    *attempt.get("termination_events", []),
                    {
                        "type": "recovered_after_interruption",
                        "at": now,
                        "message": "恢复时发现未完成尝试，已封存且不计分。",
                    },
                ]
                interrupted.append(
                    {
                        "turn_id": turn["turn_id"],
                        "attempt_id": attempt["attempt_id"],
                    }
                )
                changed = True
            if turn.get("scoring_attempt_id") is None:
                first_eligible = next(
                    (
                        attempt
                        for attempt in turn["attempts"]
                        if _recovery_scoring_eligible(attempt)
                    ),
                    None,
                )
                if first_eligible is not None:
                    turn["scoring_attempt_id"] = first_eligible["attempt_id"]
                    changed = True
        if changed:
            session["updated_at"] = now
            self._save(session, extra_secrets=extra_secrets)
        completed_turns = [
            {
                "turn_id": turn["turn_id"],
                "scoring_attempt_id": turn.get("scoring_attempt_id"),
                "message": turn["message"],
            }
            for turn in session["turns"]
            if turn.get("scoring_attempt_id") is not None
        ]
        return {
            "session_id": normalized,
            "interrupted_attempts": interrupted,
            "completed_turns": completed_turns,
            "scored_turn_ids": [item["turn_id"] for item in completed_turns],
        }

    def trace_events(
        self,
        session_id: str,
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        normalized = normalize_session_id(session_id)
        path = self.trace_path_for(normalized)
        if not path.exists():
            return []
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise AgentStoreError(
                "load_failed",
                f"读取 Agent 追踪失败：{path}（{error}）；原追踪未改动。",
                session_id=normalized,
                path=path,
            ) from error
        records: list[dict[str, Any]] = []
        seen_event_ids: set[str] = set()
        for position, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = _loads_strict(line)
                record = _require_mapping(record, "追踪事件")
                if record.get("schema_version") != AGENT_TRACE_SCHEMA_VERSION:
                    raise AgentStoreError(
                        "unsupported_version",
                        f"Agent 追踪版本不兼容：{path} 第 {position} 行",
                        session_id=normalized,
                        path=path,
                    )
                if record.get("session_id") != normalized:
                    raise ValueError("session_id 与请求的会话不一致")
                event_id = _require_text(record.get("event_id"), "event_id")
                if event_id in seen_event_ids:
                    raise ValueError(f"event_id 重复：{event_id}")
                seen_event_ids.add(event_id)
                if record.get("type") not in _TRACE_EVENT_TYPES:
                    raise ValueError("追踪事件类型非法")
            except AgentStoreError:
                raise
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise _corrupt(
                    path, normalized, f"第 {position} 行无效：{error}"
                ) from error
            records.append(
                sanitize_value(record, known_secrets(*extra_secrets))
            )
        return records

    def append_trace_event(
        self,
        session_id: str,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        turn_id: str | None = None,
        attempt_id: str | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        normalized = normalize_session_id(session_id)
        if event_type not in _TRACE_EVENT_TYPES:
            raise ValueError(f"追踪事件类型非法：{event_type}")
        record = sanitize_value(
            {
                "schema_version": AGENT_TRACE_SCHEMA_VERSION,
                "event_id": _new_id("event"),
                "session_id": normalized,
                "turn_id": turn_id,
                "attempt_id": attempt_id,
                "type": event_type,
                "at": _utc_now(),
                "payload": copy.deepcopy(dict(payload)),
            },
            known_secrets(*extra_secrets),
        )
        path = self.trace_path_for(normalized)
        line = json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except (OSError, TypeError, ValueError) as error:
            raise AgentStoreError(
                "save_failed",
                f"追加 Agent 追踪失败：{path}（{error}）；已写入前缀保留。",
                session_id=normalized,
                path=path,
            ) from error
        return record


__all__ = [
    "AGENT_SESSION_SCHEMA_VERSION",
    "AGENT_TRACE_SCHEMA_VERSION",
    "DEFAULT_AGENT_RUN_DIR",
    "AgentSessionStore",
    "AgentStoreError",
]
