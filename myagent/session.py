"""版本化会话存档：按会话隔离、原子保存与恢复历史。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.client import API_KEY_ENV, sanitize_sensitive_text
from myagent.corpus import PROJECT_ROOT


SESSION_SCHEMA_VERSION = 1
DEFAULT_SESSION_DIR = PROJECT_ROOT / "runs" / "sessions"

_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_SENSITIVE_KEYS = {
    "authorization",
    "proxy-authorization",
    "api_key",
    "apikey",
    "x-api-key",
}


class SessionInputError(ValueError):
    """会话 ID 或会话调用参数非法。"""


class SessionStoreError(RuntimeError):
    """会话存档读取、校验或保存失败。"""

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id.strip():
        raise SessionInputError("会话 ID 不能为空。")
    return session_id.strip()


def new_session_id() -> str:
    return f"session-{uuid.uuid4().hex}"


def _session_filename(session_id: str) -> str:
    stem = session_id
    if (
        _SAFE_SESSION_ID.fullmatch(session_id)
        and stem.upper() not in _WINDOWS_RESERVED_NAMES
    ):
        return f"{stem}.json"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return f"session-{digest}.json"


def _known_secrets() -> tuple[str, ...]:
    value = os.environ.get(API_KEY_ENV, "")
    return (value,) if value else ()


def _sanitize_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return sanitize_sensitive_text(value, secrets)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                continue
            cleaned[str(key)] = _sanitize_value(item, secrets)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_value(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_value(item, secrets) for item in value)
    return value


def _corrupt_error(path: Path, session_id: str, detail: str) -> SessionStoreError:
    return SessionStoreError(
        "corrupt_archive",
        f"会话存档损坏：{path}（{detail}）；原存档未改动。",
        session_id=session_id,
        path=path,
    )


def _validate_turn(
    turn: Any,
    *,
    position: int,
    session_id: str,
    path: Path,
) -> dict[str, Any]:
    if not isinstance(turn, Mapping):
        raise _corrupt_error(path, session_id, f"第 {position} 轮必须是对象")
    turn_id = turn.get("turn_id")
    if not isinstance(turn_id, str) or not turn_id.strip():
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少有效 turn_id")
    if turn.get("session_id") != session_id:
        raise _corrupt_error(
            path, session_id, f"第 {position} 轮 session_id 与会话不一致"
        )
    status = turn.get("status")
    if status not in {"ok", "error"}:
        raise _corrupt_error(path, session_id, f"第 {position} 轮 status 非法")
    action = turn.get("action")
    if not isinstance(action, str) or not action.strip():
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少 action")
    created_at = turn.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少 created_at")
    completed_at = turn.get("completed_at")
    if not isinstance(completed_at, str) or not completed_at.strip():
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少 completed_at")
    message = turn.get("message")
    if not isinstance(message, str) or not message.strip():
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少 message")
    answer = turn.get("answer")
    if not isinstance(answer, str):
        raise _corrupt_error(path, session_id, f"第 {position} 轮缺少 answer")
    if status == "ok" and not answer.strip():
        raise _corrupt_error(
            path, session_id, f"第 {position} 轮成功记录缺少 answer"
        )
    citations = turn.get("citations")
    if not isinstance(citations, list):
        raise _corrupt_error(
            path, session_id, f"第 {position} 轮 citations 必须是数组"
        )
    for list_key in ("claims", "evidence", "rejected_claims", "trace"):
        if list_key in turn and not isinstance(turn[list_key], list):
            raise _corrupt_error(
                path,
                session_id,
                f"第 {position} 轮 {list_key} 必须是数组",
            )
    if "insufficient_evidence" in turn and not isinstance(
        turn["insufficient_evidence"], bool
    ):
        raise _corrupt_error(
            path,
            session_id,
            f"第 {position} 轮 insufficient_evidence 必须是布尔值",
        )
    for mapping_key in ("nlu", "error"):
        value = turn.get(mapping_key)
        if value is not None and not isinstance(value, Mapping):
            raise _corrupt_error(
                path,
                session_id,
                f"第 {position} 轮 {mapping_key} 必须是对象或 null",
            )
    return copy.deepcopy(dict(turn))


def _validate_archive(
    payload: Any,
    *,
    expected_session_id: str,
    path: Path,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise _corrupt_error(path, expected_session_id, "根节点必须是 JSON 对象")
    version = payload.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise _corrupt_error(path, expected_session_id, "缺少整数 schema_version")
    if version != SESSION_SCHEMA_VERSION:
        raise SessionStoreError(
            "unsupported_version",
            (
                f"会话存档版本不兼容：{path} 的 schema_version={version}，"
                f"当前仅支持 {SESSION_SCHEMA_VERSION}；原存档未改动。"
            ),
            session_id=expected_session_id,
            path=path,
        )
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or session_id != expected_session_id:
        raise _corrupt_error(
            path, expected_session_id, "session_id 与请求的会话不一致"
        )
    for timestamp_key in ("created_at", "updated_at"):
        timestamp = payload.get(timestamp_key)
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise _corrupt_error(
                path, expected_session_id, f"缺少 {timestamp_key}"
            )
    turns = payload.get("turns")
    if not isinstance(turns, list):
        raise _corrupt_error(path, expected_session_id, "turns 必须是数组")
    seen_turn_ids: set[str] = set()
    validated_turns: list[dict[str, Any]] = []
    for position, turn in enumerate(turns, start=1):
        validated = _validate_turn(
            turn,
            position=position,
            session_id=expected_session_id,
            path=path,
        )
        turn_id = validated["turn_id"]
        if turn_id in seen_turn_ids:
            raise _corrupt_error(
                path, expected_session_id, f"turn_id 重复：{turn_id}"
            )
        seen_turn_ids.add(turn_id)
        validated_turns.append(validated)
    return {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": expected_session_id,
        "created_at": payload["created_at"],
        "updated_at": payload["updated_at"],
        "turns": validated_turns,
    }


class SessionStore:
    """管理单个运行目录内的版本化会话 JSON 存档。"""

    def __init__(self, session_dir: Path | str = DEFAULT_SESSION_DIR) -> None:
        self.session_dir = Path(session_dir)

    def path_for(self, session_id: str) -> Path:
        normalized = normalize_session_id(session_id)
        return self.session_dir / _session_filename(normalized)

    def _new_session(self, session_id: str) -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "session_id": session_id,
            "created_at": now,
            "updated_at": now,
            "turns": [],
        }

    def load(self, session_id: str) -> dict[str, Any]:
        normalized = normalize_session_id(session_id)
        path = self.path_for(normalized)
        if not path.exists():
            return self._new_session(normalized)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise SessionStoreError(
                "load_failed",
                f"读取会话存档失败：{path}（{error}）；原存档未改动。",
                session_id=normalized,
                path=path,
            ) from error
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise _corrupt_error(
                path, normalized, f"不是合法 JSON：{error}"
            ) from error
        return _validate_archive(
            payload,
            expected_session_id=normalized,
            path=path,
        )

    def history_for(self, session: Mapping[str, Any]) -> list[dict[str, str]]:
        history: list[dict[str, str]] = []
        for turn in session.get("turns", []):
            if turn.get("status") != "ok":
                continue
            message = turn.get("message")
            answer = turn.get("answer")
            if (
                isinstance(message, str)
                and message.strip()
                and isinstance(answer, str)
                and answer.strip()
            ):
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": answer})
        return history

    def _build_turn_record(
        self,
        session_id: str,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        secrets = _known_secrets()
        result_completed_at = result.get("completed_at")
        completed_at = (
            result_completed_at
            if isinstance(result_completed_at, str)
            and result_completed_at.strip()
            else _utc_now()
        )
        record = {
            "turn_id": result["turn_id"],
            "session_id": session_id,
            "created_at": result["created_at"],
            "completed_at": completed_at,
            "status": result["status"],
            "action": result["action"],
            "message": result["message"],
            "answer": result["answer"],
            "claims": copy.deepcopy(result.get("claims", [])),
            "citations": copy.deepcopy(result.get("citations", [])),
            "nlu": copy.deepcopy(result.get("nlu")),
            "evidence": copy.deepcopy(result.get("evidence", [])),
            "rejected_claims": copy.deepcopy(result.get("rejected_claims", [])),
            "insufficient_evidence": bool(
                result.get("insufficient_evidence", False)
            ),
            "error": copy.deepcopy(result.get("error")),
            "trace": copy.deepcopy(result.get("trace", [])),
        }
        return _sanitize_value(record, secrets)

    def append_result(
        self,
        session_id: str,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        normalized = normalize_session_id(session_id)
        session = self.load(normalized)
        record = self._build_turn_record(normalized, result)
        existing_ids = {turn["turn_id"] for turn in session["turns"]}
        if record["turn_id"] in existing_ids:
            raise SessionStoreError(
                "duplicate_turn_id",
                f"会话 {normalized} 已存在轮次 {record['turn_id']}，未覆盖原存档。",
                session_id=normalized,
                path=self.path_for(normalized),
            )
        session["turns"].append(record)
        session["updated_at"] = record["completed_at"]
        self._save(session)
        return session

    def _save(self, session: Mapping[str, Any]) -> Path:
        normalized = normalize_session_id(session["session_id"])
        path = self.path_for(normalized)
        validated = _validate_archive(
            session,
            expected_session_id=normalized,
            path=path,
        )
        temp_path: str | None = None
        fd: int | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=str(path.parent),
            )
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                fd = None
                json.dump(validated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            temp_path = None
        except (OSError, TypeError, ValueError) as error:
            raise SessionStoreError(
                "save_failed",
                f"保存会话存档失败：{path}（{error}）；原有存档已保留。",
                session_id=normalized,
                path=path,
            ) from error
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
        return path
