"""共享安全工具：凭据脱敏、敏感字段清理与安全存储路径。"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


API_KEY_ENV = "PAPERHELPER_API_KEY"

_AUTH_HEADER_RE = re.compile(
    r"""(?ix)
    (?P<header>["']?\b(?:proxy[-_])?authorization\b["']?\s*[:=]\s*)
    (?:
        "(?:[^"\\]|\\.)*"
        | '(?:[^'\\]|\\.)*'
        | [^\r\n,;}]+
    )
    """
)
_API_KEY_HEADER_RE = re.compile(
    r"""(?ix)
    (?P<header>["']?\b(?:x[-_])?api[-_]?key\b["']?\s*[:=]\s*)
    (?:
        "(?:[^"\\]|\\.)*"
        | '(?:[^'\\]|\\.)*'
        | [^\s,;"'}]+
    )
    """
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[^\s,;\"'}]+")
_BASIC_RE = re.compile(
    r"(?i:\bbasic)\s+([A-Za-z0-9+/]+={0,2})"
)
_SAFE_STORAGE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_HASHED_STORAGE_ID = re.compile(r"^session-[0-9a-f]{64}$")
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
    "api-key",
    "apikey",
    "x-api-key",
    "xapikey",
}


class SessionInputError(ValueError):
    """会话 ID 或会话调用参数非法。"""


def normalize_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id.strip():
        raise SessionInputError("会话 ID 不能为空。")
    return session_id.strip()


def new_session_id() -> str:
    return f"session-{uuid.uuid4().hex}"


def _redact_basic(match: re.Match[str]) -> str:
    token = match.group(1)
    if len(token) < 4:
        return match.group(0)
    padded = token + "=" * (-len(token) % 4)
    try:
        decoded = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return match.group(0)
    if b":" not in decoded:
        return match.group(0)
    return "[REDACTED]"


def sanitize_sensitive_text(
    text: str, secrets: Sequence[str] = ()
) -> str:
    """移除认证头、Bearer/Basic/代理凭据与已知密钥。"""
    cleaned = str(text)
    cleaned = _AUTH_HEADER_RE.sub("[REDACTED]", cleaned)
    cleaned = _API_KEY_HEADER_RE.sub("[REDACTED]", cleaned)
    cleaned = _BEARER_RE.sub("[REDACTED]", cleaned)
    cleaned = _BASIC_RE.sub(_redact_basic, cleaned)
    ordered_secrets = sorted(
        {str(secret) for secret in secrets if secret},
        key=len,
        reverse=True,
    )
    for secret in ordered_secrets:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _AUTH_HEADER_RE.sub("[REDACTED]", cleaned)
    cleaned = _API_KEY_HEADER_RE.sub("[REDACTED]", cleaned)
    return cleaned


def _is_sensitive_key(key: Any) -> bool:
    normalized = str(key).strip().lower().replace("_", "-")
    return normalized in _SENSITIVE_KEYS


def sanitize_value(
    value: Any, secrets: Sequence[str] = ()
) -> Any:
    """递归清理敏感键，并对字符串值执行脱敏。"""
    if isinstance(value, str):
        return sanitize_sensitive_text(value, secrets)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if _is_sensitive_key(key):
                continue
            cleaned[str(key)] = sanitize_value(item, secrets)
        return cleaned
    if isinstance(value, list):
        return [sanitize_value(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_value(item, secrets) for item in value)
    return value


def known_secrets(*extra: str) -> tuple[str, ...]:
    """返回环境密钥与调用方补充密钥（去重且非空）。"""
    candidates = [os.environ.get(API_KEY_ENV, ""), *extra]
    return tuple(
        dict.fromkeys(
            str(item)
            for item in candidates
            if item is not None and str(item)
        )
    )


def _is_windows_reserved_name(session_id: str) -> bool:
    base = session_id.split(".", 1)[0].rstrip(" .").upper()
    return base in _WINDOWS_RESERVED_NAMES


def storage_filename(session_id: str, suffix: str) -> str:
    """为会话标识生成跨平台安全且大小写不冲突的文件名。"""
    if (
        _SAFE_STORAGE_ID.fullmatch(session_id)
        and not _HASHED_STORAGE_ID.fullmatch(session_id)
        and not _is_windows_reserved_name(session_id)
    ):
        return f"{session_id}{suffix}"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return f"session-{digest}{suffix}"


def safe_storage_path(
    directory: Path | str, session_id: str, suffix: str
) -> Path:
    return Path(directory) / storage_filename(session_id, suffix)
