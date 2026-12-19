import base64
import json
from pathlib import Path

import pytest


def test_sanitize_value_removes_nested_sensitive_keys_and_unknown_credentials() -> None:
    from myagent.safety import sanitize_value

    unknown_bearer = "tok-unknown-bearer-123"
    unknown_basic = base64.b64encode(b"user:unknown-pass").decode("ascii")
    payload = {
        "headers": {
            "Authorization": f"Bearer {unknown_bearer}",
            "Proxy-Authorization": f"Basic {unknown_basic}",
            "X-API-Key": "unknown-api-key-456",
            "Content-Type": "application/json",
        },
        "nested": [
            {
                "api_key": "unknown-scoped-key",
                "note": f"echo Authorization: Bearer {unknown_bearer}",
            }
        ],
        "error": (
            f"Proxy-Authorization: Basic {unknown_basic}; "
            f"Authorization: Bearer {unknown_bearer}"
        ),
        "usage": {"input_tokens": 3, "total_tokens": 5},
    }

    cleaned = sanitize_value(payload)
    serialized = json.dumps(cleaned, ensure_ascii=False)

    for forbidden in (
        "Authorization",
        "authorization",
        "Proxy-Authorization",
        "X-API-Key",
        "api_key",
        unknown_bearer,
        unknown_basic,
        "unknown-api-key-456",
        "unknown-scoped-key",
    ):
        assert forbidden not in serialized
    assert cleaned["headers"]["Content-Type"] == "application/json"
    assert cleaned["usage"] == {"input_tokens": 3, "total_tokens": 5}


def test_sanitize_sensitive_text_keeps_plain_language_and_redacts_standalone_credentials() -> None:
    from myagent.safety import sanitize_sensitive_text

    unknown_basic = base64.b64encode(b"admin:secret").decode("ascii")
    assert sanitize_sensitive_text("a basic idea with ordinary semantics") == (
        "a basic idea with ordinary semantics"
    )
    cleaned = sanitize_sensitive_text(
        f"failed: Basic {unknown_basic} and Bearer tok-abc-789 and "
        f"Proxy-Authorization: Basic {unknown_basic}"
    )
    assert unknown_basic not in cleaned
    assert "tok-abc-789" not in cleaned
    assert "Proxy-Authorization" not in cleaned
    assert "Basic " not in cleaned
    assert "Bearer " not in cleaned


@pytest.mark.parametrize(
    ("credential_text", "forbidden"),
    [
        (
            'Authorization: Digest username="alice", realm="example", '
            'nonce="nonce-secret", response="resp-secret"',
            ("Digest", "alice", "nonce-secret", "resp-secret"),
        ),
        (
            "Proxy-Authorization: AWS4-HMAC-SHA256 "
            "Credential=AKIAIOSFODNN7EXAMPLE/20261218/us-east-1/s3/aws4_request, "
            "SignedHeaders=host;x-amz-date, "
            "Signature=deadbeefcafebabe",
            (
                "AWS4-HMAC-SHA256",
                "AKIAIOSFODNN7EXAMPLE",
                "deadbeefcafebabe",
            ),
        ),
    ],
)
def test_sanitize_sensitive_text_redacts_comma_separated_auth_parameters(
    credential_text: str, forbidden: tuple[str, ...]
) -> None:
    from myagent.safety import sanitize_sensitive_text

    cleaned = sanitize_sensitive_text(f"request failed: {credential_text}")

    assert cleaned == "request failed: [REDACTED]"
    for value in forbidden:
        assert value not in cleaned


@pytest.mark.parametrize(
    "session_id",
    [
        "CON",
        "con",
        "CON.txt",
        "NUL.txt",
        "COM1.a",
        "LPT9.txt",
        "PRN",
        "AUX",
        "Alpha",
        "alpha",
        "Session",
        "session",
        "../escape",
        "trailing.",
    ],
)
def test_session_and_trace_share_safe_storage_paths(
    tmp_path: Path, session_id: str
) -> None:
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore

    session_path = SessionStore(tmp_path / "sessions").path_for(session_id)
    trace_path = TraceStore(tmp_path / "traces").path_for(session_id)
    assert session_path.stem == trace_path.stem
    for path in (session_path, trace_path):
        assert path.resolve().parent == path.parent.resolve()
        base = path.name.split(".", 1)[0].upper()
        assert base not in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM2",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
            "COM7",
            "COM8",
            "COM9",
            "LPT1",
            "LPT2",
            "LPT3",
            "LPT4",
            "LPT5",
            "LPT6",
            "LPT7",
            "LPT8",
            "LPT9",
        }


def test_case_insensitive_ids_do_not_collide_on_disk(tmp_path: Path) -> None:
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore

    ids = ["Alpha", "alpha", "CON", "con", "CON.txt", "NUL.txt", "COM1.a"]
    session_store = SessionStore(tmp_path / "sessions")
    trace_store = TraceStore(tmp_path / "traces")
    session_names = [session_store.path_for(item).name.casefold() for item in ids]
    trace_names = [trace_store.path_for(item).name.casefold() for item in ids]
    assert len(set(session_names)) == len(ids)
    assert len(set(trace_names)) == len(ids)

    def result_for(turn_id: str, message: str) -> dict:
        return {
            "turn_id": turn_id,
            "created_at": "2026-12-17T00:00:00+00:00",
            "completed_at": "2026-12-17T00:00:01+00:00",
            "status": "ok",
            "action": "answer",
            "message": message,
            "answer": "回答",
        }

    session_store.append_result("Alpha", result_for("t-upper", "大写会话"))
    session_store.append_result("alpha", result_for("t-lower", "小写会话"))
    trace_store.append(
        "Alpha",
        {
            "schema_version": 1,
            "record_type": "turn_trace",
            "session_id": "Alpha",
            "turn_id": "t-upper",
        },
    )
    trace_store.append(
        "alpha",
        {
            "schema_version": 1,
            "record_type": "turn_trace",
            "session_id": "alpha",
            "turn_id": "t-lower",
        },
    )
    assert [turn["message"] for turn in session_store.load("Alpha")["turns"]] == [
        "大写会话"
    ]
    assert [turn["message"] for turn in session_store.load("alpha")["turns"]] == [
        "小写会话"
    ]
    assert [record["turn_id"] for record in trace_store.load("Alpha")] == [
        "t-upper"
    ]
    assert [record["turn_id"] for record in trace_store.load("alpha")] == [
        "t-lower"
    ]
