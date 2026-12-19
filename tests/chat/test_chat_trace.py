import copy
import io
import json
from pathlib import Path
from typing import Any

import pytest


def evidence_hit(
    rank: int,
    *,
    chunk_id: str | None = None,
    paper_id: str = "selfrag",
    title: str = "Self-RAG: Learning to Retrieve, Generate, and Critique",
    section: str = "3.2.2 Training the Generator Model",
    line_start: int = 50,
    line_end: int = 60,
    score: float = 1.0,
    text: str = "SELF-RAG first determines whether retrieval is needed.",
) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": score,
        "chunk_id": chunk_id or f"selfrag:test:l{line_start}-{line_end}:r{rank}",
        "paper_id": paper_id,
        "title": title,
        "section": section,
        "line_start": line_start,
        "line_end": line_end,
        "text": text,
        "source_path": f"reference/corpus/papers/text/{paper_id}.txt",
    }


def lookup_result(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk": copy.deepcopy(hit),
        "paper": {
            "paper_id": hit["paper_id"],
            "title": hit["title"],
        },
        "source_path": hit["source_path"],
        "source_lines": [{"line": hit["line_start"], "text": hit["text"]}],
    }


class FakeModel:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.unknown_usage = False

    def complete_json(
        self, messages: list[dict[str, Any]], *, stage: str
    ) -> Any:
        from myagent.chat.client import ModelResult, unknown_usage

        self.calls.append({"stage": stage, "messages": copy.deepcopy(messages)})
        response = self.responses[stage]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, ModelResult):
            return response
        usage = (
            unknown_usage()
            if self.unknown_usage
            else {
                "available": True,
                "input_tokens": 11 if stage == "NLU" else 101,
                "output_tokens": 3 if stage == "NLU" else 17,
                "total_tokens": 14 if stage == "NLU" else 118,
            }
        )
        return ModelResult(
            stage=stage,
            ok=True,
            content=response,
            model="fake-model",
            usage=usage,
            elapsed_ms=12.5 if stage == "NLU" else 34.5,
        )


class FakeRetriever:
    def __init__(
        self,
        hits: list[dict[str, Any]],
        *,
        search_error: Exception | None = None,
    ) -> None:
        self.hits = hits
        self.search_error = search_error
        self.search_calls: list[dict[str, Any]] = []
        self.lookup_calls: list[str] = []

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        self.search_calls.append({"query": query, "top_k": top_k})
        if self.search_error is not None:
            raise self.search_error
        return {"hits": copy.deepcopy(self.hits)}

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        self.lookup_calls.append(chunk_id)
        hit = next(item for item in self.hits if item["chunk_id"] == chunk_id)
        return lookup_result(hit)


def nlu_answer() -> dict[str, Any]:
    return {
        "standalone_query": "Self-RAG 每一步都会检索吗？",
        "retrieval_query": "Self-RAG retrieval token adaptive retrieval",
        "intent": "answer",
        "entities": ["Self-RAG"],
    }


def generate_answer(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": "Self-RAG 并非每一步都检索，而是按需检索。",
        "claims": [
            {
                "text": "SELF-RAG 会先判断检索是否有帮助。",
                "chunk_ids": [hit["chunk_id"]],
            }
        ],
        "insufficient_evidence": False,
    }


def test_chat_appends_versioned_jsonl_trace_with_layers(tmp_path: Path) -> None:
    from myagent.chat import chat
    from myagent.chat.trace import TRACE_SCHEMA_VERSION, TraceStore

    hits = [
        evidence_hit(rank, score=2.0 - rank * 0.1, line_start=40 + rank)
        for rank in range(1, 7)
    ]
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(hits[0]),
        }
    )
    trace_dir = tmp_path / "traces"
    session_dir = tmp_path / "sessions"

    result = chat(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever(hits),
        session_id="trace-session",
        session_dir=session_dir,
        trace_dir=trace_dir,
    )

    store = TraceStore(trace_dir)
    trace_path = store.path_for("trace-session")
    assert trace_path.exists()
    raw_lines = [
        line
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_lines) == 1
    record = json.loads(raw_lines[0])

    assert record["schema_version"] == TRACE_SCHEMA_VERSION == 1
    assert record["record_type"] == "turn_trace"
    assert record["session_id"] == "trace-session"
    assert record["turn_id"] == result["turn_id"]
    assert record["status"] == "ok"
    assert record["action"] == "answer"
    assert record["created_at"]
    assert record["completed_at"]

    assert record["user_turn"]["message"] == "Self-RAG 每一步都会检索吗？"
    assert record["nlu"]["standalone_query"] == "Self-RAG 每一步都会检索吗？"
    assert record["nlu"]["retrieval_query"].startswith("Self-RAG retrieval token")
    assert record["nlu"]["intent"] == "answer"
    assert record["nlu"]["entities"] == ["Self-RAG"]

    stages = record["stages"]
    assert [stage["stage"] for stage in stages] == [
        "NLU",
        "Retrieve",
        "Generate",
    ]
    assert [stage["status"] for stage in stages] == ["ok", "ok", "ok"]
    assert all(stage["elapsed_ms"] >= 0 for stage in stages)
    assert stages[0]["input"]["message"] == "Self-RAG 每一步都会检索吗？"
    assert stages[0]["output"]["intent"] == "answer"
    assert stages[1]["input"]["tool"] == "search_papers"
    assert stages[1]["output"]["hit_count"] == 5

    evidence = record["evidence"]
    assert len(evidence) == 5
    assert [item["rank"] for item in evidence] == [1, 2, 3, 4, 5]
    assert evidence[0]["score"] == 1.9
    assert evidence[0]["chunk_id"] == hits[0]["chunk_id"]
    assert "text" in evidence[0]

    assert record["answer"] == "Self-RAG 并非每一步都检索，而是按需检索。"
    assert record["claims"][0]["chunk_ids"] == [hits[0]["chunk_id"]]
    assert record["citations"][0]["chunk_id"] == hits[0]["chunk_id"]
    validation = record["citation_validation"]
    assert validation["status"] == "ok"
    assert validation["candidate_count"] == 5
    assert validation["accepted_claim_count"] == 1
    assert validation["rejected_claim_count"] == 0
    assert validation["resolved_chunk_ids"] == [hits[0]["chunk_id"]]

    model_requests = record["model_requests"]
    assert [item["stage"] for item in model_requests] == ["NLU", "Generate"]
    assert [item["model"] for item in model_requests] == [
        "fake-model",
        "fake-model",
    ]
    assert model_requests[0]["usage"]["input_tokens"] == 11
    assert model_requests[0]["usage_known"] is True
    assert model_requests[0]["elapsed_ms"] == 12.5
    assert model_requests[1]["usage"]["output_tokens"] == 17
    assert model_requests[1]["status"] == "ok"

    tool_calls = record["tool_calls"]
    assert [item["tool"] for item in tool_calls] == [
        "search_papers",
        "retrieve_chunk",
    ]
    assert tool_calls[0]["stage"] == "Retrieve"
    assert tool_calls[0]["arguments"] == {
        "query": "Self-RAG retrieval token adaptive retrieval",
        "top_k": 5,
    }
    assert tool_calls[0]["result_summary"]["hit_count"] == 5
    assert tool_calls[0]["result_summary"]["chunk_ids"] == [
        hit["chunk_id"] for hit in hits[:5]
    ]
    assert tool_calls[0]["status"] == "ok"
    assert tool_calls[0]["elapsed_ms"] >= 0
    assert tool_calls[1]["stage"] == "Generate"
    assert tool_calls[1]["arguments"] == {"chunk_id": hits[0]["chunk_id"]}
    assert tool_calls[1]["result_summary"]["paper_id"] == "selfrag"
    assert tool_calls[1]["result_summary"]["line_start"] == 41

    reopened = TraceStore(trace_dir).load("trace-session")
    assert reopened == [record]


def test_trace_marks_missing_usage_as_unknown(tmp_path: Path) -> None:
    from myagent.chat import chat
    from myagent.chat.trace import TraceStore

    hit = evidence_hit(1)
    model = FakeModel({"NLU": nlu_answer(), "Generate": generate_answer(hit)})
    model.unknown_usage = True

    chat(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever([hit]),
        session_id="unknown-usage",
        session_dir=tmp_path / "sessions",
        trace_dir=tmp_path / "traces",
    )

    record = TraceStore(tmp_path / "traces").load("unknown-usage")[0]
    assert all(item["usage_known"] is False for item in record["model_requests"])
    assert all(
        item["usage"]["available"] is False
        for item in record["model_requests"]
    )
    assert all(
        item["usage"]["total_tokens"] is None
        for item in record["model_requests"]
    )


def test_trace_records_retrieve_failure_skip_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.chat import chat
    from myagent.chat.trace import TraceStore, earliest_failing_stage

    secret = "sk-issue16-secret-value"
    monkeypatch.setenv("PAPERHELPER_API_KEY", secret)
    model = FakeModel({"NLU": nlu_answer()})
    retriever = FakeRetriever(
        [],
        search_error=ValueError(
            "BM25 索引已过期（stale） Authorization: Bearer "
            f"{secret} key={secret}"
        ),
    )
    trace_dir = tmp_path / "traces"

    result = chat(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
        session_id="failure",
        session_dir=tmp_path / "sessions",
        trace_dir=trace_dir,
    )

    assert result["status"] == "error"
    record = TraceStore(trace_dir).load("failure")[0]
    assert record["status"] == "error"
    assert record["error"]["stage"] == "Retrieve"
    assert [stage["status"] for stage in record["stages"]] == [
        "ok",
        "error",
        "skipped",
    ]
    assert record["stages"][2]["skip_reason"]
    assert "Retrieve" in record["stages"][2]["skip_reason"]
    assert earliest_failing_stage(record) == "Retrieve"
    assert [item["stage"] for item in record["model_requests"]] == ["NLU"]
    assert len(record["tool_calls"]) == 1
    assert record["tool_calls"][0]["tool"] == "search_papers"
    assert record["tool_calls"][0]["status"] == "error"
    assert record["tool_calls"][0]["elapsed_ms"] >= 0
    assert "stale" in record["tool_calls"][0]["error"]["message"]

    trace_text = TraceStore(trace_dir).path_for("failure").read_text(
        encoding="utf-8"
    )
    assert secret not in trace_text
    assert "Authorization" not in trace_text
    assert "Bearer sk-" not in trace_text

    session_text = (tmp_path / "sessions" / "failure.json").read_text(
        encoding="utf-8"
    )
    assert secret not in session_text
    assert "Authorization" not in session_text


def test_trace_appends_per_session_and_isolates_sessions(
    tmp_path: Path,
) -> None:
    from myagent.chat import chat
    from myagent.chat.trace import TraceStore

    hit = evidence_hit(1)
    trace_dir = tmp_path / "traces"
    session_dir = tmp_path / "sessions"
    for session_id, message in (
        ("alpha", "第一轮"),
        ("beta", "另一个会话"),
        ("alpha", "第二轮"),
    ):
        model = FakeModel({"NLU": nlu_answer(), "Generate": generate_answer(hit)})
        chat(
            message,
            model=model,
            retriever=FakeRetriever([hit]),
            session_id=session_id,
            session_dir=session_dir,
            trace_dir=trace_dir,
        )

    store = TraceStore(trace_dir)
    alpha = store.load("alpha")
    beta = store.load("beta")
    assert [record["user_turn"]["message"] for record in alpha] == [
        "第一轮",
        "第二轮",
    ]
    assert [record["user_turn"]["message"] for record in beta] == [
        "另一个会话"
    ]
    assert len({record["turn_id"] for record in alpha}) == 2
    assert all(record["session_id"] == "alpha" for record in alpha)
    assert all(record["session_id"] == "beta" for record in beta)
    alpha_lines = [
        line
        for line in store.path_for("alpha")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(alpha_lines) == 2


def test_trace_store_rejects_unsupported_version_and_duplicate_turn(
    tmp_path: Path,
) -> None:
    from myagent.chat.trace import TraceStore, TraceStoreError

    store = TraceStore(tmp_path / "traces")
    path = store.path_for("versioned")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 99,
                "record_type": "turn_trace",
                "session_id": "versioned",
                "turn_id": "turn-1",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    original = path.read_bytes()
    with pytest.raises(TraceStoreError) as error:
        store.load("versioned")
    assert error.value.kind == "unsupported_version"
    assert "schema_version=99" in str(error.value)
    assert "原追踪未改动" in str(error.value)
    assert path.read_bytes() == original

    clean_store = TraceStore(tmp_path / "clean-traces")
    record = {
        "schema_version": 1,
        "record_type": "turn_trace",
        "session_id": "clean",
        "turn_id": "turn-dup",
    }
    clean_store.append("clean", record)
    with pytest.raises(TraceStoreError) as duplicate:
        clean_store.append("clean", record)
    assert duplicate.value.kind == "duplicate_turn_id"
    lines = clean_store.path_for("clean").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(lines) == 1


def test_single_message_cli_without_session_is_still_traceable(
    tmp_path: Path,
) -> None:
    from myagent.cli import main
    from myagent.chat.trace import TraceStore

    hit = evidence_hit(1)
    trace_dir = tmp_path / "traces"
    output = io.StringIO()
    exit_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=FakeModel(
            {"NLU": nlu_answer(), "Generate": generate_answer(hit)}
        ),
        retriever=FakeRetriever([hit]),
        trace_dir=trace_dir,
        output_stream=output,
    )
    assert exit_code == 0
    assert "会话：" in output.getvalue()
    trace_files = list(trace_dir.glob("*.jsonl"))
    assert len(trace_files) == 1
    records = TraceStore(trace_dir).load(trace_files[0].stem)
    assert len(records) == 1
    assert records[0]["user_turn"]["message"] == "Self-RAG 每一步都会检索吗？"
    assert [stage["stage"] for stage in records[0]["stages"]] == [
        "NLU",
        "Retrieve",
        "Generate",
    ]


def test_trace_format_locates_slowest_model_and_tool_call() -> None:
    from myagent.chat.trace import format_trace_turn

    model_slowest = {
        "turn_id": "turn-1",
        "status": "ok",
        "action": "answer",
        "elapsed_ms": 50.0,
        "message": "测试问题",
        "model_requests": [
            {"stage": "NLU", "model": "fake-model", "elapsed_ms": 12.5},
            {"stage": "Generate", "model": "fake-model", "elapsed_ms": 34.5},
        ],
        "tool_calls": [
            {
                "stage": "Retrieve",
                "tool": "search_papers",
                "elapsed_ms": 3.25,
            }
        ],
    }
    rendered = format_trace_turn(model_slowest)
    assert "最耗时调用：模型请求（阶段=Generate，模型=fake-model），耗时 34.500ms" in rendered

    tool_slowest = copy.deepcopy(model_slowest)
    tool_slowest["tool_calls"][0]["elapsed_ms"] = 48.0
    rendered = format_trace_turn(tool_slowest)
    assert "最耗时调用：工具调用（工具=search_papers，阶段=Retrieve），耗时 48.000ms" in rendered


def test_trace_append_handles_unicode_line_separators(tmp_path: Path) -> None:
    from myagent.chat.trace import TraceStore

    store = TraceStore(tmp_path / "traces")
    message = "第一行\u2028第二行\u2029第三行"
    record = {
        "schema_version": 1,
        "record_type": "turn_trace",
        "session_id": "separators",
        "turn_id": "turn-sep-1",
        "message": message,
    }
    store.append("separators", record)
    path = store.path_for("separators")
    raw = path.read_text(encoding="utf-8")
    assert "\u2028" not in raw
    assert "\u2029" not in raw
    assert raw.count("\n") == 1
    assert store.load("separators") == [record]

    legacy_store = TraceStore(tmp_path / "legacy")
    legacy_path = legacy_store.path_for("legacy")
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_record = {
        "schema_version": 1,
        "record_type": "turn_trace",
        "session_id": "legacy",
        "turn_id": "turn-legacy-1",
        "message": "甲\u2028乙\u2029丙",
    }
    legacy_path.write_bytes(
        (json.dumps(legacy_record, ensure_ascii=False) + "\n").encode("utf-8")
    )
    assert legacy_store.load("legacy") == [legacy_record]


def test_trace_append_sync_and_replace_failures_preserve_old_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import myagent.chat.trace as trace_module
    from myagent.chat.trace import TraceStore, TraceStoreError

    store = TraceStore(tmp_path / "traces")
    first = {
        "schema_version": 1,
        "record_type": "turn_trace",
        "session_id": "atomic",
        "turn_id": "turn-1",
    }
    store.append("atomic", first)
    path = store.path_for("atomic")
    original = path.read_bytes()
    original_entries = sorted(item.name for item in path.parent.iterdir())

    def fail_fsync(fd: int) -> None:
        raise OSError("模拟 fsync 失败")

    monkeypatch.setattr(trace_module.os, "fsync", fail_fsync)
    with pytest.raises(TraceStoreError) as sync_error:
        store.append(
            "atomic",
            {
                "schema_version": 1,
                "record_type": "turn_trace",
                "session_id": "atomic",
                "turn_id": "turn-2",
            },
        )
    assert sync_error.value.kind == "save_failed"
    assert "原有追踪未改动" in str(sync_error.value)
    assert path.read_bytes() == original
    assert sorted(item.name for item in path.parent.iterdir()) == original_entries
    assert [item["turn_id"] for item in store.load("atomic")] == ["turn-1"]

    fresh_store = TraceStore(tmp_path / "fresh-traces")
    with pytest.raises(TraceStoreError) as fresh_error:
        fresh_store.append(
            "fresh",
            {
                "schema_version": 1,
                "record_type": "turn_trace",
                "session_id": "fresh",
                "turn_id": "turn-fresh",
            },
        )
    assert fresh_error.value.kind == "save_failed"
    assert "未生成追踪文件" in str(fresh_error.value)
    assert not fresh_store.path_for("fresh").exists()

    monkeypatch.undo()
    monkeypatch.setattr(trace_module.os, "fsync", os.fsync)

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("模拟原子替换失败")

    monkeypatch.setattr(trace_module.os, "replace", fail_replace)
    with pytest.raises(TraceStoreError) as replace_error:
        store.append(
            "atomic",
            {
                "schema_version": 1,
                "record_type": "turn_trace",
                "session_id": "atomic",
                "turn_id": "turn-3",
            },
        )
    assert replace_error.value.kind == "save_failed"
    assert path.read_bytes() == original
    assert sorted(item.name for item in path.parent.iterdir()) == original_entries


def test_trace_append_partial_write_failure_leaves_no_partial_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import myagent.chat.trace as trace_module
    from myagent.chat.trace import TraceStore, TraceStoreError

    store = TraceStore(tmp_path / "traces")
    store.append(
        "partial",
        {
            "schema_version": 1,
            "record_type": "turn_trace",
            "session_id": "partial",
            "turn_id": "turn-1",
        },
    )
    path = store.path_for("partial")
    original = path.read_bytes()
    real_fdopen = os.fdopen

    class PartialWriter:
        def __init__(self, handle: Any) -> None:
            self._handle = handle
            self._written = False

        def __enter__(self) -> "PartialWriter":
            self._handle.__enter__()
            return self

        def write(self, data: bytes) -> int:
            if not self._written:
                self._written = True
                self._handle.write(data[: max(1, len(data) // 2)])
                raise OSError("模拟写入中断")
            return self._handle.write(data)

        def flush(self) -> None:
            self._handle.flush()

        def fileno(self) -> int:
            return self._handle.fileno()

        def __exit__(self, *args: Any) -> Any:
            return self._handle.__exit__(*args)

    monkeypatch.setattr(
        trace_module.os,
        "fdopen",
        lambda fd, *args, **kwargs: PartialWriter(
            real_fdopen(fd, *args, **kwargs)
        ),
    )
    with pytest.raises(TraceStoreError) as error:
        store.append(
            "partial",
            {
                "schema_version": 1,
                "record_type": "turn_trace",
                "session_id": "partial",
                "turn_id": "turn-2",
            },
        )
    assert error.value.kind == "save_failed"
    assert path.read_bytes() == original
    assert [item["turn_id"] for item in store.load("partial")] == ["turn-1"]
    assert not any(
        item.name.endswith(".tmp") for item in path.parent.iterdir()
    )


def test_trace_failure_rolls_back_new_session_turn(tmp_path: Path) -> None:
    from myagent.chat import chat
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore, TraceStoreError

    hit = evidence_hit(1)
    session_store = SessionStore(tmp_path / "sessions")
    trace_store = TraceStore(tmp_path / "traces")
    chat(
        "第一轮",
        model=FakeModel(
            {"NLU": nlu_answer(), "Generate": generate_answer(hit)}
        ),
        retriever=FakeRetriever([hit]),
        session_id="rollback-existing",
        session_store=session_store,
        trace_store=trace_store,
    )
    session_path = session_store.path_for("rollback-existing")
    session_before = session_path.read_bytes()
    trace_path = trace_store.path_for("rollback-existing")
    trace_path.write_bytes(b"{broken trace json\n")
    trace_before = trace_path.read_bytes()

    with pytest.raises(TraceStoreError):
        chat(
            "第二轮",
            model=FakeModel(
                {"NLU": nlu_answer(), "Generate": generate_answer(hit)}
            ),
            retriever=FakeRetriever([hit]),
            session_id="rollback-existing",
            session_store=session_store,
            trace_store=trace_store,
        )
    assert session_path.read_bytes() == session_before
    assert len(session_store.load("rollback-existing")["turns"]) == 1
    assert trace_path.read_bytes() == trace_before

    fresh_session_id = "rollback-fresh"
    fresh_trace_path = trace_store.path_for(fresh_session_id)
    fresh_trace_path.write_bytes(b"{broken fresh trace\n")
    with pytest.raises(TraceStoreError):
        chat(
            "新会话遇到损坏追踪",
            model=FakeModel(
                {"NLU": nlu_answer(), "Generate": generate_answer(hit)}
            ),
            retriever=FakeRetriever([hit]),
            session_id=fresh_session_id,
            session_store=session_store,
            trace_store=trace_store,
        )
    assert not session_store.path_for(fresh_session_id).exists()


def test_session_append_failure_leaves_no_new_trace(tmp_path: Path) -> None:
    from myagent.chat import chat
    from myagent.chat.session import SessionStore, SessionStoreError
    from myagent.chat.trace import TraceStore

    class FailingSessionStore(SessionStore):
        def append_result(self, session_id: str, result: Any) -> dict[str, Any]:
            raise SessionStoreError(
                "save_failed", "模拟会话存档保存失败"
            )

    hit = evidence_hit(1)
    session_store = FailingSessionStore(tmp_path / "sessions")
    trace_store = TraceStore(tmp_path / "traces")
    with pytest.raises(SessionStoreError):
        chat(
            "会话保存失败",
            model=FakeModel(
                {"NLU": nlu_answer(), "Generate": generate_answer(hit)}
            ),
            retriever=FakeRetriever([hit]),
            session_id="session-fail",
            session_store=session_store,
            trace_store=trace_store,
        )
    assert not session_store.path_for("session-fail").exists()
    assert not trace_store.path_for("session-fail").exists()


def test_chat_redacts_unknown_credentials_with_distinct_env_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    from myagent.chat import chat
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore

    env_secret = "sk-env-known-800"
    unknown_bearer = "tok-unknown-bearer-801"
    unknown_basic = base64.b64encode(b"unknown:pass-802").decode("ascii")
    monkeypatch.setenv("PAPERHELPER_API_KEY", env_secret)
    model = FakeModel(
        {
            "NLU": RuntimeError(
                f"Proxy-Authorization: Basic {unknown_basic}；"
                f"Authorization: Bearer {unknown_bearer}；"
                f"env={env_secret}"
            )
        }
    )
    session_dir = tmp_path / "sessions"
    trace_dir = tmp_path / "traces"

    result = chat(
        "触发未知凭据回显",
        model=model,
        retriever=FakeRetriever([]),
        session_id="credential-e2e",
        session_dir=session_dir,
        trace_dir=trace_dir,
    )

    assert result["status"] == "error"
    combined = (
        json.dumps(result, ensure_ascii=False)
        + (session_dir / "credential-e2e.json").read_text(encoding="utf-8")
        + (trace_dir / "credential-e2e.jsonl").read_text(encoding="utf-8")
    )
    for forbidden in (
        env_secret,
        unknown_bearer,
        unknown_basic,
        "Proxy-Authorization",
        "Authorization",
        "Bearer ",
        "Basic ",
    ):
        assert forbidden not in combined


def test_trace_append_removes_nested_sensitive_keys(tmp_path: Path) -> None:
    import base64
    from myagent.chat.trace import TraceStore

    secret_basic = base64.b64encode(b"nested:secret").decode("ascii")
    store = TraceStore(tmp_path / "traces")
    store.append(
        "nested-keys",
        {
            "schema_version": 1,
            "record_type": "turn_trace",
            "session_id": "nested-keys",
            "turn_id": "turn-nested",
            "headers": {
                "Authorization": "Bearer unknown-token-xyz",
                "Proxy-Authorization": f"Basic {secret_basic}",
                "X-API-Key": "unknown-key-xyz",
                "Content-Type": "application/json",
            },
        },
    )
    path = store.path_for("nested-keys")
    raw = path.read_text(encoding="utf-8")
    loaded = store.load("nested-keys")[0]
    serialized = json.dumps(loaded, ensure_ascii=False)
    for forbidden in (
        "unknown-token-xyz",
        secret_basic,
        "unknown-key-xyz",
        "Authorization",
        "Proxy-Authorization",
        "X-API-Key",
    ):
        assert forbidden not in raw
        assert forbidden not in serialized
    assert loaded["headers"] == {"Content-Type": "application/json"}
