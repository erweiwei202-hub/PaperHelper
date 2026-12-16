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
        from myagent.client import ModelResult, unknown_usage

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
    from myagent.trace import TRACE_SCHEMA_VERSION, TraceStore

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
    from myagent.trace import TraceStore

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
    from myagent.trace import TraceStore, earliest_failing_stage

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
    from myagent.trace import TraceStore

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
    from myagent.trace import TraceStore, TraceStoreError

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
    from myagent.trace import TraceStore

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
    from myagent.trace import format_trace_turn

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
