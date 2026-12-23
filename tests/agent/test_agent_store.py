import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from myagent.agent_store import AgentSessionStore


def evidence(session_id: str, chunk_id: str = "chunk-1") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "source_session_id": session_id,
        "source_turn_id": "turn-1",
        "paper_id": "selfrag",
        "line_start": 52,
        "line_end": 59,
        "text": "SELF-RAG determines whether retrieval is helpful.",
    }


def citation(session_id: str, chunk_id: str = "chunk-1") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "source_session_id": session_id,
        "source_turn_id": "turn-1",
        "paper_id": "selfrag",
        "line_start": 52,
        "line_end": 59,
    }


def model_request(
    *,
    request_id: str = "request-1",
    sequence: int = 1,
    tool_call_id: str | None = None,
) -> dict[str, Any]:
    tool_calls = []
    if tool_call_id is not None:
        tool_calls.append(
            {
                "tool_call_id": tool_call_id,
                "name": "search_papers",
                "arguments": {"query": "Self-RAG adaptive retrieval"},
            }
        )
    return {
        "request_id": request_id,
        "sequence": sequence,
        "status": "ok",
        "messages": [
            {"role": "system", "content": "只使用论文工具"},
            {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        ],
        "visible_evidence_ids": [],
        "tool_calls": tool_calls,
        "response": {"action": "tool" if tool_call_id else "answer"},
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
        "elapsed_ms": 12.5,
    }


def tool_call(
    *,
    call_id: str = "tool-1",
    request_sequence: int = 1,
) -> dict[str, Any]:
    return {
        "tool_call_id": call_id,
        "request_sequence": request_sequence,
        "name": "search_papers",
        "arguments": {"query": "Self-RAG adaptive retrieval"},
        "status": "ok",
        "raw_result": {
            "candidates": [{"chunk_id": "chunk-1", "rank": 20}],
            "hits": [{"chunk_id": "chunk-1", "rank": 1}],
        },
        "visible_result": {
            "hits": [{"chunk_id": "chunk-1", "rank": 1}]
        },
        "elapsed_ms": 31.0,
    }


def complete_result(session_id: str, *, status: str = "ok") -> dict[str, Any]:
    valid = status == "ok"
    return {
        "status": status,
        "action": "answer" if valid else "error",
        "answer": "Self-RAG 按需检索。" if valid else "",
        "gaps": [],
        "evidence": [evidence(session_id)] if valid else [],
        "citations": [citation(session_id)] if valid else [],
        "usage": {
            "input_tokens": 20,
            "output_tokens": 8,
            "total_tokens": 28,
        },
        "termination_events": [{"type": "final_answer" if valid else "model_error"}],
        "error": None if valid else {"kind": "timeout", "message": "超时"},
    }


def started_turn(tmp_path: Path, session_id: str = "s1") -> tuple[Any, dict]:
    store = AgentSessionStore(tmp_path)
    started = store.begin_attempt(
        session_id,
        "Self-RAG 每一步都会检索吗？",
        config={"strategy": "p1-dr", "model": "fixed-test"},
        budget={"model_calls": 4, "tool_calls": 2},
    )
    return store, started


def test_complete_attempt_records_call_backfill_and_persists_usage(
    tmp_path: Path,
) -> None:
    store, started = started_turn(tmp_path)
    session_id = started["session_id"]
    store.append_model_request(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        model_request(tool_call_id="tool-1"),
    )
    store.record_tool_call(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        tool_call(),
    )
    store.append_model_request(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        model_request(request_id="request-2", sequence=2),
    )
    before_completion = store.load(session_id)["turns"][0]["attempts"][0]
    assert before_completion["usage"] == {
        "available": True,
        "input_tokens": 20,
        "output_tokens": 8,
        "total_tokens": 28,
        "known_subtotals": {
            "input_tokens": 20,
            "output_tokens": 8,
            "total_tokens": 28,
        },
        "request_count": 2,
        "complete_request_count": 2,
    }
    store.complete_attempt(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        complete_result(session_id),
    )
    store.select_scoring_attempt(
        session_id,
        started["turn_id"],
        started["attempt_id"],
    )

    session = store.load(session_id)
    attempt = session["turns"][0]["attempts"][0]
    assert [item["sequence"] for item in attempt["model_requests"]] == [1, 2]
    assert attempt["model_requests"][0]["messages"][1] == {
        "role": "user",
        "content": "Self-RAG 每一步都会检索吗？",
    }
    assert attempt["tool_calls"][0]["raw_result"]["candidates"][0]["rank"] == 20
    assert attempt["tool_calls"][0]["visible_result"]["hits"][0]["rank"] == 1
    assert attempt["citations"][0]["chunk_id"] == "chunk-1"
    assert attempt["usage"]["total_tokens"] == 28
    assert attempt["status"] == "ok"
    assert session["turns"][0]["scoring_attempt_id"] == started["attempt_id"]

    with pytest.raises(Exception) as caught:
        store.record_tool_call(
            session_id,
            started["turn_id"],
            started["attempt_id"],
            tool_call(call_id="tool-late", request_sequence=2),
        )
    assert caught.value.kind == "attempt_closed"


def test_failed_attempt_is_preserved_and_successful_retry_can_score(
    tmp_path: Path,
) -> None:
    store, first = started_turn(tmp_path)
    session_id = first["session_id"]
    store.complete_attempt(
        session_id,
        first["turn_id"],
        first["attempt_id"],
        complete_result(session_id, status="error"),
    )
    second = store.begin_attempt(
        session_id,
        turn_id=first["turn_id"],
        config={"strategy": "p1-dr", "model": "fixed-test"},
        budget={"model_calls": 4, "tool_calls": 2},
    )
    store.complete_attempt(
        session_id,
        second["turn_id"],
        second["attempt_id"],
        complete_result(session_id),
    )
    store.select_scoring_attempt(
        session_id, first["turn_id"], second["attempt_id"]
    )

    turn = store.load(session_id)["turns"][0]
    assert [attempt["status"] for attempt in turn["attempts"]] == [
        "error",
        "ok",
    ]
    assert turn["attempts"][0]["error"]["kind"] == "timeout"
    assert turn["scoring_attempt_id"] == second["attempt_id"]

    with pytest.raises(Exception) as caught:
        store.select_scoring_attempt(
            session_id, first["turn_id"], first["attempt_id"]
        )
    assert caught.value.kind == "scoring_attempt_already_selected"


def test_recover_seals_running_attempt_without_rescoring(tmp_path: Path) -> None:
    store, first = started_turn(tmp_path)
    session_id = first["session_id"]
    retry = store.begin_attempt(
        session_id,
        first["message"],
        turn_id=first["turn_id"],
        config={"strategy": "p1-dr"},
    )
    store.complete_attempt(
        session_id,
        first["turn_id"],
        first["attempt_id"],
        complete_result(session_id),
    )
    store.select_scoring_attempt(
        session_id, first["turn_id"], first["attempt_id"]
    )
    pending_request = model_request(request_id="request-pending")
    pending_request["status"] = "running"
    pending_request.pop("response")
    store.append_model_request(
        session_id,
        retry["turn_id"],
        retry["attempt_id"],
        pending_request,
    )

    report = store.recover(session_id)
    assert report["interrupted_attempts"] == [
        {"turn_id": first["turn_id"], "attempt_id": retry["attempt_id"]}
    ]
    assert report["scored_turn_ids"] == [first["turn_id"]]
    turn = store.load(session_id)["turns"][0]
    assert turn["attempts"][1]["status"] == "interrupted"
    assert turn["attempts"][1]["action"] == "interrupted"
    assert turn["attempts"][1]["model_requests"][0]["status"] == "error"
    assert turn["attempts"][1]["model_requests"][0]["error"]["kind"] == "interrupted"
    assert turn["scoring_attempt_id"] == first["attempt_id"]

    with pytest.raises(Exception) as caught:
        store.complete_attempt(
            session_id,
            retry["turn_id"],
            retry["attempt_id"],
            complete_result(session_id),
        )
    assert caught.value.kind == "attempt_closed"


def test_completion_and_scoring_selection_are_saved_together(
    tmp_path: Path,
) -> None:
    store, started = started_turn(tmp_path)
    session_id = started["session_id"]
    completed = store.complete_attempt(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        complete_result(session_id),
        select_scoring=True,
    )
    turn = store.load(session_id)["turns"][0]
    assert completed["status"] == "ok"
    assert turn["scoring_attempt_id"] == started["attempt_id"]


def test_recover_selects_first_success_without_an_existing_choice(
    tmp_path: Path,
) -> None:
    store, first = started_turn(tmp_path)
    session_id = first["session_id"]
    store.complete_attempt(
        session_id,
        first["turn_id"],
        first["attempt_id"],
        complete_result(session_id),
    )
    retry = store.begin_attempt(
        session_id,
        turn_id=first["turn_id"],
        config={"strategy": "p1-dr"},
    )
    report = store.recover(session_id)
    assert report["interrupted_attempts"] == [
        {"turn_id": first["turn_id"], "attempt_id": retry["attempt_id"]}
    ]
    assert report["scored_turn_ids"] == [first["turn_id"]]
    assert (
        store.load(session_id)["turns"][0]["scoring_attempt_id"]
        == first["attempt_id"]
    )


def test_recover_does_not_select_noncompliant_success(
    tmp_path: Path,
) -> None:
    store = AgentSessionStore(tmp_path)
    first = store.begin_attempt(
        "s1",
        "Self-RAG 每一步都会检索吗？",
        config={
            "strategy": "p1-dr",
            "model": "fixed-test",
            "max_model_calls": 1,
            "max_searches": 1,
            "max_tool_calls": 1,
        },
        budget={"model_calls": 1, "search_calls": 2, "tool_calls": 2},
    )
    session_id = first["session_id"]
    result = complete_result(session_id)
    result["budget"] = {
        "model_calls": 1,
        "search_calls": 2,
        "tool_calls": 2,
    }
    store.complete_attempt(
        session_id,
        first["turn_id"],
        first["attempt_id"],
        result,
        select_scoring=False,
    )
    retry = store.begin_attempt(
        session_id,
        turn_id=first["turn_id"],
        config={"strategy": "p1-dr"},
    )

    report = store.recover(session_id)

    assert report["interrupted_attempts"] == [
        {"turn_id": first["turn_id"], "attempt_id": retry["attempt_id"]}
    ]
    assert report["scored_turn_ids"] == []
    assert (
        store.load(session_id)["turns"][0]["scoring_attempt_id"] is None
    )


def test_sessions_are_isolated_and_cross_session_citation_is_rejected(
    tmp_path: Path,
) -> None:
    store, first = started_turn(tmp_path, "s1")
    assert store.load("s2")["turns"] == []
    result = complete_result("s2")
    with pytest.raises(Exception) as caught:
        store.complete_attempt(
            "s2",
            first["turn_id"],
            first["attempt_id"],
            result,
        )
    assert caught.value.kind == "turn_not_found"

    started_s2 = store.begin_attempt("s2", "新会话问题")
    with pytest.raises(Exception) as caught:
        store.complete_attempt(
            "s2",
            started_s2["turn_id"],
            started_s2["attempt_id"],
            complete_result("s1"),
        )
    assert caught.value.kind == "invalid_record"
    assert store.load("s2")["turns"][0]["attempts"][0]["status"] == "running"


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    store = AgentSessionStore(tmp_path)
    path = store.path_for("dup")
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"schema_version":1,"schema_version":1,"session_id":"dup"}',
        encoding="utf-8",
    )
    with pytest.raises(Exception) as caught:
        store.load("dup")
    assert caught.value.kind == "corrupt_archive"


def test_secrets_are_removed_before_writing(tmp_path: Path) -> None:
    store = AgentSessionStore(tmp_path)
    secret = "sk-test-secret"
    started = store.begin_attempt(
        "s1",
        "问题",
        config={"api_key": secret, "headers": {"Authorization": f"Bearer {secret}"}},
        extra_secrets=(secret,),
    )
    raw = store.path_for("s1").read_text(encoding="utf-8")
    assert secret not in raw
    assert "api_key" not in raw
    assert store.load("s1", extra_secrets=(secret,))["turns"][0]["turn_id"] == started[
        "turn_id"
    ]


def test_terminal_result_cannot_rewrite_attempt_identity_or_leave_partial_write(
    tmp_path: Path,
) -> None:
    store, started = started_turn(tmp_path)
    session_id = started["session_id"]
    before = store.path_for(session_id).read_bytes()
    bad = complete_result(session_id)
    bad["attempt_id"] = "replacement"
    with pytest.raises(Exception):
        store.complete_attempt(
            session_id,
            started["turn_id"],
            started["attempt_id"],
            bad,
        )
    assert store.path_for(session_id).read_bytes() == before
    assert store.load(session_id)["turns"][0]["attempts"][0]["status"] == "running"


def test_trace_jsonl_keeps_events_and_is_session_scoped(tmp_path: Path) -> None:
    store = AgentSessionStore(tmp_path)
    first = store.append_trace_event(
        "s1", "model_request", {"sequence": 1}, turn_id="t1"
    )
    second = store.append_trace_event(
        "s1", "tool_call", {"tool_call_id": "c1"}, turn_id="t1"
    )
    store.append_trace_event("s2", "turn_started", {"message": "另一个问题"})
    events = store.trace_events("s1")
    assert [event["event_id"] for event in events] == [
        first["event_id"],
        second["event_id"],
    ]
    assert [event["type"] for event in events] == ["model_request", "tool_call"]
    assert [event["type"] for event in store.trace_events("s2")] == [
        "turn_started"
    ]


def test_trace_rejects_wrong_session_and_corrupt_version(tmp_path: Path) -> None:
    store = AgentSessionStore(tmp_path)
    record = store.append_trace_event("s1", "turn_started", {"message": "问题"})
    path = store.trace_path_for("s1")
    wrong = dict(record)
    wrong["session_id"] = "s2"
    path.write_text(
        json.dumps(wrong, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with pytest.raises(Exception) as caught:
        store.trace_events("s1")
    assert caught.value.kind == "corrupt_archive"


def test_append_request_allows_tool_result_to_arrive_in_next_atomic_write(
    tmp_path: Path,
) -> None:
    store, started = started_turn(tmp_path)
    session_id = started["session_id"]
    store.append_model_request(
        session_id,
        started["turn_id"],
        started["attempt_id"],
        model_request(tool_call_id="tool-1"),
    )
    assert (
        store.load(session_id)["turns"][0]["attempts"][0]["model_requests"][0][
            "tool_calls"
        ][0]["tool_call_id"]
        == "tool-1"
    )


def test_concurrent_session_writers_preserve_both_turns(tmp_path: Path) -> None:
    class PausedStore(AgentSessionStore):
        def _save(self, session, **kwargs):
            if threading.current_thread().name == "writer-a":
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("等待释放保存超时")
            return super()._save(session, **kwargs)

    entered = threading.Event()
    release = threading.Event()
    errors: list[Exception] = []
    store_a = PausedStore(tmp_path)
    store_b = AgentSessionStore(tmp_path)

    def write_a() -> None:
        try:
            store_a.begin_attempt("shared", "question A")
        except Exception as error:
            errors.append(error)

    def write_b() -> None:
        try:
            store_b.begin_attempt("shared", "question B")
        except Exception as error:
            errors.append(error)

    writer_a = threading.Thread(target=write_a, name="writer-a")
    writer_b = threading.Thread(target=write_b, name="writer-b")
    writer_a.start()
    assert entered.wait(5)
    writer_b.start()
    time.sleep(0.05)
    assert writer_b.is_alive()
    release.set()
    writer_a.join(5)
    writer_b.join(5)

    assert errors == []
    assert [turn["message"] for turn in store_b.load("shared")["turns"]] == [
        "question A",
        "question B",
    ]


def test_retry_rejects_a_different_question_before_creating_attempt(
    tmp_path: Path,
) -> None:
    store, first = started_turn(tmp_path)
    store.complete_attempt(
        first["session_id"],
        first["turn_id"],
        first["attempt_id"],
        complete_result(first["session_id"], status="error"),
    )

    with pytest.raises(Exception) as caught:
        store.begin_attempt(
            first["session_id"],
            "different question",
            turn_id=first["turn_id"],
        )

    assert caught.value.kind == "turn_message_mismatch"
    turn = store.load(first["session_id"])["turns"][0]
    assert len(turn["attempts"]) == 1
    assert turn["message"] == "Self-RAG 每一步都会检索吗？"


def test_scored_turn_rejects_another_execution(tmp_path: Path) -> None:
    store, first = started_turn(tmp_path)
    store.complete_attempt(
        first["session_id"],
        first["turn_id"],
        first["attempt_id"],
        complete_result(first["session_id"]),
        select_scoring=True,
    )

    with pytest.raises(Exception) as caught:
        store.begin_attempt(
            first["session_id"],
            first["message"],
            turn_id=first["turn_id"],
        )

    assert caught.value.kind == "turn_already_scored"
    attempts = store.load(first["session_id"])["turns"][0]["attempts"]
    assert [(item["status"], item["action"]) for item in attempts] == [
        ("ok", "answer")
    ]


def test_attempt_started_before_scoring_is_sealed_without_replacing_winner(
    tmp_path: Path,
) -> None:
    store, first = started_turn(tmp_path)
    second = store.begin_attempt(
        first["session_id"],
        first["message"],
        turn_id=first["turn_id"],
    )

    store.complete_attempt(
        first["session_id"],
        first["turn_id"],
        first["attempt_id"],
        complete_result(first["session_id"]),
        select_scoring=True,
    )
    completed = store.complete_attempt(
        first["session_id"],
        first["turn_id"],
        second["attempt_id"],
        complete_result(first["session_id"]),
        select_scoring=True,
    )

    turn = store.load(first["session_id"])["turns"][0]
    assert [attempt["status"] for attempt in turn["attempts"]] == ["ok", "ok"]
    assert turn["scoring_attempt_id"] == first["attempt_id"]
    assert completed["selected_for_scoring"] is False
