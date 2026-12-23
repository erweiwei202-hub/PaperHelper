from __future__ import annotations

import io
import json
import time
from copy import deepcopy
from typing import Any

import pytest

from myagent.agent_store import AgentSessionStore
from myagent.cli import main
from myagent.client import ModelResult
from myagent.paper_agent import (
    AgentConfig,
    AgentInputError,
    AgentSchemaError,
    run_agent_turn,
)


def _hit(chunk_id: str, *, paper_id: str = "selfrag", rank: int = 1) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "title": "Self-RAG" if paper_id == "selfrag" else "Reflexion",
        "section": "method",
        "line_start": 50 + rank,
        "line_end": 59 + rank,
        "text": f"{paper_id} evidence text for {chunk_id}",
        "source_path": f"reference/corpus/papers/text/{paper_id}.txt",
        "score": 0.9,
        "rank": rank,
        "corpus_version": "corpus-v1",
        "chunking_version": "chunks-v1:chunk-v1",
    }


class FakeRetriever:
    strategy = "p1-dr"

    def __init__(self) -> None:
        self.by_id = {
            "selfrag:good": _hit("selfrag:good"),
            "reflexion:good": _hit("reflexion:good", paper_id="reflexion", rank=2),
            "old:one": _hit("old:one", paper_id="old", rank=1),
        }
        self.search_calls: list[tuple[str, int]] = []
        self.lookups: list[str] = []
        self.identity = {
            "corpus_sha256": "corpus-v1",
            "chunks_sha256": "chunks-v1",
            "chunk_config_sha256": "chunk-v1",
        }

    def search_papers(self, query: str, *, top_k: int = 5) -> dict[str, Any]:
        self.search_calls.append((query, top_k))
        if "empty" in query:
            hits: list[dict[str, Any]] = []
        elif "reflexion" in query.lower():
            hits = [deepcopy(self.by_id["reflexion:good"])]
        else:
            hits = [
                deepcopy(self.by_id["selfrag:good"]),
                deepcopy(self.by_id["reflexion:good"]),
            ]
        return {
            "hits": hits,
            "resource_identity": deepcopy(self.identity),
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        self.lookups.append(chunk_id)
        if chunk_id not in self.by_id:
            raise ValueError(f"未找到块 ID：{chunk_id}")
        return {"chunk": deepcopy(self.by_id[chunk_id])}

    def current_resource_identity(self) -> dict[str, str]:
        return deepcopy(self.identity)


class ScriptedModel:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def complete_json(self, messages, *, stage):
        self.calls.append(deepcopy(list(messages)))
        if not self.responses:
            raise AssertionError("测试模型响应已用尽")
        content = self.responses.pop(0)
        return ModelResult(
            stage=stage,
            ok=True,
            content=content,
            model="fixed-model",
            usage={
                "available": True,
                "input_tokens": 20,
                "output_tokens": 5,
                "total_tokens": 25,
            },
            elapsed_ms=1.0,
        )


def test_native_summary_triggers_on_old_history_and_is_not_evidence() -> None:
    model = ScriptedModel(
        [
            {"summary": "旧对话只保留一个背景条件。"},
            {
                "action": "capability",
                "answer": "根据当前可用信息说明能力。",
                "claims": [],
                "gaps": [],
            },
        ]
    )
    history = [
        {"message": "甲" * 1_500, "answer": "收到。"}
        for _ in range(4)
    ]
    history.extend(
        {"message": "最近问题", "answer": "最近回答。"}
        for _ in range(2)
    )

    result = run_agent_turn(
        "当前问题",
        model=model,
        retriever=FakeRetriever(),
        history=history,
        config=AgentConfig(
            context_strategy="N",
            max_input_tokens=3_000,
            reserve_output_tokens=1_000,
            recent_turns=2,
            max_model_calls=3,
        ),
    )

    assert result["status"] == "ok"
    assert result["counters"]["native_summary_calls"] == 1
    assert result["counters"]["model_calls"] == 2
    assert result["model_requests"][0]["stage"] == "native_summary"
    assert result["native_summary_events"][0]["accepted"] is True
    assert any(
        "<native_conversation_summary>\n" in str(message.get("content", ""))
        for message in model.calls[1]
    )
    assert result["evidence"] == []


def test_native_summary_counts_history_evidence_toward_budget() -> None:
    model = ScriptedModel(
        [
            {"summary": "旧对话只保留一个背景条件。"},
            {
                "action": "capability",
                "answer": "根据当前可用信息说明能力。",
                "claims": [],
                "gaps": [],
            },
        ]
    )
    old_evidence = _hit("old:one")
    old_evidence["text"] = "证" * 4_000
    history = [
        {
            "message": "旧问题",
            "answer": "旧回答。",
            "evidence": [deepcopy(old_evidence)],
        }
        for _ in range(4)
    ]
    history.extend(
        {"message": "最近问题", "answer": "最近回答。"}
        for _ in range(2)
    )

    result = run_agent_turn(
        "当前问题",
        model=model,
        retriever=FakeRetriever(),
        history=history,
        config=AgentConfig(
            context_strategy="N",
            max_input_tokens=3_000,
            reserve_output_tokens=1_000,
            recent_turns=2,
            max_model_calls=3,
        ),
    )

    assert result["status"] == "ok"
    assert result["counters"]["native_summary_calls"] == 1
    assert result["native_summary_events"][0]["triggered"] is True
    assert result["evidence"] == []


def test_agent_loop_backfills_tool_id_and_verifies_claims() -> None:
    retriever = FakeRetriever()
    model = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "id": "call-search",
                        "name": "search_papers",
                        "arguments": {"query": "Self-RAG retrieval", "top_k": 20},
                    }
                ],
            },
            {
                "action": "answer",
                "answer": "Self-RAG 使用检索与自评。",
                "claims": [
                    {
                        "text": "Self-RAG 使用检索与自评。",
                        "chunk_ids": ["selfrag:good"],
                    }
                ],
                "gaps": [],
            },
        ]
    )

    result = run_agent_turn(
        "Self-RAG 怎么工作？",
        model=model,
        retriever=retriever,
        session_id="session-loop",
        config=AgentConfig(max_input_tokens=6000),
    )

    assert result["action"] == "answer"
    assert result["termination_reason"] == "answer"
    assert result["claims"][0]["chunk_ids"] == ["selfrag:good"]
    assert result["citations"][0]["chunk_id"] == "selfrag:good"
    assert result["citations"][0]["verified"] is True
    assert retriever.search_calls == [("Self-RAG retrieval", 5)]
    assert result["tool_calls"][0]["tool_call_id"] == "call-search"
    assert result["tool_calls"][0]["status"] == "ok"
    assert result["tool_calls"][0]["visible_result"]["result"]["count"] == 2
    tool_message = next(
        item
        for item in model.calls[1]
        if item.get("role") == "tool"
        and item.get("tool_call_id") == "call-search"
    )
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call-search"
    assert json_loads(tool_message["content"])["ok"] is True
    assert result["usage"] == {
        "available": True,
        "input_tokens": 40,
        "output_tokens": 10,
        "total_tokens": 50,
        "known_subtotals": {
            "input_tokens": 40,
            "output_tokens": 10,
            "total_tokens": 50,
        },
        "request_count": 2,
        "complete_request_count": 2,
    }


def test_unprovided_and_changed_citations_are_rejected_as_partial() -> None:
    retriever = FakeRetriever()
    model = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "search_papers",
                        "arguments": {"query": "Self-RAG retrieval"},
                    }
                ],
            },
            {
                "action": "answer",
                "answer": "两侧都已证明。",
                "claims": [
                    {
                        "text": "第一侧成立。",
                        "chunk_ids": ["selfrag:good"],
                    },
                    {
                        "text": "第二侧也成立。",
                        "chunk_ids": ["not-provided"],
                    },
                ],
                "gaps": [],
            },
        ]
    )

    result = run_agent_turn(
        "比较两篇论文",
        model=model,
        retriever=retriever,
        session_id="session-partial",
    )

    assert result["action"] == "partial_answer"
    assert [item["text"] for item in result["claims"]] == ["第一侧成立。"]
    assert result["rejected_claims"][0]["invalid_chunk_ids"] == ["not-provided"]
    assert result["answer"] == "第一侧成立。"
    assert "证据" in result["gaps"][0]
    assert {item["chunk_id"] for item in result["citations"]} == {"selfrag:good"}


def test_clarify_cannot_bypass_claim_validation() -> None:
    model = ScriptedModel(
        [
            {
                "action": "clarify",
                "answer": "请比较准确率。",
                "claims": [
                    {
                        "text": "未经检索的论文事实。",
                        "chunk_ids": ["fabricated"],
                    }
                ],
                "gaps": [],
            }
        ]
    )
    result = run_agent_turn(
        "比较两篇论文",
        model=model,
        retriever=FakeRetriever(),
        session_id="session-clarify-claim",
    )
    assert result["action"] == "insufficient_evidence"
    assert result["citations"] == []
    assert result["rejected_claims"]


def test_new_session_cannot_retrieve_old_session_directory() -> None:
    retriever = FakeRetriever()
    old_turn = {
        "turn_id": "turn-old",
        "session_id": "session-old",
        "message": "旧问题",
        "answer": "旧回答",
        "evidence": [
            {
                **_hit("old:one", paper_id="old"),
                "turn_id": "turn-old",
            }
        ],
    }
    model = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "retrieve_chunk",
                        "arguments": {"chunk_id": "old:one"},
                    }
                ],
            },
            {
                "action": "insufficient_evidence",
                "answer": "当前会话没有该证据。",
                "claims": [],
                "gaps": ["缺少可回查正文"],
            },
        ]
    )

    result = run_agent_turn(
        "回到旧问题",
        model=model,
        retriever=retriever,
        session_id="session-new",
        history=[old_turn],
    )

    assert result["tool_calls"][0]["status"] == "error"
    assert result["tool_calls"][0]["error"]["kind"] == "tool_not_allowed" or (
        result["tool_calls"][0]["error"]["kind"] == "chunk_not_available"
    )
    assert "old:one" not in result["evidence_directory"]
    assert "old:one" not in result["evidence"]


def test_history_evidence_with_other_session_source_is_ignored() -> None:
    retriever = FakeRetriever()
    history = [
        {
            "turn_id": "turn-other",
            "session_id": "session-current",
            "turn_position": 1,
            "message": "旧问题",
            "answer": "旧回答",
            "evidence": [
                {
                    **_hit("old:one", paper_id="old"),
                    "turn_id": "turn-other",
                    "source_session_id": "session-other",
                }
            ],
        }
    ]
    model = ScriptedModel(
        [
            {
                "action": "insufficient_evidence",
                "answer": "不能使用其他会话证据。",
                "claims": [],
                "gaps": ["跨会话证据已排除"],
            }
        ]
    )
    result = run_agent_turn(
        "回到旧问题",
        model=model,
        retriever=retriever,
        session_id="session-current",
        history=history,
    )
    assert result["evidence"] == []
    assert result["evidence_directory"] == []


def test_changed_live_version_prevents_history_reuse() -> None:
    retriever = FakeRetriever()
    retriever.identity["corpus_sha256"] = "corpus-v2"
    history = [
        {
            "turn_id": "turn-version",
            "session_id": "session-version",
            "turn_position": 1,
            "message": "旧问题",
            "answer": "旧回答",
            "evidence": [
                {
                    **_hit("old:one", paper_id="old"),
                    "turn_id": "turn-version",
                    "source_session_id": "session-version",
                }
            ],
        }
    ]
    model = ScriptedModel(
        [
            {
                "action": "answer",
                "answer": "沿用旧版本。",
                "claims": [
                    {"text": "旧结论。", "chunk_ids": ["old:one"]}
                ],
                "gaps": [],
            }
        ]
    )
    result = run_agent_turn(
        "刚才那篇怎么说？",
        model=model,
        retriever=retriever,
        session_id="session-version",
        history=history,
    )
    assert result["action"] == "insufficient_evidence"
    assert result["citations"] == []
    assert result["history_checks"][0]["status"] == "rejected"


def test_strategy_a_does_not_inject_evidence_outside_recent_window() -> None:
    retriever = FakeRetriever()
    history: list[dict[str, Any]] = [
        {
            "turn_id": "turn-old",
            "session_id": "session-a",
            "turn_position": 1,
            "message": "旧问题",
            "answer": "旧回答",
            "evidence": [
                {
                    **_hit("old:one", paper_id="old"),
                    "turn_id": "turn-old",
                    "source_session_id": "session-a",
                }
            ],
        }
    ]
    history.extend(
        {
            "turn_id": f"turn-{position}",
            "session_id": "session-a",
            "turn_position": position,
            "message": f"中间问题 {position}",
            "answer": f"中间回答 {position}",
            "evidence": [],
        }
        for position in (2, 3, 4)
    )
    model = ScriptedModel(
        [
            {
                "action": "answer",
                "answer": "直接引用旧证据。",
                "claims": [
                    {"text": "旧结论。", "chunk_ids": ["old:one"]}
                ],
                "gaps": [],
            }
        ]
    )
    result = run_agent_turn(
        "刚才那篇怎么说？",
        model=model,
        retriever=retriever,
        session_id="session-a",
        history=history,
        config=AgentConfig(context_strategy="A", recent_turns=1),
    )
    assert result["action"] == "insufficient_evidence"
    assert result["evidence"] == []
    assert result["evidence_directory"] == []


def test_same_session_old_evidence_needs_retrieve_before_it_can_be_cited(
    tmp_path,
) -> None:
    retriever = FakeRetriever()
    history: list[dict[str, Any]] = [
        {
            "turn_id": "turn-001",
            "session_id": "session-resume",
            "turn_position": 1,
            "message": "旧问题",
            "answer": "旧回答",
            "evidence": [
                {
                    **_hit("old:one", paper_id="old"),
                    "turn_id": "turn-001",
                }
            ],
        }
    ]
    history.extend(
        {
            "turn_id": f"turn-00{position}",
            "session_id": "session-resume",
            "turn_position": position,
            "message": f"中间问题 {position}",
            "answer": f"中间回答 {position}",
            "evidence": [],
        }
        for position in (2, 3, 4)
    )
    first_attempt = ScriptedModel(
        [
            {
                "action": "answer",
                "answer": "只凭目录作答。",
                "claims": [
                    {"text": "旧结论。", "chunk_ids": ["old:one"]}
                ],
                "gaps": [],
            }
        ]
    )
    no_retrieve = run_agent_turn(
        "刚才那篇怎么说？",
        model=first_attempt,
        retriever=retriever,
        session_id="session-resume",
        history=history,
        config=AgentConfig(context_strategy="B", recent_turns=1),
    )
    assert no_retrieve["action"] == "insufficient_evidence"
    assert no_retrieve["citations"] == []

    with_retrieve = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "retrieve_chunk",
                        "arguments": {"chunk_id": "old:one"},
                    }
                ],
            },
            {
                "action": "answer",
                "answer": "旧结论。",
                "claims": [
                    {"text": "旧结论。", "chunk_ids": ["old:one"]}
                ],
                "gaps": [],
            },
        ]
    )
    retrieved = run_agent_turn(
        "刚才那篇怎么说？",
        model=with_retrieve,
        retriever=retriever,
        session_id="session-resume",
        history=history,
        config=AgentConfig(context_strategy="B", recent_turns=1),
        store=AgentSessionStore(tmp_path / "old-evidence-store"),
    )
    assert retrieved["action"] == "answer"
    assert retrieved["citations"][0]["chunk_id"] == "old:one"
    assert retrieved["citations"][0]["source_session_id"] == "session-resume"


def test_search_budget_blocks_third_query_without_execution() -> None:
    retriever = FakeRetriever()
    tool = lambda query: {
        "action": "tool",
        "tool_calls": [
            {"name": "search_papers", "arguments": {"query": query}}
        ],
    }
    model = ScriptedModel(
        [
            tool("one"),
            tool("two"),
            tool("three"),
            {
                "action": "insufficient_evidence",
                "answer": "预算不足。",
                "claims": [],
                "gaps": ["预算已耗尽"],
            },
        ]
    )

    result = run_agent_turn(
        "搜索三次",
        model=model,
        retriever=retriever,
        session_id="session-budget",
        config=AgentConfig(max_searches=2, max_model_calls=4),
    )

    assert [query for query, _ in retriever.search_calls] == ["one", "two"]
    blocked = [call for call in result["tool_calls"] if call["status"] == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["error"]["kind"] == "search_budget_exhausted"
    assert result["counters"]["blocked_calls"] == 1
    assert result["counters"]["search_calls"] == 2
    assert result["counters"]["tool_calls"] == 2


def test_duplicate_model_call_ids_are_rekeyed_before_backfill() -> None:
    retriever = FakeRetriever()
    model = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "id": "duplicate",
                        "name": "search_papers",
                        "arguments": {"query": "first"},
                    },
                    {
                        "id": "duplicate",
                        "name": "search_papers",
                        "arguments": {"query": "second"},
                    },
                ],
            },
            {
                "action": "insufficient_evidence",
                "answer": "已结束。",
                "claims": [],
                "gaps": [],
            },
        ]
    )
    result = run_agent_turn(
        "搜索两次",
        model=model,
        retriever=retriever,
        session_id="session-duplicate-ids",
        config=AgentConfig(max_searches=2, max_model_calls=2),
    )
    ids = [call["tool_call_id"] for call in result["tool_calls"]]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert result["action"] == "insufficient_evidence"


def test_model_budget_exhaustion_is_explicit() -> None:
    retriever = FakeRetriever()
    forever_tool = {
        "action": "tool",
        "tool_calls": [
            {"name": "search_papers", "arguments": {"query": "new query"}}
        ],
    }
    model = ScriptedModel([forever_tool, forever_tool])
    result = run_agent_turn(
        "继续搜索",
        model=model,
        retriever=retriever,
        session_id="session-model-budget",
        config=AgentConfig(max_model_calls=2, max_searches=5),
    )
    assert result["action"] == "budget_exhausted"
    assert result["status"] == "error"
    assert result["termination_reason"] == "model_budget_exhausted"


def test_time_limit_is_failed_attempt_not_scorable() -> None:
    result = run_agent_turn(
        "超时",
        model=ScriptedModel(
            [
                {
                    "action": "clarify",
                    "answer": "不应被调用。",
                    "claims": [],
                    "gaps": [],
                }
            ]
        ),
        retriever=FakeRetriever(),
        session_id="session-timeout",
        config=AgentConfig(max_turn_seconds=0.000001),
    )
    assert result["status"] == "error"
    assert result["action"] == "error"
    assert result["termination_reason"] == "time_limit"


@pytest.mark.parametrize("message", ["", "   "])
def test_empty_message_is_rejected(message: str) -> None:
    with pytest.raises(AgentInputError):
        run_agent_turn(message, config=AgentConfig())


@pytest.mark.parametrize(
    "kwargs",
    [{"final_top_k": 6}, {"context_strategy": "C"}],
)
def test_invalid_config_is_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(AgentInputError):
        AgentConfig(**kwargs)


def json_loads(value: str) -> dict[str, Any]:
    return json.loads(value)


def test_cli_batch_uses_same_entry_and_restores_session_history(
    tmp_path,
) -> None:
    input_path = tmp_path / "batch.jsonl"
    input_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "session_id": "session-batch",
                        "message": "Self-RAG 怎么工作？",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "session_id": "session-batch",
                        "message": "刚才那篇还使用了什么判断？",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"
    model = ScriptedModel(
        [
            {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "search_papers",
                        "arguments": {"query": "Self-RAG retrieval"},
                    }
                ],
            },
            {
                "action": "answer",
                "answer": "第一轮回答。",
                "claims": [
                    {
                        "text": "第一轮结论。",
                        "chunk_ids": ["selfrag:good"],
                    }
                ],
                "gaps": [],
            },
            {
                "action": "answer",
                "answer": "第二轮复用历史证据。",
                "claims": [
                    {
                        "text": "第二轮结论。",
                        "chunk_ids": ["selfrag:good"],
                    }
                ],
                "gaps": [],
            },
        ]
    )
    output = io.StringIO()

    code = main(
        [
            "paper-agent",
            "batch",
            "--input",
            str(input_path),
            "--summary",
            str(summary_path),
            "--run-dir",
            str(tmp_path / "agent-runs"),
        ],
        model=model,
        retriever=FakeRetriever(),
        output_stream=output,
    )

    assert code == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["planned"] == summary["completed"] == 2
    assert summary["ok"] == 2
    assert summary["error"] == 0
    assert summary["results"][0]["turn_id"] != summary["results"][1]["turn_id"]
    archive = AgentSessionStore(tmp_path / "agent-runs").load("session-batch")
    assert len(archive["turns"]) == 2
    assert all(
        turn["scoring_attempt_id"] is not None for turn in archive["turns"]
    )
    assert all(
        len(turn["attempts"]) == 1 for turn in archive["turns"]
    )


def test_run_rejects_retry_that_changes_archived_question(tmp_path) -> None:
    store = AgentSessionStore(tmp_path)
    first = store.begin_attempt("s-retry", "original question")
    store.complete_attempt(
        "s-retry",
        first["turn_id"],
        first["attempt_id"],
        {"status": "error", "action": "error"},
    )
    model = ScriptedModel([])

    with pytest.raises(Exception) as caught:
        run_agent_turn(
            "different question",
            model=model,
            retriever=FakeRetriever(),
            session_id="s-retry",
            turn_id=first["turn_id"],
            store=store,
        )

    assert caught.value.kind == "turn_message_mismatch"
    assert model.calls == []
    assert len(store.load("s-retry")["turns"][0]["attempts"]) == 1


def test_model_response_after_deadline_is_failed_and_recorded(tmp_path) -> None:
    class SlowModel(ScriptedModel):
        def complete_json(self, messages, *, stage):
            time.sleep(0.15)
            return super().complete_json(messages, stage=stage)

    model = SlowModel(
        [{"action": "clarify", "answer": "迟到回答", "claims": [], "gaps": []}]
    )
    store = AgentSessionStore(tmp_path)
    result = run_agent_turn(
        "测试返回后超时",
        model=model,
        retriever=FakeRetriever(),
        session_id="timeout-archive",
        config=AgentConfig(max_turn_seconds=0.1),
        store=store,
    )

    assert len(model.calls) == 1
    assert result["status"] == "error"
    assert result["termination_reason"] == "time_limit"
    assert result["model_requests"][0]["raw_content"]["action"] == "clarify"
    archived = store.load("timeout-archive")["turns"][0]
    assert archived["scoring_attempt_id"] is None
    assert archived["attempts"][0]["status"] == "error"


def test_partial_usage_keeps_unknown_totals_and_known_subtotals() -> None:
    from myagent.agent.usage import summarize_agent_usage

    usage = summarize_agent_usage(
        [
            {
                "usage": {
                    "available": True,
                    "input_tokens": 7,
                    "output_tokens": None,
                    "total_tokens": None,
                }
            },
            {
                "usage": {
                    "available": False,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                }
            },
        ]
    )

    assert usage["available"] is False
    assert usage["input_tokens"] is None
    assert usage["output_tokens"] is None
    assert usage["total_tokens"] is None
    assert usage["known_subtotals"]["input_tokens"] == 7
    assert usage["complete_request_count"] == 0


def test_independent_conditions_survive_metric_update() -> None:
    history = [
        {
            "turn_id": str(position),
            "session_id": "memory",
            "message": message,
            "answer": "好的",
            "evidence": [],
        }
        for position, message in enumerate(
            [
                "只比较 Natural Questions 数据集。",
                "指标改为延迟。",
                "介绍 Self-RAG。",
            ],
            1,
        )
    ]
    model = ScriptedModel(
        [{"action": "clarify", "answer": "请确认范围。", "claims": [], "gaps": []}]
    )

    run_agent_turn(
        "按之前条件比较",
        model=model,
        retriever=FakeRetriever(),
        session_id="memory",
        history=history,
        config=AgentConfig(context_strategy="B", recent_turns=1),
    )

    request = json.dumps(model.calls[0], ensure_ascii=False)
    assert "Natural Questions 数据集" in request
    assert "延迟" in request


def test_condition_rules_separate_update_revoke_switch_and_ambiguity() -> None:
    from myagent.agent.runner import _condition_memory_for_message

    scope, _, _ = _condition_memory_for_message(
        "只比较 Natural Questions 数据集。", turn_id="1"
    )
    metric, _, _ = _condition_memory_for_message(
        "指标改为延迟。", turn_id="2"
    )
    _, revoked_metric, _ = _condition_memory_for_message(
        "撤销指标条件。", turn_id="3"
    )
    object_update, revoked_for_object, _ = _condition_memory_for_message(
        "对象改为 Self-RAG。", turn_id="4"
    )
    assignments, revoked, ambiguous = _condition_memory_for_message(
        "不是这样，准确地说我改了条件。", turn_id="5"
    )

    assert scope == {"scope": "Natural Questions 数据集"}
    assert metric == {"metric": "延迟"}
    assert revoked_metric == {"condition:metric"}
    assert object_update == {"object": "Self-RAG"}
    assert revoked_for_object == {
        "condition:scope",
        "condition:metric",
        "condition:output",
    }
    assert assignments == {}
    assert revoked == set()
    assert ambiguous is True


def test_overlapping_search_results_inject_each_body_once() -> None:
    search = lambda query: {
        "action": "tool",
        "tool_calls": [
            {"name": "search_papers", "arguments": {"query": query}}
        ],
    }
    model = ScriptedModel(
        [
            search("Self-RAG one"),
            search("Self-RAG two"),
            {"action": "clarify", "answer": "请继续。", "claims": [], "gaps": []},
        ]
    )

    result = run_agent_turn(
        "测试重复证据",
        model=model,
        retriever=FakeRetriever(),
        config=AgentConfig(max_input_tokens=16000),
    )

    last_request = json.dumps(model.calls[-1], ensure_ascii=False)
    assert last_request.count("selfrag evidence text for selfrag:good") == 1
    second = result["tool_calls"][1]
    assert second["original_result"]["result"]["hits"][0]["text"]
    assert result["model_requests"][-1]["messages"] == model.calls[-1]


def test_cli_batch_resume_reuses_completed_unit_without_model_call(tmp_path) -> None:
    input_path = tmp_path / "batch.jsonl"
    input_path.write_text(
        json.dumps({"message": "同一计划单位"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "runs"
    model = ScriptedModel(
        [{"action": "clarify", "answer": "固定完成。", "claims": [], "gaps": []}]
    )

    first = json.loads(
        _capture_summary(
            ["paper-agent", "batch", "--input", str(input_path), "--run-dir", str(run_dir)],
            model,
        )
    )
    second = json.loads(
        _capture_summary(
            ["paper-agent", "batch", "--input", str(input_path), "--run-dir", str(run_dir)],
            model,
        )
    )

    assert first["reused"] == 0
    assert second["reused"] == 1
    assert second["results"][0]["turn_id"] == first["results"][0]["turn_id"]
    assert len(model.calls) == 1
    archive = AgentSessionStore(run_dir).load(first["results"][0]["session_id"])
    assert len(archive["turns"]) == 1


def _capture_summary(arguments: list[str], model: Any) -> str:
    output = io.StringIO()
    assert (
        main(
            arguments,
            model=model,
            retriever=FakeRetriever(),
            output_stream=output,
        )
        == 0
    )
    return output.getvalue()


def test_cli_batch_creates_turn_for_new_explicit_id(tmp_path) -> None:
    input_path = tmp_path / "batch.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "session_id": "explicit",
                "turn_id": "planned-001",
                "message": "预先指定轮次",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = json.loads(
        _capture_summary(
            [
                "paper-agent",
                "batch",
                "--input",
                str(input_path),
                "--run-dir",
                str(tmp_path / "runs"),
            ],
            ScriptedModel(
                [
                    {
                        "action": "clarify",
                        "answer": "固定完成。",
                        "claims": [],
                        "gaps": [],
                    }
                ]
            ),
        )
    )

    assert summary["results"][0]["turn_id"] == "planned-001"


def test_cli_recover_reports_corrupt_archive_without_traceback(tmp_path) -> None:
    session_dir = tmp_path / "runs" / "sessions"
    session_dir.mkdir(parents=True)
    (session_dir / "bad.json").write_text("{bad", encoding="utf-8")
    output = io.StringIO()

    code = main(
        [
            "paper-agent",
            "recover",
            "--session-id",
            "bad",
            "--run-dir",
            str(tmp_path / "runs"),
        ],
        output_stream=output,
    )

    diagnostic = json.loads(output.getvalue())
    assert code == 2
    assert diagnostic["error"]["kind"] == "corrupt_archive"
    assert (session_dir / "bad.json").read_text(encoding="utf-8") == "{bad"
