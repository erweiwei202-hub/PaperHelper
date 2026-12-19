import copy
import json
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
        "chunk": {
            "chunk_id": hit["chunk_id"],
            "paper_id": hit["paper_id"],
            "title": hit["title"],
            "section": hit["section"],
            "line_start": hit["line_start"],
            "line_end": hit["line_end"],
            "text": hit["text"],
        },
        "paper": {
            "paper_id": hit["paper_id"],
            "title": hit["title"],
        },
        "source_path": hit["source_path"],
        "source_lines": [
            {
                "line": hit["line_start"],
                "text": hit["text"],
            }
        ],
    }


class FakeModel:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, messages: list[dict[str, Any]], *, stage: str
    ) -> Any:
        from myagent.chat.client import ModelResult

        self.calls.append({"stage": stage, "messages": copy.deepcopy(messages)})
        response = self.responses[stage]
        if callable(response):
            response = response(messages)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, ModelResult):
            return response
        usage = {
            "available": True,
            "input_tokens": 11 if stage == "NLU" else 101,
            "output_tokens": 3 if stage == "NLU" else 17,
            "total_tokens": 14 if stage == "NLU" else 118,
        }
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
        lookup_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.hits = hits
        self.search_error = search_error
        self.lookup_errors = lookup_errors or {}
        self.search_calls: list[dict[str, Any]] = []
        self.lookup_calls: list[str] = []

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        self.search_calls.append({"query": query, "top_k": top_k})
        if self.search_error is not None:
            raise self.search_error
        return {
            "tool": "search_papers",
            "query": query,
            "top_k": top_k,
            "hits": copy.deepcopy(self.hits),
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        self.lookup_calls.append(chunk_id)
        if chunk_id in self.lookup_errors:
            raise self.lookup_errors[chunk_id]
        hit = next(hit for hit in self.hits if hit["chunk_id"] == chunk_id)
        return lookup_result(hit)


def nlu_answer() -> dict[str, Any]:
    return {
        "standalone_query": "Self-RAG 每一步都会检索吗？",
        "retrieval_query": "Self-RAG retrieval token adaptive retrieval when needed",
        "intent": "answer",
        "entities": ["Self-RAG"],
    }


def test_chat_runs_nlu_retrieve_generate_with_citations_and_trace() -> None:
    from myagent.chat import run_chat_turn

    hits = [
        evidence_hit(rank, score=2.0 - rank * 0.1, line_start=40 + rank)
        for rank in range(1, 7)
    ]
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "Self-RAG 并非每一步都检索，而是按需输出 retrieval token。",
                "claims": [
                    {
                        "text": "SELF-RAG 会先判断检索是否有助于生成。",
                        "chunk_ids": [hits[0]["chunk_id"]],
                    },
                    {
                        "text": "需要时会输出 retrieval token。",
                        "chunk_ids": [hits[1]["chunk_id"]],
                    },
                ],
                "insufficient_evidence": False,
            },
        }
    )
    retriever = FakeRetriever(hits)

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    assert "并非每一步都检索" in result["answer"]
    assert result["insufficient_evidence"] is False
    assert result["nlu"]["standalone_query"] == "Self-RAG 每一步都会检索吗？"
    assert result["nlu"]["retrieval_query"].startswith("Self-RAG retrieval token")
    assert result["nlu"]["intent"] == "answer"
    assert result["nlu"]["entities"] == ["Self-RAG"]

    assert len(result["evidence"]) == 5
    assert [hit["rank"] for hit in result["evidence"]] == [1, 2, 3, 4, 5]
    assert result["evidence"][0]["chunk_id"] == hits[0]["chunk_id"]
    assert result["evidence"][4]["chunk_id"] == hits[4]["chunk_id"]
    assert retriever.search_calls == [
        {
            "query": "Self-RAG retrieval token adaptive retrieval when needed",
            "top_k": 5,
        }
    ]

    assert len(result["claims"]) == 2
    assert len(result["citations"]) == 2
    assert result["citations"][0]["chunk_id"] == hits[0]["chunk_id"]
    assert result["citations"][0]["paper_id"] == "selfrag"
    assert result["citations"][0]["section"] == "3.2.2 Training the Generator Model"
    assert result["citations"][0]["line_start"] == 41
    assert result["citations"][0]["line_end"] == 60
    assert retriever.lookup_calls == [hits[0]["chunk_id"], hits[1]["chunk_id"]]

    assert [call["stage"] for call in model.calls] == ["NLU", "Generate"]
    nlu_messages = model.calls[0]["messages"]
    assert nlu_messages[-1] == {
        "role": "user",
        "content": "Self-RAG 每一步都会检索吗？",
    }
    assert sum(
        1
        for message in nlu_messages
        if message["role"] == "user"
        and message["content"] == "Self-RAG 每一步都会检索吗？"
    ) == 1
    generate_messages = model.calls[1]["messages"]
    generate_payload = json.loads(generate_messages[-1]["content"])
    assert generate_payload["question"] == "Self-RAG 每一步都会检索吗？"
    assert generate_payload["nlu"]["retrieval_query"].startswith("Self-RAG")
    assert len(generate_payload["evidence"]) == 5
    assert generate_payload["evidence"][0]["rank"] == 1
    assert generate_payload["evidence"][0]["score"] == 1.9
    assert generate_payload["evidence"][0]["chunk_id"] == hits[0]["chunk_id"]
    assert generate_payload["evidence"][0]["paper_id"] == "selfrag"
    assert generate_payload["evidence"][0]["title"].startswith("Self-RAG")
    assert generate_payload["evidence"][0]["section"]
    assert "text" in generate_payload["evidence"][0]

    trace = result["trace"]
    assert [stage["stage"] for stage in trace] == [
        "NLU",
        "Retrieve",
        "Generate",
    ]
    assert [stage["status"] for stage in trace] == ["ok", "ok", "ok"]
    assert trace[0]["model"] == "fake-model"
    assert trace[0]["usage"]["input_tokens"] == 11
    assert trace[0]["elapsed_ms"] == 12.5
    assert trace[2]["usage"]["input_tokens"] == 101
    assert trace[2]["elapsed_ms"] == 34.5
    assert trace[2]["citation_validation"]["resolved_chunk_ids"] == [
        hits[0]["chunk_id"],
        hits[1]["chunk_id"],
    ]


def test_chat_sends_complete_history_in_order_before_current_message() -> None:
    from myagent.chat import run_chat_turn

    history = [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {
            "role": "assistant",
            "content": "不是，它按需输出检索标记。",
        },
    ]
    hits = [evidence_hit(1)]
    model = FakeModel(
        {
            "NLU": {
                "standalone_query": "Self-RAG 怎样判断自己生成得好不好？",
                "retrieval_query": "Self-RAG critique tokens factuality quality",
                "intent": "answer",
                "entities": ["Self-RAG"],
            },
            "Generate": {
                "answer": "它使用 critique tokens 评价输出。",
                "claims": [
                    {
                        "text": "Self-RAG 用 critique tokens 评价输出。",
                        "chunk_ids": [hits[0]["chunk_id"]],
                    }
                ],
                "insufficient_evidence": False,
            },
        }
    )
    retriever = FakeRetriever(hits)

    result = run_chat_turn(
        "它怎样判断自己生成得好不好？",
        model=model,
        retriever=retriever,
        history=history,
    )

    assert result["status"] == "ok"
    nlu_messages = model.calls[0]["messages"]
    assert nlu_messages[1:4] == [
        history[0],
        history[1],
        {"role": "user", "content": "它怎样判断自己生成得好不好？"},
    ]
    assert result["trace"][0]["input"]["history"] == history


@pytest.mark.parametrize(
    ("intent", "expected_fragment"),
    [
        ("clarify", "缺失条件"),
        ("out_of_scope", "只支持本地论文库问答"),
    ],
)
def test_chat_stops_before_retrieval_for_clarify_and_out_of_scope(
    intent: str, expected_fragment: str
) -> None:
    from myagent.chat import run_chat_turn

    model = FakeModel(
        {
            "NLU": {
                "standalone_query": "",
                "retrieval_query": "",
                "intent": intent,
                "entities": [],
            }
        }
    )
    retriever = FakeRetriever([])

    result = run_chat_turn(
        "所以哪个更好？" if intent == "clarify" else "帮我订票",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == intent
    assert expected_fragment in result["answer"]
    assert len(model.calls) == 1
    assert retriever.search_calls == []
    assert [stage["stage"] for stage in result["trace"]] == [
        "NLU",
        "Retrieve",
        "Generate",
    ]
    assert [stage["status"] for stage in result["trace"]] == [
        "ok",
        "skipped",
        "skipped",
    ]
    assert result["trace"][1]["skip_reason"]
    assert result["trace"][2]["skip_reason"]


def test_chat_uses_nlu_supplied_clarification_when_present() -> None:
    from myagent.chat import run_chat_turn

    model = FakeModel(
        {
            "NLU": {
                "standalone_query": "比较两个方法",
                "retrieval_query": "",
                "intent": "clarify",
                "entities": [],
                "response": "请补充要比较的论文或评价指标。",
            }
        }
    )

    result = run_chat_turn(
        "所以哪个更好？", model=model, retriever=FakeRetriever([])
    )

    assert result["action"] == "clarify"
    assert result["answer"] == "请补充要比较的论文或评价指标。"


def test_chat_stops_turn_when_nlu_schema_is_invalid() -> None:
    from myagent.chat import run_chat_turn

    model = FakeModel(
        {
            "NLU": {
                "standalone_query": "Self-RAG 每一步都会检索吗？",
                "retrieval_query": "   ",
                "intent": "answer",
                "entities": ["Self-RAG"],
            }
        }
    )
    retriever = FakeRetriever([evidence_hit(1)])

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？", model=model, retriever=retriever
    )

    assert result["status"] == "error"
    assert result["action"] == "error"
    assert result["error"]["stage"] == "NLU"
    assert result["error"]["kind"] == "nlu_schema"
    assert "retrieval_query" in result["error"]["message"]
    assert len(model.calls) == 1
    assert retriever.search_calls == []
    assert [stage["status"] for stage in result["trace"]] == [
        "error",
        "skipped",
        "skipped",
    ]
    assert result["trace"][0]["usage"]["total_tokens"] == 14


def test_chat_marks_zero_hits_as_insufficient_and_passes_empty_evidence() -> None:
    from myagent.chat import run_chat_turn

    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "没有找到相关证据。",
                "claims": [],
                "insufficient_evidence": True,
            },
        }
    )
    retriever = FakeRetriever([])

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？", model=model, retriever=retriever
    )

    assert result["status"] == "ok"
    assert result["action"] == "insufficient_evidence"
    assert result["insufficient_evidence"] is True
    assert "证据不足" in result["answer"]
    assert "未找到候选证据" in result["answer"]
    assert len(model.calls) == 2
    generate_payload = json.loads(model.calls[1]["messages"][-1]["content"])
    assert generate_payload["evidence"] == []
    assert result["trace"][1]["output"]["hits"] == []


def test_chat_rejects_uncited_and_out_of_turn_claims_but_keeps_valid() -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    valid_id = "selfrag:valid:l52-59:c1"
    fabricated_id = "selfrag:fake:l1-2:c999"
    previous_turn_id = "selfrag:previous-turn:l10-12:c2"
    hit = evidence_hit(1, chunk_id=valid_id)
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "包含无效结论的回答。",
                "claims": [
                    {
                        "text": "有效结论：SELF-RAG 按需检索。",
                        "chunk_ids": [valid_id],
                    },
                    {
                        "text": "无引用结论不应出现。",
                        "chunk_ids": [],
                    },
                    {
                        "text": "虚构 ID 结论不应出现。",
                        "chunk_ids": [fabricated_id],
                    },
                    {
                        "text": "上一轮 ID 不应出现。",
                        "chunk_ids": [previous_turn_id],
                    },
                ],
                "insufficient_evidence": False,
            },
        }
    )
    retriever = FakeRetriever([hit])

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？", model=model, retriever=retriever
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    assert [claim["text"] for claim in result["claims"]] == [
        "有效结论：SELF-RAG 按需检索。"
    ]
    assert [citation["chunk_id"] for citation in result["citations"]] == [
        valid_id
    ]
    assert retriever.lookup_calls == [valid_id]
    reasons = [claim["reason"] for claim in result["rejected_claims"]]
    assert reasons == [
        "missing_citation",
        "outside_turn_candidates",
        "outside_turn_candidates",
    ]
    rendered = format_chat_result(result)
    assert "有效结论" in rendered
    assert valid_id in rendered
    assert "无引用结论" not in rendered
    assert "虚构 ID 结论" not in rendered
    assert "上一轮 ID" not in rendered
    assert fabricated_id not in rendered
    assert previous_turn_id not in rendered


def test_chat_returns_gap_when_all_generated_claims_are_rejected() -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    hit = evidence_hit(1, chunk_id="selfrag:valid:l1-2:c1")
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "Self-RAG 每一步都会检索。",
                "claims": [
                    {
                        "text": "Self-RAG 每一步都会检索。",
                        "chunk_ids": [],
                    }
                ],
                "insufficient_evidence": False,
            },
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever([hit]),
    )

    assert result["action"] == "insufficient_evidence"
    assert result["insufficient_evidence"] is True
    assert result["claims"] == []
    assert "证据不足" in result["answer"]
    rendered = format_chat_result(result)
    assert "Self-RAG 每一步都会检索。" not in rendered


def test_chat_locates_invalid_candidate_chunk_id_to_generate_stage() -> None:
    from myagent.chat import run_chat_turn

    bad_id = "selfrag:broken:l1-2:c1"
    hit = evidence_hit(1, chunk_id=bad_id)
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "回答",
                "claims": [
                    {"text": "引用坏块。", "chunk_ids": [bad_id]}
                ],
                "insufficient_evidence": False,
            },
        }
    )
    retriever = FakeRetriever(
        [hit],
        lookup_errors={bad_id: ValueError(f"未找到块 ID：{bad_id}")},
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？", model=model, retriever=retriever
    )

    assert result["status"] == "error"
    assert result["action"] == "error"
    assert result["error"]["stage"] == "Generate"
    assert result["error"]["substage"] == "citation_validation"
    assert result["error"]["kind"] == "invalid_chunk_id"
    assert result["error"]["chunk_id"] == bad_id
    assert "未找到块 ID" in result["error"]["message"]
    assert result["trace"][2]["status"] == "error"
    assert result["trace"][2]["citation_validation"]["status"] == "error"


def test_chat_reports_generate_schema_and_model_failures_at_generate_stage() -> None:
    from myagent.chat import run_chat_turn
    from myagent.chat.client import ModelResult, unknown_usage

    hit = evidence_hit(1)
    schema_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {"answer": "缺少 claims", "insufficient_evidence": False},
        }
    )
    schema_result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=schema_model,
        retriever=FakeRetriever([hit]),
    )
    assert schema_result["status"] == "error"
    assert schema_result["error"]["stage"] == "Generate"
    assert schema_result["error"]["kind"] == "generate_schema"

    failure_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": ModelResult(
                stage="Generate",
                ok=False,
                content=None,
                model="fake-model",
                usage={
                    "available": True,
                    "input_tokens": 80,
                    "output_tokens": 0,
                    "total_tokens": 80,
                },
                elapsed_ms=22.0,
                status_code=500,
                error_kind="http_error",
                error="模型服务返回 HTTP 500（Generate）",
            ),
        }
    )
    failure_result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=failure_model,
        retriever=FakeRetriever([hit]),
    )
    assert failure_result["status"] == "error"
    assert failure_result["error"]["stage"] == "Generate"
    assert failure_result["error"]["kind"] == "http_error"
    generate_trace = failure_result["trace"][2]
    assert generate_trace["status"] == "error"
    assert generate_trace["usage"]["input_tokens"] == 80
    assert generate_trace["elapsed_ms"] == 22.0
    assert generate_trace["error"]["status_code"] == 500
    assert generate_trace["output"] is None


def test_chat_reports_nlu_timeout_and_retrieve_stale_index_at_their_stages() -> None:
    from myagent.chat import run_chat_turn
    from myagent.chat.client import ModelResult, unknown_usage

    timeout_model = FakeModel(
        {
            "NLU": ModelResult(
                stage="NLU",
                ok=False,
                content=None,
                model="fake-model",
                usage=unknown_usage(),
                elapsed_ms=5.0,
                error_kind="timeout",
                error="模型请求超时（NLU，30 秒）",
            )
        }
    )
    timeout_result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=timeout_model,
        retriever=FakeRetriever([]),
    )
    assert timeout_result["status"] == "error"
    assert timeout_result["error"]["stage"] == "NLU"
    assert timeout_result["error"]["kind"] == "timeout"
    assert timeout_result["trace"][0]["usage"]["available"] is False
    assert timeout_result["trace"][0]["elapsed_ms"] == 5.0
    assert [stage["status"] for stage in timeout_result["trace"]] == [
        "error",
        "skipped",
        "skipped",
    ]

    stale_model = FakeModel({"NLU": nlu_answer()})
    stale_result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=stale_model,
        retriever=FakeRetriever(
            [],
            search_error=ValueError(
                "BM25 索引已过期（stale）；请重新运行 "
                "`python -m myagent index --method bm25` 重建。"
            ),
        ),
    )
    assert stale_result["status"] == "error"
    assert stale_result["error"]["stage"] == "Retrieve"
    assert "过期" in stale_result["error"]["message"]
    assert "stale" in stale_result["error"]["message"]
    assert "重建" in stale_result["error"]["message"]
    assert [stage["status"] for stage in stale_result["trace"]] == [
        "ok",
        "error",
        "skipped",
    ]
    assert len(stale_model.calls) == 1


def test_chat_redacts_api_key_and_authorization_from_result_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.chat import format_chat_error, run_chat_turn

    secret = "sk-issue14-secret-value"
    monkeypatch.setenv("PAPERHELPER_API_KEY", secret)
    model = FakeModel(
        {
            "NLU": RuntimeError(
                f"upstream rejected Authorization: Bearer {secret} key={secret}"
            )
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever([]),
    )

    serialized = json.dumps(result, ensure_ascii=False)
    assert result["status"] == "error"
    assert result["error"]["stage"] == "NLU"
    assert secret not in serialized
    assert "Bearer sk-" not in serialized
    assert "Authorization" not in serialized
    error_line = format_chat_error(result)
    assert secret not in error_line
    assert "错误环节：NLU" in error_line


def test_chat_rejects_factual_answer_when_claims_list_is_empty() -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    hit = evidence_hit(1, chunk_id="selfrag:valid:l1-2:c1")
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "SELF-RAG 每一步都会先检索。",
                "claims": [],
                "insufficient_evidence": False,
            },
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever([hit]),
    )

    assert result["status"] == "ok"
    assert result["action"] == "insufficient_evidence"
    assert result["insufficient_evidence"] is True
    assert "证据不足" in result["answer"]
    assert "每一步都会先检索" not in format_chat_result(result)


def test_chat_accepts_citations_alias_schema() -> None:
    from myagent.chat import run_chat_turn

    hit = evidence_hit(1, chunk_id="selfrag:valid:l1-2:c1")
    model = FakeModel(
        {
            "NLU": {
                "standalone_query": "Self-RAG 每一步都会检索吗？",
                "retrieval_query": "Self-RAG adaptive retrieval",
                "intent": "paper_qa",
                "entities": ["Self-RAG"],
            },
            "Generate": {
                "answer": "按需检索。",
                "citations": [
                    {
                        "claim": "Self-RAG 按需决定是否检索。",
                        "chunk_id": hit["chunk_id"],
                    }
                ],
                "insufficient": False,
            },
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=FakeRetriever([hit]),
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    assert result["claims"][0]["chunk_ids"] == [hit["chunk_id"]]
