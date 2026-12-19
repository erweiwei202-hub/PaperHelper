import copy
import json
from pathlib import Path
from typing import Any, Callable

import pytest


def evidence_hit(
    rank: int = 1,
    *,
    chunk_id: str = "selfrag:3-2-2:l52-59:c10-20:abcdef123456",
    paper_id: str = "selfrag",
    title: str = "Self-RAG: Learning to Retrieve, Generate, and Critique",
    section: str = "3.2.2 Training the Generator Model",
    line_start: int = 52,
    line_end: int = 59,
    score: float = 1.234567,
    text: str = "SELF-RAG first determines whether retrieval would be helpful.",
) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": score,
        "chunk_id": chunk_id,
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
        self.responses = {
            stage: list(value) if isinstance(value, list) else value
            for stage, value in responses.items()
        }
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, messages: list[dict[str, Any]], *, stage: str
    ) -> Any:
        from myagent.chat.client import ModelResult

        self.calls.append({"stage": stage, "messages": copy.deepcopy(messages)})
        response = self.responses[stage]
        if isinstance(response, list):
            response = response.pop(0)
        if callable(response):
            response = response(copy.deepcopy(messages))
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
        hits: list[dict[str, Any]] | None = None,
        *,
        search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.hits = hits or []
        self.search_fn = search_fn
        self.search_calls: list[dict[str, Any]] = []
        self.lookup_calls: list[str] = []
        self._known_hits = {hit["chunk_id"]: hit for hit in self.hits}

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        self.search_calls.append({"query": query, "top_k": top_k})
        if self.search_fn is not None:
            hits = self.search_fn(query, top_k)
        else:
            hits = self.hits
        for hit in hits:
            self._known_hits[hit["chunk_id"]] = hit
        return {
            "tool": "search_papers",
            "query": query,
            "top_k": top_k,
            "hits": copy.deepcopy(hits),
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        self.lookup_calls.append(chunk_id)
        return lookup_result(self._known_hits[chunk_id])


def nlu_answer(
    *,
    standalone_query: str = "Self-RAG 每一步都会检索吗？",
    retrieval_query: str = "Self-RAG retrieval token adaptive retrieval",
    intent: str = "answer",
    entities: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "standalone_query": standalone_query,
        "retrieval_query": retrieval_query,
        "intent": intent,
        "entities": entities if entities is not None else ["Self-RAG"],
    }


def generate_answer(
    hit: dict[str, Any],
    *,
    answer: str = "Self-RAG 并非每一步都检索，而是按需检索。",
) -> dict[str, Any]:
    return {
        "answer": answer,
        "claims": [
            {
                "text": "SELF-RAG 会先判断检索是否有帮助。",
                "chunk_ids": [hit["chunk_id"]],
            }
        ],
        "insufficient_evidence": False,
    }


def test_chat_cli_creates_versioned_session_archive_with_empty_history(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SESSION_SCHEMA_VERSION, SessionStore

    candidate = evidence_hit()
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(candidate),
        }
    )

    exit_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "s1",
            "--session-dir",
            str(tmp_path),
        ],
        model=model,
        retriever=FakeRetriever([candidate]),
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "会话：s1" in captured.out
    assert model.calls[0]["messages"][1:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"}
    ]

    store = SessionStore(tmp_path)
    archive_path = store.path_for("s1")
    archived = json.loads(archive_path.read_text(encoding="utf-8"))
    assert archived["schema_version"] == SESSION_SCHEMA_VERSION == 1
    assert archived["session_id"] == "s1"
    assert len(archived["turns"]) == 1
    turn = archived["turns"][0]
    assert turn["session_id"] == "s1"
    assert turn["turn_id"].startswith("turn-")
    assert turn["message"] == "Self-RAG 每一步都会检索吗？"
    assert "按需检索" in turn["answer"]
    assert turn["status"] == "ok"
    assert turn["action"] == "answer"
    assert turn["citations"][0]["chunk_id"] == candidate["chunk_id"]
    assert turn["created_at"]
    assert turn["completed_at"]


def test_chat_cli_reloads_history_in_order_and_uses_current_retrieval_query(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    first_hit = evidence_hit(
        1,
        chunk_id="selfrag:turn1:l40-48",
        line_start=40,
        line_end=48,
        text="SELF-RAG first determines whether retrieval would be helpful.",
    )
    second_hit = evidence_hit(
        1,
        chunk_id="selfrag:turn2:l260-270",
        line_start=260,
        line_end=270,
        text="SELF-RAG uses critique tokens to evaluate generation quality.",
    )
    first_answer = "Self-RAG 并非每一步都检索，而是按需输出 retrieval token。"
    first_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(first_hit, answer=first_answer),
        }
    )
    first_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "followup",
            "--session-dir",
            str(tmp_path),
        ],
        model=first_model,
        retriever=FakeRetriever([first_hit]),
    )
    capsys.readouterr()
    assert first_code == 0

    second_model = FakeModel(
        {
            "NLU": nlu_answer(
                standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                retrieval_query="Self-RAG critique tokens factuality quality",
            ),
            "Generate": generate_answer(
                second_hit,
                answer="它通过 critique tokens 判断生成质量。",
            ),
        }
    )
    second_retriever = FakeRetriever([second_hit])
    reloaded_store = SessionStore(tmp_path)

    second_code = main(
        [
            "chat",
            "--message",
            "它怎样判断自己生成得好不好？",
            "--session",
            "followup",
            "--session-dir",
            str(tmp_path),
        ],
        model=second_model,
        retriever=second_retriever,
        session_store=reloaded_store,
    )
    capsys.readouterr()

    assert second_code == 0
    nlu_messages = second_model.calls[0]["messages"]
    assert [message["role"] for message in nlu_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert nlu_messages[1:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {"role": "assistant", "content": first_answer},
        {"role": "user", "content": "它怎样判断自己生成得好不好？"},
    ]
    assert second_retriever.search_calls == [
        {
            "query": "Self-RAG critique tokens factuality quality",
            "top_k": 5,
        }
    ]
    generate_payload = json.loads(second_model.calls[1]["messages"][-1]["content"])
    assert generate_payload["nlu"]["standalone_query"] == (
        "Self-RAG 怎样判断自己生成得好不好？"
    )
    assert [item["chunk_id"] for item in generate_payload["evidence"]] == [
        second_hit["chunk_id"]
    ]

    archived = reloaded_store.load("followup")
    assert len(archived["turns"]) == 2
    assert len({turn["turn_id"] for turn in archived["turns"]}) == 2
    assert [turn["message"] for turn in archived["turns"]] == [
        "Self-RAG 每一步都会检索吗？",
        "它怎样判断自己生成得好不好？",
    ]
    assert [turn["answer"] for turn in archived["turns"]] == [
        first_answer,
        "它通过 critique tokens 判断生成质量。",
    ]
    assert [
        turn["citations"][0]["chunk_id"] for turn in archived["turns"]
    ] == [first_hit["chunk_id"], second_hit["chunk_id"]]


def test_chat_session_rejects_previous_turn_citation_outside_current_candidates(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    previous_hit = evidence_hit(
        1,
        chunk_id="selfrag:previous:l40-48",
        line_start=40,
        line_end=48,
    )
    current_hit = evidence_hit(
        1,
        chunk_id="selfrag:current:l260-270",
        line_start=260,
        line_end=270,
    )
    first_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(previous_hit),
        }
    )
    first_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "citations",
            "--session-dir",
            str(tmp_path),
        ],
        model=first_model,
        retriever=FakeRetriever([previous_hit]),
    )
    capsys.readouterr()
    assert first_code == 0

    second_model = FakeModel(
        {
            "NLU": nlu_answer(
                standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                retrieval_query="Self-RAG critique tokens",
            ),
            "Generate": {
                "answer": "包含跨轮引用的模型回答。",
                "claims": [
                    {
                        "text": "本轮有效结论。",
                        "chunk_ids": [current_hit["chunk_id"]],
                    },
                    {
                        "text": "错误复用上一轮引用的结论。",
                        "chunk_ids": [previous_hit["chunk_id"]],
                    },
                ],
                "insufficient_evidence": False,
            },
        }
    )
    second_retriever = FakeRetriever([current_hit])
    second_code = main(
        [
            "chat",
            "--message",
            "它怎样判断自己生成得好不好？",
            "--session",
            "citations",
            "--session-dir",
            str(tmp_path),
        ],
        model=second_model,
        retriever=second_retriever,
    )
    captured = capsys.readouterr()

    assert second_code == 0
    assert "错误复用上一轮引用" not in captured.out
    assert previous_hit["chunk_id"] not in captured.out
    assert current_hit["chunk_id"] in captured.out
    assert second_retriever.lookup_calls == [current_hit["chunk_id"]]

    archived = SessionStore(tmp_path).load("citations")
    first_turn, second_turn = archived["turns"]
    assert [item["chunk_id"] for item in first_turn["citations"]] == [
        previous_hit["chunk_id"]
    ]
    assert [item["chunk_id"] for item in second_turn["citations"]] == [
        current_hit["chunk_id"]
    ]
    assert second_turn["rejected_claims"] == [
        {
            "claim_index": 2,
            "text": "错误复用上一轮引用的结论。",
            "chunk_ids": [previous_hit["chunk_id"]],
            "invalid_chunk_ids": [previous_hit["chunk_id"]],
            "reason": "outside_turn_candidates",
            "message": "引用块 ID 不在本轮候选证据中，已拒绝",
        }
    ]


def test_chat_session_keeps_clarify_refusal_and_error_distinct_and_recovers(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    clarify_model = FakeModel(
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
    clarify_code = main(
        [
            "chat",
            "--message",
            "所以哪个更好？",
            "--session",
            "mixed",
            "--session-dir",
            str(tmp_path),
        ],
        model=clarify_model,
        retriever=FakeRetriever([]),
    )
    capsys.readouterr()
    assert clarify_code == 0

    refusal_model = FakeModel(
        {
            "NLU": {
                "standalone_query": "",
                "retrieval_query": "",
                "intent": "out_of_scope",
                "entities": [],
                "response": "当前只支持本地论文库问答，不能订票。",
            }
        }
    )
    refusal_code = main(
        [
            "chat",
            "--message",
            "帮我订票。",
            "--session",
            "mixed",
            "--session-dir",
            str(tmp_path),
        ],
        model=refusal_model,
        retriever=FakeRetriever([]),
    )
    capsys.readouterr()
    assert refusal_code == 0

    failure_model = FakeModel({"NLU": RuntimeError("模拟模型故障")})
    failure_code = main(
        [
            "chat",
            "--message",
            "模拟模型故障",
            "--session",
            "mixed",
            "--session-dir",
            str(tmp_path),
        ],
        model=failure_model,
        retriever=FakeRetriever([]),
    )
    failure_capture = capsys.readouterr()
    assert failure_code == 1
    assert "错误环节：NLU" in failure_capture.err

    recovered_hit = evidence_hit(chunk_id="selfrag:recovered:l1-5")
    recovery_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(
                recovered_hit,
                answer="故障恢复后的回答。",
            ),
        }
    )
    recovery_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "mixed",
            "--session-dir",
            str(tmp_path),
        ],
        model=recovery_model,
        retriever=FakeRetriever([recovered_hit]),
    )
    capsys.readouterr()
    assert recovery_code == 0
    assert recovery_model.calls[0]["messages"][1:] == [
        {"role": "user", "content": "所以哪个更好？"},
        {"role": "assistant", "content": "请补充要比较的论文或评价指标。"},
        {"role": "user", "content": "帮我订票。"},
        {
            "role": "assistant",
            "content": "当前只支持本地论文库问答，不能订票。",
        },
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
    ]

    store = SessionStore(tmp_path)
    archived = store.load("mixed")
    assert [turn["status"] for turn in archived["turns"]] == [
        "ok",
        "ok",
        "error",
        "ok",
    ]
    assert [turn["action"] for turn in archived["turns"]] == [
        "clarify",
        "out_of_scope",
        "error",
        "answer",
    ]
    assert [turn["message"] for turn in archived["turns"]] == [
        "所以哪个更好？",
        "帮我订票。",
        "模拟模型故障",
        "Self-RAG 每一步都会检索吗？",
    ]
    assert archived["turns"][0]["answer"] == "请补充要比较的论文或评价指标。"
    assert archived["turns"][1]["answer"] == "当前只支持本地论文库问答，不能订票。"
    assert archived["turns"][2]["answer"] == ""
    assert archived["turns"][2]["error"]["stage"] == "NLU"
    assert "模拟模型故障" in archived["turns"][2]["error"]["message"]
    assert archived["turns"][3]["answer"] == "故障恢复后的回答。"
    assert len({turn["turn_id"] for turn in archived["turns"]}) == 4
    assert store.history_for(archived)[-2:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {"role": "assistant", "content": "故障恢复后的回答。"},
    ]


def test_chat_sessions_are_isolated_and_can_resume_after_interleaving(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    def run_turn(
        message: str,
        session_id: str,
        model: FakeModel,
        retriever: FakeRetriever,
    ) -> None:
        code = main(
            [
                "chat",
                "--message",
                message,
                "--session",
                session_id,
                "--session-dir",
                str(tmp_path),
            ],
            model=model,
            retriever=retriever,
        )
        captured = capsys.readouterr()
        assert code == 0
        assert captured.err == ""

    alpha_hit1 = evidence_hit(
        chunk_id="selfrag:alpha:l40-48",
        line_start=40,
        line_end=48,
        text="SELF-RAG first determines whether retrieval would be helpful.",
    )
    alpha_hit2 = evidence_hit(
        chunk_id="selfrag:alpha:l260-270",
        line_start=260,
        line_end=270,
        text="SELF-RAG uses critique tokens to evaluate generation quality.",
    )
    beta_hit1 = evidence_hit(
        chunk_id="reflexion:beta:l10-18",
        paper_id="reflexion",
        title="Reflexion: Language Agents with Verbal Reinforcement Learning",
        section="2 Related Work",
        line_start=10,
        line_end=18,
        text="Reflexion converts feedback into verbal reflections.",
    )
    beta_hit2 = evidence_hit(
        chunk_id="reflexion:beta:l33-40",
        paper_id="reflexion",
        title="Reflexion: Language Agents with Verbal Reinforcement Learning",
        section="3 Reflexion",
        line_start=33,
        line_end=40,
        text="The agent reflects after a failed trial and retries.",
    )

    alpha_model1 = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(alpha_hit1, answer="按需检索。"),
        }
    )
    run_turn(
        "Self-RAG 每一步都会检索吗？",
        "alpha",
        alpha_model1,
        FakeRetriever([alpha_hit1]),
    )

    beta_model1 = FakeModel(
        {
            "NLU": nlu_answer(
                standalone_query="Reflexion 如何改进失败后的尝试？",
                retrieval_query="Reflexion verbal reflection failed trial",
                entities=["Reflexion"],
            ),
            "Generate": generate_answer(beta_hit1, answer="它把反馈写成语言反思。"),
        }
    )
    run_turn(
        "Reflexion 如何改进失败后的尝试？",
        "beta",
        beta_model1,
        FakeRetriever([beta_hit1]),
    )
    assert beta_model1.calls[0]["messages"][1:] == [
        {
            "role": "user",
            "content": "Reflexion 如何改进失败后的尝试？",
        }
    ]

    alpha_model2 = FakeModel(
        {
            "NLU": nlu_answer(
                standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                retrieval_query="Self-RAG critique tokens quality",
            ),
            "Generate": generate_answer(
                alpha_hit2,
                answer="Self-RAG 用 critique tokens 判断质量。",
            ),
        }
    )
    run_turn(
        "它怎样判断自己生成得好不好？",
        "alpha",
        alpha_model2,
        FakeRetriever([alpha_hit2]),
    )
    assert alpha_model2.calls[0]["messages"][1:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {"role": "assistant", "content": "按需检索。"},
        {"role": "user", "content": "它怎样判断自己生成得好不好？"},
    ]

    beta_model2 = FakeModel(
        {
            "NLU": nlu_answer(
                standalone_query="Reflexion 为什么在失败后需要反思？",
                retrieval_query="Reflexion reflection failed trial retry",
                entities=["Reflexion"],
            ),
            "Generate": generate_answer(
                beta_hit2,
                answer="因为反思能把失败反馈用于下一次尝试。",
            ),
        }
    )
    run_turn(
        "它为什么需要反思？",
        "beta",
        beta_model2,
        FakeRetriever([beta_hit2]),
    )
    assert beta_model2.calls[0]["messages"][1:] == [
        {
            "role": "user",
            "content": "Reflexion 如何改进失败后的尝试？",
        },
        {
            "role": "assistant",
            "content": "它把反馈写成语言反思。",
        },
        {"role": "user", "content": "它为什么需要反思？"},
    ]

    store = SessionStore(tmp_path)
    alpha = store.load("alpha")
    beta = store.load("beta")
    assert [turn["message"] for turn in alpha["turns"]] == [
        "Self-RAG 每一步都会检索吗？",
        "它怎样判断自己生成得好不好？",
    ]
    assert [turn["message"] for turn in beta["turns"]] == [
        "Reflexion 如何改进失败后的尝试？",
        "它为什么需要反思？",
    ]
    assert [
        turn["citations"][0]["chunk_id"] for turn in alpha["turns"]
    ] == [alpha_hit1["chunk_id"], alpha_hit2["chunk_id"]]
    assert [
        turn["citations"][0]["chunk_id"] for turn in beta["turns"]
    ] == [beta_hit1["chunk_id"], beta_hit2["chunk_id"]]
    assert all(turn["session_id"] == "alpha" for turn in alpha["turns"])
    assert all(turn["session_id"] == "beta" for turn in beta["turns"])


def test_chat_session_rejects_corrupt_archive_without_touching_it(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    store = SessionStore(tmp_path)
    archive_path = store.path_for("broken")
    archive_path.write_text("{不是合法 JSON", encoding="utf-8")
    original_bytes = archive_path.read_bytes()
    model = FakeModel({})
    retriever = FakeRetriever([])

    exit_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "broken",
            "--session-dir",
            str(tmp_path),
        ],
        model=model,
        retriever=retriever,
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "会话存档损坏" in captured.err
    assert "原存档未改动" in captured.err
    assert archive_path.read_bytes() == original_bytes
    assert model.calls == []
    assert retriever.search_calls == []
    assert list(tmp_path.iterdir()) == [archive_path]


def test_chat_session_rejects_unsupported_version_without_touching_it(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    hit = evidence_hit()
    first_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": generate_answer(hit),
        }
    )
    first_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "future",
            "--session-dir",
            str(tmp_path),
        ],
        model=first_model,
        retriever=FakeRetriever([hit]),
    )
    capsys.readouterr()
    assert first_code == 0

    store = SessionStore(tmp_path)
    archive_path = store.path_for("future")
    payload = json.loads(archive_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 99
    archive_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    original_bytes = archive_path.read_bytes()
    second_model = FakeModel({})

    second_code = main(
        [
            "chat",
            "--message",
            "继续追问",
            "--session",
            "future",
            "--session-dir",
            str(tmp_path),
        ],
        model=second_model,
        retriever=FakeRetriever([]),
    )
    captured = capsys.readouterr()

    assert second_code == 1
    assert "会话存档版本不兼容" in captured.err
    assert "schema_version=99" in captured.err
    assert "原存档未改动" in captured.err
    assert archive_path.read_bytes() == original_bytes
    assert second_model.calls == []


def test_chat_session_save_failure_preserves_previous_archive(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    first_hit = evidence_hit(chunk_id="selfrag:saved:l40-48")
    first_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "atomic",
            "--session-dir",
            str(tmp_path),
        ],
        model=FakeModel(
            {
                "NLU": nlu_answer(),
                "Generate": generate_answer(first_hit, answer="第一轮回答。"),
            }
        ),
        retriever=FakeRetriever([first_hit]),
    )
    capsys.readouterr()
    assert first_code == 0
    archive_path = SessionStore(tmp_path).path_for("atomic")
    original_bytes = archive_path.read_bytes()

    def fail_replace(source: Any, destination: Any) -> None:
        raise OSError("磁盘已满")

    monkeypatch.setattr("myagent.chat.session.os.replace", fail_replace)
    second_close = evidence_hit(chunk_id="selfrag:unsaved:l260-270")
    second_code = main(
        [
            "chat",
            "--message",
            "它怎样判断自己生成得好不好？",
            "--session",
            "atomic",
            "--session-dir",
            str(tmp_path),
        ],
        model=FakeModel(
            {
                "NLU": nlu_answer(
                    standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                    retrieval_query="Self-RAG critique tokens",
                ),
                "Generate": generate_answer(
                    second_close,
                    answer="第二轮回答。",
                ),
            }
        ),
        retriever=FakeRetriever([second_close]),
    )
    captured = capsys.readouterr()

    assert second_code == 1
    assert "保存会话存档失败" in captured.err
    assert "原有存档已保留" in captured.err
    assert archive_path.read_bytes() == original_bytes
    assert [path.name for path in tmp_path.iterdir()] == [archive_path.name]
    archived = SessionStore(tmp_path).load("atomic")
    assert len(archived["turns"]) == 1
    assert archived["turns"][0]["answer"] == "第一轮回答。"


def test_chat_session_archive_excludes_credentials(
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore

    secret = "sk-issue15-secret-value"
    monkeypatch.setenv("PAPERHELPER_API_KEY", secret)
    model = FakeModel(
        {
            "NLU": RuntimeError(
                f"HTTP 401 Authorization: Bearer {secret} key={secret}"
            )
        }
    )

    exit_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "secure",
            "--session-dir",
            str(tmp_path),
        ],
        model=model,
        retriever=FakeRetriever([]),
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert secret not in captured.err
    assert secret not in captured.out
    archive_path = SessionStore(tmp_path).path_for("secure")
    archived_text = archive_path.read_text(encoding="utf-8")
    assert secret not in archived_text
    assert "Authorization" not in archived_text
    assert "Bearer sk-" not in archived_text
    archived = SessionStore(tmp_path).load("secure")
    assert archived["turns"][0]["status"] == "error"


def test_chat_cli_rejects_blank_session_id_without_calling_model(
    tmp_path: Path,
    capsys: Any,
) -> None:
    from myagent.cli import main

    model = FakeModel({})
    with pytest.raises(SystemExit) as error:
        main(
            [
                "chat",
                "--message",
                "Self-RAG 每一步都会检索吗？",
                "--session",
                "   ",
                "--session-dir",
                str(tmp_path),
            ],
            model=model,
            retriever=FakeRetriever([]),
        )
    captured = capsys.readouterr()

    assert error.value.code == 2
    assert "会话 ID 不能为空" in captured.err
    assert model.calls == []
    assert list(tmp_path.iterdir()) == []


def test_default_session_directory_is_local_and_gitignored() -> None:
    from myagent.chat.session import DEFAULT_SESSION_DIR

    project_root = Path(__file__).resolve().parents[2]
    assert DEFAULT_SESSION_DIR == project_root / "runs" / "sessions"
    gitignore_lines = {
        line.strip()
        for line in (project_root / ".gitignore")
        .read_text(encoding="utf-8")
        .splitlines()
    }
    assert "runs/" in gitignore_lines


def test_chat_api_uses_temporary_session_directory(tmp_path: Path) -> None:
    from myagent.chat import chat
    from myagent.chat.session import SessionStore

    hit = evidence_hit(chunk_id="selfrag:api:l52-59")
    result = chat(
        "Self-RAG 每一步都会检索吗？",
        model=FakeModel(
            {
                "NLU": nlu_answer(),
                "Generate": generate_answer(hit, answer="通过 chat 入口保存。"),
            }
        ),
        retriever=FakeRetriever([hit]),
        session_id="api-session",
        session_dir=tmp_path,
    )

    assert result["session_id"] == "api-session"
    archived = SessionStore(tmp_path).load("api-session")
    assert len(archived["turns"]) == 1
    assert archived["turns"][0]["answer"] == "通过 chat 入口保存。"
