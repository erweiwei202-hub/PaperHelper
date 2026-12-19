import json
from pathlib import Path

import pytest


def test_offline_replay_covers_four_rounds_and_two_negative_examples(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.replay import (
        DEFAULT_DEMO_PATH,
        DEFAULT_FIXTURE_PATH,
        run_demo_replay,
    )
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TRACE_SCHEMA_VERSION, TraceStore

    output_dir = tmp_path / "replay"
    summary = run_demo_replay(
        output_dir,
        fixture_path=DEFAULT_FIXTURE_PATH,
        demo_path=DEFAULT_DEMO_PATH,
    )

    assert summary["schema_version"] == 1
    assert summary["source_demo_ids"] == [
        "DEMO-001",
        "DEMO-002",
        "DEMO-003",
        "DEMO-004",
        "DEMO-005",
        "DEMO-006",
    ]
    offline = summary["offline_replay"]
    assert offline["attempted"] == 6
    assert offline["completed"] == 6
    assert offline["status"] == "completed"
    cases = {item["id"]: item for item in offline["cases"]}
    assert all(item["matched_expected"] for item in offline["cases"])
    assert cases["DEMO-001"]["action"] == "answer"
    assert cases["DEMO-002"]["action"] == "answer"
    assert cases["DEMO-003"]["action"] == "answer"
    assert cases["DEMO-004"]["action"] == "clarify"
    assert cases["DEMO-005"]["action"] == "out_of_scope"
    assert cases["DEMO-006"]["action"] == "insufficient_evidence"
    assert cases["DEMO-006"]["insufficient_evidence"] is True

    for case_id in ("DEMO-001", "DEMO-002", "DEMO-003"):
        assert cases[case_id]["citations"]
        assert cases[case_id]["evidence"]
        assert cases[case_id]["standalone_query"]
        assert cases[case_id]["retrieval_query"]
    assert {
        citation["paper_id"] for citation in cases["DEMO-003"]["citations"]
    } == {"selfrag", "reflexion"}
    assert "Retrieve" in cases["DEMO-004"]["skip_reasons"]
    assert "Generate" in cases["DEMO-004"]["skip_reasons"]
    assert "Retrieve" in cases["DEMO-005"]["skip_reasons"]
    assert "Generate" in cases["DEMO-005"]["skip_reasons"]

    failure = offline["failure_injection"]
    assert failure["status"] == "error"
    assert failure["earliest_failing_stage"] == "Retrieve"
    assert failure["stage_statuses"] == {
        "NLU": "ok",
        "Retrieve": "error",
        "Generate": "skipped",
    }
    assert "Retrieve" in failure["skip_reasons"]["Generate"]
    assert failure["model_request_stages"] == ["NLU"]
    assert failure["tool_calls"][0]["tool"] == "search_papers"
    assert failure["tool_calls"][0]["status"] == "error"

    real = summary["real_calls"]
    assert real["attempted"] == 0
    assert real["completed"] == 0
    assert real["status"] == "not_run"
    assert "离线" in real["reason"] or "未配置" in real["reason"]

    trace_store = TraceStore(output_dir / "traces")
    demo_c01 = trace_store.load("demo-c01")
    assert len(demo_c01) == 4
    assert all(
        record["schema_version"] == TRACE_SCHEMA_VERSION
        for record in demo_c01
    )
    assert [
        record["stages"][0]["input"]["history"] for record in demo_c01
    ] == [
        [],
        [
            {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
            {"role": "assistant", "content": cases["DEMO-001"]["answer"]},
        ],
        [
            {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
            {"role": "assistant", "content": cases["DEMO-001"]["answer"]},
            {"role": "user", "content": "它怎样判断自己生成得好不好？"},
            {"role": "assistant", "content": cases["DEMO-002"]["answer"]},
        ],
        [
            {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
            {"role": "assistant", "content": cases["DEMO-001"]["answer"]},
            {"role": "user", "content": "它怎样判断自己生成得好不好？"},
            {"role": "assistant", "content": cases["DEMO-002"]["answer"]},
            {"role": "user", "content": "那和 Reflexion 的反思有什么区别？"},
            {"role": "assistant", "content": cases["DEMO-003"]["answer"]},
        ],
    ]
    assert all(
        request["usage_known"] is False
        for record in demo_c01
        for request in record["model_requests"]
    )
    session_archive = SessionStore(output_dir / "sessions").load("demo-c01")
    assert len(session_archive["turns"]) == 4
    assert [turn["action"] for turn in session_archive["turns"]] == [
        "answer",
        "answer",
        "answer",
        "clarify",
    ]

    failure_trace = trace_store.load("demo-failure")[0]
    assert failure_trace["status"] == "error"
    assert [stage["status"] for stage in failure_trace["stages"]] == [
        "ok",
        "error",
        "skipped",
    ]
    assert failure_trace["stages"][2]["skip_reason"]

    summary_path = output_dir / "replay_summary.json"
    assert summary_path.is_file()
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["offline_replay"]["completed"] == 6


def test_real_call_count_is_recorded_separately_when_unconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.evaluation.replay import run_demo_replay

    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)

    summary = run_demo_replay(tmp_path / "replay", real_call=True)

    assert summary["offline_replay"]["completed"] == 6
    real = summary["real_calls"]
    assert real["attempted"] == 0
    assert real["completed"] == 0
    assert real["planned"] == 6
    assert real["status"] == "blocked"
    assert "PAPERHELPER_BASE_URL" in real["reason"]
    assert "PAPERHELPER_API_KEY" in real["reason"]


def test_real_call_mode_uses_local_bm25_and_writes_real_replay_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import myagent.evaluation.replay as replay
    from myagent.chat.client import ModelResult

    hit = {
        "rank": 1,
        "score": 9.5,
        "chunk_id": "selfrag:real-mode:l52-59:c10-20:abcdef123456",
        "paper_id": "selfrag",
        "title": "Self-RAG",
        "section": "1 INTRODUCTION",
        "line_start": 52,
        "line_end": 59,
        "text": "Self-RAG retrieves on demand.",
        "source_path": "reference/corpus/papers/text/selfrag.txt",
    }

    class FakeRealModel:
        def __init__(self, config: object) -> None:
            self.config = config
            self.nlu_calls = 0
            self.generate_calls = 0

        def complete_json(self, messages, *, stage: str) -> ModelResult:
            if stage == "NLU":
                self.nlu_calls += 1
                message = messages[-1]["content"]
                if "订" in message:
                    content = {
                        "standalone_query": message,
                        "retrieval_query": "",
                        "intent": "out_of_scope",
                        "entities": [],
                    }
                elif "哪个更好" in message:
                    content = {
                        "standalone_query": "请补充比较条件",
                        "retrieval_query": "",
                        "intent": "clarify",
                        "entities": [],
                    }
                else:
                    content = {
                        "standalone_query": message,
                        "retrieval_query": f"真实检索查询-{self.nlu_calls}",
                        "intent": "answer",
                        "entities": ["Self-RAG"],
                    }
            else:
                self.generate_calls += 1
                payload = json.loads(messages[-1]["content"])
                content = {
                    "answer": "真实模式回答。",
                    "claims": [
                        {
                            "text": "真实模式结论。",
                            "chunk_ids": [
                                payload["evidence"][0]["chunk_id"]
                            ],
                        }
                    ],
                    "insufficient_evidence": False,
                }
            return ModelResult(
                stage=stage,
                ok=True,
                content=content,
                model="fake-real-model",
                usage={
                    "available": True,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
                elapsed_ms=1.0,
            )

    class FakeRealRetriever:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def search_papers(self, query: str, top_k: int = 5) -> dict:
            self.queries.append(query)
            return {"hits": [dict(hit)]}

        def retrieve_chunk(self, chunk_id: str) -> dict:
            return {
                "chunk": dict(hit),
                "paper": {"paper_id": "selfrag", "title": "Self-RAG"},
                "source_path": hit["source_path"],
            }

    fake_model = FakeRealModel(object())
    fake_retriever = FakeRealRetriever()
    monkeypatch.setattr(replay, "load_model_config", lambda: object())
    monkeypatch.setattr(
        replay, "OpenAICompatibleClient", lambda config: fake_model
    )
    monkeypatch.setattr(replay, "PaperRetriever", lambda: fake_retriever)

    output_dir = tmp_path / "replay"
    summary = replay.run_demo_replay(output_dir, real_call=True)

    real = summary["real_calls"]
    assert real["attempted"] == 6
    assert real["completed"] == 6
    assert real["planned"] == 6
    assert real["status"] == "completed"
    assert "本地 BM25" in real["reason"]
    assert fake_model.nlu_calls == 6
    assert fake_model.generate_calls == 4
    assert fake_retriever.queries == [
        "真实检索查询-1",
        "真实检索查询-2",
        "真实检索查询-3",
        "真实检索查询-6",
    ]
    assert real["cases"][0]["trace_file"] == (
        "real-replay/traces/demo-c01.jsonl"
    )
    assert (output_dir / "real-replay" / "traces" / "demo-c01.jsonl").is_file()
    assert not (output_dir / "real-replay" / "real-replay").exists()


def test_real_mode_main_returns_nonzero_when_model_config_is_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import myagent.evaluation.replay as replay

    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)
    output_dir = tmp_path / "replay"

    exit_code = replay.main(["--real", "--output", str(output_dir)])

    assert exit_code != 0
    summary = json.loads(
        (output_dir / "replay_summary.json").read_text(encoding="utf-8")
    )
    assert summary["offline_replay"]["completed"] == 6
    assert summary["real_calls"]["status"] == "blocked"


def test_real_mode_main_returns_nonzero_when_real_calls_are_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import myagent.evaluation.replay as replay

    def fake_run(
        output_dir,
        *,
        fixture_path=None,
        demo_path=None,
        real_call: bool = False,
    ) -> dict:
        return {
            "schema_version": 1,
            "offline_replay": {
                "attempted": 6,
                "completed": 6,
                "mode": "fixture",
                "cases": [],
            },
            "real_calls": {
                "attempted": 6,
                "completed": 5,
                "planned": 6,
                "status": "incomplete",
                "reason": "模拟一条真实调用未完成",
                "cases": [],
            },
            "summary_path": str(tmp_path / "replay_summary.json"),
        }

    monkeypatch.setattr(replay, "run_demo_replay", fake_run)
    assert replay.main(["--real", "--output", str(tmp_path)]) != 0
    capsys.readouterr()

    completed = fake_run(tmp_path, real_call=True)
    completed["real_calls"]["completed"] = 6
    completed["real_calls"]["status"] = "completed"
    monkeypatch.setattr(
        replay, "run_demo_replay", lambda *args, **kwargs: completed
    )
    assert replay.main(["--real", "--output", str(tmp_path)]) == 0
