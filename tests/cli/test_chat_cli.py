import copy
import os
import subprocess
import sys

import pytest


def hit(
    rank: int = 1,
    *,
    chunk_id: str = "selfrag:3-2-2:l52-59:c10-20:abcdef123456",
) -> dict[str, object]:
    return {
        "rank": rank,
        "score": 1.234567,
        "chunk_id": chunk_id,
        "paper_id": "selfrag",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
        "section": "3.2.2 Training the Generator Model",
        "line_start": 52,
        "line_end": 59,
        "text": "SELF-RAG first determines whether retrieval would be helpful.",
        "source_path": "reference/corpus/papers/text/selfrag.txt",
    }


class FakeModel:
    def __init__(self, responses: dict[str, object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def complete_json(
        self, messages: list[dict[str, str]], *, stage: str
    ) -> object:
        from myagent.chat.client import ModelResult

        self.calls.append({"stage": stage, "messages": copy.deepcopy(messages)})
        response = self.responses[stage]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, ModelResult):
            return response
        return ModelResult(
            stage=stage,
            ok=True,
            content=response,
            model="fake-model",
            usage={
                "available": True,
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
            elapsed_ms=8.0,
        )


class FakeRetriever:
    def __init__(self, hits: list[dict[str, object]]) -> None:
        self.hits = hits
        self.search_calls: list[dict[str, object]] = []
        self.lookup_calls: list[str] = []

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, object]:
        self.search_calls.append({"query": query, "top_k": top_k})
        return {"hits": copy.deepcopy(self.hits)}

    def retrieve_chunk(self, chunk_id: str) -> dict[str, object]:
        self.lookup_calls.append(chunk_id)
        selected = next(
            item for item in self.hits if item["chunk_id"] == chunk_id
        )
        return {
            "chunk": copy.deepcopy(selected),
            "paper": {
                "paper_id": selected["paper_id"],
                "title": selected["title"],
            },
            "source_path": selected["source_path"],
            "source_lines": [{"line": 52, "text": selected["text"]}],
        }


def nlu_answer() -> dict[str, object]:
    return {
        "standalone_query": "Self-RAG 每一步都会检索吗？",
        "retrieval_query": "Self-RAG retrieval token adaptive retrieval",
        "intent": "answer",
        "entities": ["Self-RAG"],
    }


def test_chat_cli_prints_answer_citations_and_original_locations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    candidate = hit()
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "Self-RAG 并非每一步都检索，而是按需检索。",
                "claims": [
                    {
                        "text": "SELF-RAG 会先判断检索是否有帮助。",
                        "chunk_ids": [candidate["chunk_id"]],
                    }
                ],
                "insufficient_evidence": False,
            },
        }
    )

    exit_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=model,
        retriever=FakeRetriever([candidate]),
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "Self-RAG 并非每一步都检索" in captured.out
    assert "结论与引用：" in captured.out
    assert str(candidate["chunk_id"]) in captured.out
    assert "引用来源：" in captured.out
    assert "块 ID：" in captured.out
    assert "论文：selfrag" in captured.out
    assert "章节：3.2.2 Training the Generator Model" in captured.out
    assert "原始行号：52-59" in captured.out
    assert "reference/corpus/papers/text/selfrag.txt" in captured.out


def test_chat_cli_handles_empty_message_locally_without_calling_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    model = FakeModel({})
    retriever = FakeRetriever([])

    with pytest.raises(SystemExit) as error:
        main(["chat", "--message", "   "], model=model, retriever=retriever)

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "消息不能为空" in captured.err
    assert model.calls == []
    assert retriever.search_calls == []


def test_chat_cli_missing_configuration_names_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)
    monkeypatch.delenv("PAPERHELPER_MODEL", raising=False)

    with pytest.raises(SystemExit) as error:
        main(["chat", "--message", "Self-RAG 每一步都会检索吗？"])

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "PAPERHELPER_BASE_URL" in captured.err
    assert "PAPERHELPER_API_KEY" in captured.err
    assert "PAPERHELPER_MODEL" in captured.err


def test_chat_cli_shows_failed_stage_and_masks_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    secret = "sk-cli-secret-999"
    monkeypatch.setenv("PAPERHELPER_API_KEY", secret)
    model = FakeModel(
        {
            "NLU": RuntimeError(
                f"HTTP 401 Authorization: Bearer {secret}"
            )
        }
    )

    exit_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=model,
        retriever=FakeRetriever([hit()]),
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "错误环节：NLU" in captured.err
    assert secret not in captured.err
    assert secret not in captured.out
    assert "Bearer sk-cli" not in captured.err


def test_chat_cli_prints_clarify_and_insufficient_outcomes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main
    from myagent.chat.client import ModelResult, unknown_usage

    clarify_model = FakeModel(
        {
            "NLU": {
                "standalone_query": "",
                "retrieval_query": "",
                "intent": "clarify",
                "entities": [],
            }
        }
    )
    clarify_code = main(
        ["chat", "--message", "所以哪个更好？"],
        model=clarify_model,
        retriever=FakeRetriever([]),
    )
    clarify_out = capsys.readouterr()
    assert clarify_code == 0
    assert "需要澄清：" in clarify_out.out
    assert "缺失条件" in clarify_out.out

    empty_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "缺口",
                "claims": [],
                "insufficient_evidence": True,
            },
        }
    )
    insufficient_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=empty_model,
        retriever=FakeRetriever([]),
    )
    insufficient_out = capsys.readouterr()
    assert insufficient_code == 0
    assert "证据不足" in insufficient_out.out
    assert "未找到候选证据" in insufficient_out.out

    failure_model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": ModelResult(
                stage="Generate",
                ok=False,
                content=None,
                model="fake-model",
                usage=unknown_usage(),
                elapsed_ms=2.0,
                error_kind="response_format",
                error="模型响应格式异常（Generate）：缺少 choices",
            ),
        }
    )
    failure_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=failure_model,
        retriever=FakeRetriever([hit()]),
    )
    failure_out = capsys.readouterr()
    assert failure_code == 1
    assert "错误环节：Generate" in failure_out.err
    assert "response_format" in failure_out.err
    assert "缺少 choices" in failure_out.err


def test_chat_cli_subprocess_without_config_or_message_fails_locally() -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PAPERHELPER_")
    }
    empty = subprocess.run(
        [sys.executable, "-m", "myagent", "chat", "--message", ""],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert empty.returncode != 0
    assert "消息不能为空" in empty.stderr
    assert "PAPERHELPER_BASE_URL" not in empty.stderr

    missing_config = subprocess.run(
        [
            sys.executable,
            "-m",
            "myagent",
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert missing_config.returncode != 0
    assert "PAPERHELPER_BASE_URL" in missing_config.stderr
    assert "PAPERHELPER_API_KEY" in missing_config.stderr


def test_chat_cli_reports_trace_failure_and_rolls_back_session(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore

    session_dir = tmp_path / "sessions"
    trace_dir = tmp_path / "traces"
    trace_path = TraceStore(trace_dir).path_for("cli-rollback")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_bytes(b"{broken trace\n")
    candidate = hit()
    model = FakeModel(
        {
            "NLU": nlu_answer(),
            "Generate": {
                "answer": "不应保存。",
                "claims": [
                    {
                        "text": "结论",
                        "chunk_ids": [candidate["chunk_id"]],
                    }
                ],
                "insufficient_evidence": False,
            },
        }
    )

    exit_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "cli-rollback",
            "--session-dir",
            str(session_dir),
            "--trace-dir",
            str(trace_dir),
        ],
        model=model,
        retriever=FakeRetriever([candidate]),
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "存档错误" in captured.err
    assert not SessionStore(session_dir).path_for("cli-rollback").exists()
