import copy
import io
import json
import re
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


class SequenceModel:
    def __init__(self, responses: dict[str, list[Any]]) -> None:
        self.responses = {
            stage: list(items) for stage, items in responses.items()
        }
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, messages: list[dict[str, Any]], *, stage: str
    ) -> Any:
        from myagent.chat.client import ModelResult

        self.calls.append({"stage": stage, "messages": copy.deepcopy(messages)})
        response = self.responses[stage].pop(0)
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
                "input_tokens": 11 if stage == "NLU" else 101,
                "output_tokens": 3 if stage == "NLU" else 17,
                "total_tokens": 14 if stage == "NLU" else 118,
            },
            elapsed_ms=12.5 if stage == "NLU" else 34.5,
        )


class QueueRetriever:
    def __init__(
        self,
        batches: list[list[dict[str, Any]] | Exception],
    ) -> None:
        self.batches = list(batches)
        self.search_calls: list[dict[str, Any]] = []
        self.lookup_calls: list[str] = []
        self._known_hits: dict[str, dict[str, Any]] = {}

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        self.search_calls.append({"query": query, "top_k": top_k})
        batch = self.batches.pop(0)
        if isinstance(batch, Exception):
            raise batch
        for hit in batch:
            self._known_hits[hit["chunk_id"]] = hit
        return {
            "tool": "search_papers",
            "query": query,
            "top_k": top_k,
            "hits": copy.deepcopy(batch),
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        self.lookup_calls.append(chunk_id)
        return lookup_result(self._known_hits[chunk_id])


def nlu_answer(
    *,
    standalone_query: str = "Self-RAG 每一步都会检索吗？",
    retrieval_query: str = "Self-RAG retrieval token adaptive retrieval",
    entities: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "standalone_query": standalone_query,
        "retrieval_query": retrieval_query,
        "intent": "answer",
        "entities": entities if entities is not None else ["Self-RAG"],
    }


def nlu_clarify() -> dict[str, Any]:
    return {
        "standalone_query": "请明确要比较的任务、数据集和评价指标。",
        "retrieval_query": "",
        "intent": "clarify",
        "entities": ["Self-RAG", "Reflexion"],
        "response": "请补充比较任务、数据集或评价指标后再比较哪个更好。",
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


def run_interactive_main(
    tmp_path: Path,
    inputs: str,
    *,
    model: Any,
    retriever: Any,
    extra_args: list[str] | None = None,
) -> tuple[int, str, str]:
    from myagent.cli import main

    output = io.StringIO()
    error = io.StringIO()
    args = [
        "chat",
        "--session-dir",
        str(tmp_path / "sessions"),
        "--trace-dir",
        str(tmp_path / "traces"),
    ]
    if extra_args:
        args.extend(extra_args)
    exit_code = main(
        args,
        model=model,
        retriever=retriever,
        input_stream=io.StringIO(inputs),
        output_stream=output,
        error_stream=error,
    )
    return exit_code, output.getvalue(), error.getvalue()


def test_interactive_mode_shares_three_stage_flow_and_handles_local_commands(
    tmp_path: Path,
) -> None:
    from myagent.chat.trace import TraceStore

    hit1 = evidence_hit(1, chunk_id="selfrag:round1:l52-59", line_start=52, line_end=59)
    hit2 = evidence_hit(1, chunk_id="selfrag:round2:l264-275", line_start=264, line_end=275)
    hit3 = evidence_hit(
        1,
        chunk_id="reflexion:round3:l34-51",
        paper_id="reflexion",
        title="Reflexion: language agents with verbal reinforcement learning",
        section="Unknown",
        line_start=34,
        line_end=51,
        text="Reflexion agents verbally reflect on task feedback signals.",
    )
    model = SequenceModel(
        {
            "NLU": [
                nlu_answer(),
                nlu_answer(
                    standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                    retrieval_query="Self-RAG critique tokens factuality quality",
                ),
                nlu_answer(
                    standalone_query="Self-RAG 的反思机制和 Reflexion 的反思有什么区别？",
                    retrieval_query="Self-RAG reflection tokens Reflexion linguistic feedback",
                    entities=["Self-RAG", "Reflexion"],
                ),
                nlu_clarify(),
            ],
            "Generate": [
                generate_answer(hit1, answer="第一轮回答：按需检索。"),
                generate_answer(hit2, answer="第二轮回答：critique tokens 评价质量。"),
                generate_answer(
                    hit3,
                    answer="第三轮回答：Self-RAG 用特殊标记，Reflexion 用语言反馈与情景记忆。",
                ),
            ],
        }
    )
    retriever = QueueRetriever([[hit1], [hit2], [hit3]])
    inputs = (
        "Self-RAG 每一步都会检索吗？\n"
        "它怎样判断自己生成得好不好？\n"
        "那和 Reflexion 的反思有什么区别？\n"
        "所以哪个更好？\n"
        "/trace\n"
        "/corpus\n"
        "/new\n"
        "/trace\n"
        "/exit\n"
    )

    exit_code, output, error = run_interactive_main(
        tmp_path,
        inputs,
        model=model,
        retriever=retriever,
        extra_args=["--session", "dev"],
    )

    assert exit_code == 0
    assert error == ""
    assert [call["stage"] for call in model.calls] == [
        "NLU",
        "Generate",
        "NLU",
        "Generate",
        "NLU",
        "Generate",
        "NLU",
    ]
    assert len(retriever.search_calls) == 3
    assert "第一轮回答：按需检索。" in output
    assert "第二轮回答：critique tokens 评价质量。" in output
    assert "第三轮回答：Self-RAG 用特殊标记" in output
    assert "请补充比较任务、数据集或评价指标后再比较哪个更好。" in output
    assert "语料状态：" in output
    assert "索引状态：" in output
    assert "当前会话：dev" in output
    assert "轮次 " in output
    assert "[NLU]" in output and "[Retrieve]" in output and "[Generate]" in output
    assert "跳过原因：" in output
    assert "新会话：" in output
    assert "暂无轮次追踪记录" in output

    match = re.search(r"新会话：([^\s，。]+)", output)
    assert match is not None
    new_session_id = match.group(1)
    assert new_session_id != "dev"
    store = TraceStore(tmp_path / "traces")
    assert not store.path_for(new_session_id).exists()

    dev_records = store.load("dev")
    assert len(dev_records) == 4
    assert [record["action"] for record in dev_records] == [
        "answer",
        "answer",
        "answer",
        "clarify",
    ]
    assert dev_records[3]["stages"][1]["status"] == "skipped"
    assert dev_records[3]["stages"][2]["status"] == "skipped"
    assert dev_records[3]["stages"][1]["skip_reason"]

    session_archive = json.loads(
        (tmp_path / "sessions" / "dev.json").read_text(encoding="utf-8")
    )
    assert len(session_archive["turns"]) == 4
    assert [turn["action"] for turn in session_archive["turns"]] == [
        "answer",
        "answer",
        "answer",
        "clarify",
    ]


def test_interactive_and_single_message_use_same_trace_schema(
    tmp_path: Path,
) -> None:
    from myagent.cli import main
    from myagent.chat.trace import TraceStore

    hit = evidence_hit()
    single_model = SequenceModel(
        {"NLU": [nlu_answer()], "Generate": [generate_answer(hit)]}
    )
    single_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--session",
            "single",
            "--session-dir",
            str(tmp_path / "sessions"),
            "--trace-dir",
            str(tmp_path / "traces"),
        ],
        model=single_model,
        retriever=QueueRetriever([[hit]]),
    )
    assert single_code == 0

    interactive_model = SequenceModel(
        {"NLU": [nlu_answer()], "Generate": [generate_answer(hit)]}
    )
    exit_code, _, error = run_interactive_main(
        tmp_path,
        "Self-RAG 每一步都会检索吗？\n/exit\n",
        model=interactive_model,
        retriever=QueueRetriever([[hit]]),
        extra_args=["--session", "interactive"],
    )
    assert exit_code == 0
    assert error == ""

    store = TraceStore(tmp_path / "traces")
    single_record = store.load("single")[0]
    interactive_record = store.load("interactive")[0]
    assert [s["stage"] for s in single_record["stages"]] == [
        s["stage"] for s in interactive_record["stages"]
    ] == ["NLU", "Retrieve", "Generate"]
    assert single_record["nlu"] == interactive_record["nlu"]
    assert single_record["evidence"] == interactive_record["evidence"]
    assert single_record["citations"] == interactive_record["citations"]
    assert single_record["action"] == interactive_record["action"] == "answer"
    assert set(single_record) == set(interactive_record)
    assert [item["tool"] for item in single_record["tool_calls"]] == [
        item["tool"] for item in interactive_record["tool_calls"]
    ]


def test_interactive_continues_after_retrieval_failure_and_restart_shows_old_trace(
    tmp_path: Path,
) -> None:
    from myagent.chat.trace import TraceStore, earliest_failing_stage

    hit1 = evidence_hit(1, chunk_id="selfrag:ok1:l52-59")
    hit3 = evidence_hit(1, chunk_id="selfrag:ok3:l268-271", line_start=268, line_end=271)
    model = SequenceModel(
        {
            "NLU": [
                nlu_answer(),
                nlu_answer(
                    standalone_query="第二轮触发检索故障",
                    retrieval_query="Self-RAG retrieval failure trigger",
                ),
                nlu_answer(
                    standalone_query="故障后继续提问",
                    retrieval_query="Self-RAG adaptive retrieval after recovery",
                ),
            ],
            "Generate": [
                generate_answer(hit1, answer="故障前回答。"),
                generate_answer(hit3, answer="故障恢复后的回答。"),
            ],
        }
    )
    retriever = QueueRetriever(
        [[hit1], ValueError("模拟检索工具故障：BM25 索引已过期（stale）"), [hit3]]
    )
    inputs = (
        "Self-RAG 每一步都会检索吗？\n"
        "第二轮触发检索故障\n"
        "故障后继续提问\n"
        "/trace\n"
        "/new\n"
        "/trace\n"
        "/exit\n"
    )
    exit_code, output, error = run_interactive_main(
        tmp_path,
        inputs,
        model=model,
        retriever=retriever,
        extra_args=["--session", "recover"],
    )

    assert exit_code == 0
    assert "错误环节：Retrieve" in error
    assert "模拟检索工具故障" in error
    assert [call["stage"] for call in model.calls] == [
        "NLU",
        "Generate",
        "NLU",
        "NLU",
        "Generate",
    ]
    assert "故障前回答。" in output
    assert "故障恢复后的回答。" in output
    assert "最早失败阶段：Retrieve" in output
    assert "跳过原因：" in output
    assert "状态=error" in output
    assert "状态=skipped" in output
    assert "暂无轮次追踪记录" in output

    store = TraceStore(tmp_path / "traces")
    records = store.load("recover")
    assert len(records) == 3
    assert [record["status"] for record in records] == ["ok", "error", "ok"]
    failing = records[1]
    assert failing["error"]["stage"] == "Retrieve"
    assert [stage["status"] for stage in failing["stages"]] == [
        "ok",
        "error",
        "skipped",
    ]
    assert "Retrieve" in failing["stages"][2]["skip_reason"]
    assert earliest_failing_stage(failing) == "Retrieve"
    assert [item["stage"] for item in failing["model_requests"]] == ["NLU"]
    assert failing["tool_calls"][0]["tool"] == "search_papers"
    assert failing["tool_calls"][0]["status"] == "error"

    session_archive = json.loads(
        (tmp_path / "sessions" / "recover.json").read_text(encoding="utf-8")
    )
    assert [turn["status"] for turn in session_archive["turns"]] == [
        "ok",
        "error",
        "ok",
    ]

    restart_model = SequenceModel(
        {
            "NLU": [
                nlu_answer(
                    standalone_query="重启后继续追问",
                    retrieval_query="Self-RAG critique tokens",
                )
            ],
            "Generate": [generate_answer(hit3, answer="重启后的回答。")],
        }
    )
    restart_code, restart_output, restart_error = run_interactive_main(
        tmp_path,
        "/trace\n重启后继续追问\n/exit\n",
        model=restart_model,
        retriever=QueueRetriever([[hit3]]),
        extra_args=["--session", "recover"],
    )
    assert restart_code == 0
    assert restart_error == ""
    assert "当前会话：recover" in restart_output
    assert "故障前回答。" in restart_output
    assert "最早失败阶段：Retrieve" in restart_output
    assert "重启后的回答。" in restart_output
    assert restart_model.calls[0]["messages"][1:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {"role": "assistant", "content": "故障前回答。"},
        {"role": "user", "content": "故障后继续提问"},
        {"role": "assistant", "content": "故障恢复后的回答。"},
        {"role": "user", "content": "重启后继续追问"},
    ]
    assert len(store.load("recover")) == 4


def test_interactive_trace_isolated_after_new_and_restore_other_session(
    tmp_path: Path,
) -> None:
    from myagent.chat.trace import TraceStore

    hit_a = evidence_hit(1, chunk_id="selfrag:a:l52-59")
    hit_b = evidence_hit(1, chunk_id="selfrag:b:l268-271", line_start=268, line_end=271)
    exit_code, output, error = run_interactive_main(
        tmp_path,
        "会话A的问题\n/new\n",
        model=SequenceModel(
            {"NLU": [nlu_answer()], "Generate": [generate_answer(hit_a)]}
        ),
        retriever=QueueRetriever([[hit_a]]),
        extra_args=["--session", "session-a"],
    )
    assert exit_code == 0
    assert error == ""
    assert "会话：session-a" in output

    exit_code_b, output_b, error_b = run_interactive_main(
        tmp_path,
        "会话B的问题\n/exit\n",
        model=SequenceModel(
            {"NLU": [nlu_answer()], "Generate": [generate_answer(hit_b)]}
        ),
        retriever=QueueRetriever([[hit_b]]),
        extra_args=["--session", "session-b"],
    )
    assert exit_code_b == 0
    assert error_b == ""
    assert "会话：session-b" in output_b

    exit_code_a, output_a, error_a = run_interactive_main(
        tmp_path,
        "/trace\n/exit\n",
        model=SequenceModel({"NLU": [], "Generate": []}),
        retriever=QueueRetriever([]),
        extra_args=["--session", "session-a"],
    )
    assert exit_code_a == 0
    assert error_a == ""
    assert "会话A的问题" in output_a
    assert "会话B的问题" not in output_a
    store = TraceStore(tmp_path / "traces")
    assert len(store.load("session-a")) == 1
    assert len(store.load("session-b")) == 1
    assert (
        store.load("session-a")[0]["user_turn"]["message"] == "会话A的问题"
    )


def test_interactive_redacts_secrets_on_failure_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent.chat.trace import TraceStore

    secret = "sk-interactive-secret-777"
    monkeypatch.setenv("PAPERHELPER_API_KEY", secret)
    hit = evidence_hit(1, chunk_id="selfrag:after-secret:l52-59")
    model = SequenceModel(
        {
            "NLU": [
                RuntimeError(
                    f"HTTP 401 Authorization: Bearer {secret} key={secret}"
                ),
                nlu_answer(
                    standalone_query="故障后恢复",
                    retrieval_query="Self-RAG retrieval token",
                ),
            ],
            "Generate": [generate_answer(hit, answer="脱敏后继续回答。")],
        }
    )
    exit_code, output, error = run_interactive_main(
        tmp_path,
        "触发模型异常\n/trace\n恢复提问\n/trace\n/exit\n",
        model=model,
        retriever=QueueRetriever([[hit]]),
        extra_args=["--session", "secure"],
    )

    assert exit_code == 0
    assert "错误环节：NLU" in error
    assert "脱敏后继续回答。" in output
    combined = output + error
    assert secret not in combined
    assert "Authorization" not in combined
    assert "Bearer sk-" not in combined

    trace_text = TraceStore(tmp_path / "traces").path_for(
        "secure"
    ).read_text(encoding="utf-8")
    session_text = (tmp_path / "sessions" / "secure.json").read_text(
        encoding="utf-8"
    )
    for text in (trace_text, session_text):
        assert secret not in text
        assert "Authorization" not in text
        assert "Bearer sk-" not in text


def test_interactive_handles_empty_input_and_unknown_command_locally(
    tmp_path: Path,
) -> None:
    model = SequenceModel({"NLU": [], "Generate": []})
    retriever = QueueRetriever([])
    exit_code, output, error = run_interactive_main(
        tmp_path,
        "\n   \n/unknown\n/exit\n",
        model=model,
        retriever=retriever,
    )
    assert exit_code == 0
    assert error == ""
    assert model.calls == []
    assert retriever.search_calls == []
    assert "请输入论文问题" in output or "未知命令" in output


def test_corpus_status_reports_availability_without_model_calls(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.diagnostics import format_corpus_status

    available = {
        "corpus": {
            "available": True,
            "paper_count": 20,
            "chunk_count": 2858,
            "fingerprint": "f4c52b90eb741d74",
            "path": "corpus/chunks.jsonl",
            "reason": None,
        },
        "index": {
            "available": True,
            "row_count": 2858,
            "fingerprint": "d08c654b7d23e475",
            "path": "corpus/bm25.sqlite",
            "reason": None,
        },
    }
    rendered = format_corpus_status(available)
    assert "语料状态：可用" in rendered
    assert "20 篇论文" in rendered
    assert "2858 块" in rendered
    assert "索引状态：可用" in rendered
    assert "2858 行" in rendered
    assert "f4c52b90eb741d74" in rendered
    assert "d08c654b7d23e475" in rendered

    unavailable = {
        "corpus": {
            "available": False,
            "paper_count": 0,
            "chunk_count": 0,
            "fingerprint": None,
            "path": "corpus/chunks.jsonl",
            "reason": "块文件不存在",
        },
        "index": {
            "available": False,
            "row_count": 0,
            "fingerprint": None,
            "path": "corpus/bm25.sqlite",
            "reason": "BM25 索引不存在",
        },
    }
    rendered_unavailable = format_corpus_status(unavailable)
    assert "语料状态：不可用" in rendered_unavailable
    assert "块文件不存在" in rendered_unavailable
    assert "索引状态：不可用" in rendered_unavailable
    assert "BM25 索引不存在" in rendered_unavailable


def test_interactive_enters_without_model_config_for_local_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)
    monkeypatch.delenv("PAPERHELPER_MODEL", raising=False)

    exit_code, output, error = run_interactive_main(
        tmp_path,
        "/corpus\n/trace\n/exit\n",
        model=None,
        retriever=QueueRetriever([]),
    )

    assert exit_code == 0
    assert error == ""
    assert "语料状态：" in output
    assert "索引状态：" in output
    assert "暂无轮次追踪记录" in output
    assert "PAPERHELPER_BASE_URL" not in output + error


def test_interactive_lazily_requires_model_config_only_on_first_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)
    monkeypatch.delenv("PAPERHELPER_MODEL", raising=False)
    retriever = QueueRetriever([])

    exit_code, output, error = run_interactive_main(
        tmp_path,
        "第一次提问\n/exit\n",
        model=None,
        retriever=retriever,
    )

    assert exit_code == 0
    assert "PAPERHELPER_BASE_URL" in error
    assert "PAPERHELPER_API_KEY" in error
    assert "已退出交互模式" in output
    assert retriever.search_calls == []
    assert not list((tmp_path / "sessions").glob("*"))
    assert not list((tmp_path / "traces").glob("*"))


def test_interactive_trace_failure_rolls_back_and_continues(
    tmp_path: Path,
) -> None:
    from myagent.chat.session import SessionStore
    from myagent.chat.trace import TraceStore

    hit = evidence_hit(1, chunk_id="selfrag:interactive-rollback:l52-59")
    trace_store = TraceStore(tmp_path / "traces")
    trace_path = trace_store.path_for("interactive-rollback")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_bytes(b"{broken trace\n")
    model = SequenceModel(
        {"NLU": [nlu_answer()], "Generate": [generate_answer(hit)]}
    )

    exit_code, output, error = run_interactive_main(
        tmp_path,
        "触发追踪保存失败\n/exit\n",
        model=model,
        retriever=QueueRetriever([[hit]]),
        extra_args=["--session", "interactive-rollback"],
    )

    assert exit_code == 0
    assert "存档错误" in error
    assert "已退出交互模式" in output
    assert not SessionStore(tmp_path / "sessions").path_for(
        "interactive-rollback"
    ).exists()
    assert trace_path.read_bytes() == b"{broken trace\n"
