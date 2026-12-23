import copy
import json
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import myagent.experiments.agent_evaluation as evaluation
from myagent.evaluation.agent_eval import (
    AgentEvaluationError,
    _atomic_write,
    canonical_sha256,
    read_json,
)
from myagent.experiments.agent_evaluation import (
    _RunBudget,
    _BudgetedModel,
    _write_raw_index,
    rescore_run,
    run_evaluation,
    verify_evaluation,
)
from myagent.llm.client import ModelConfig, OpenAICompatibleClient


RESOURCE_IDENTITY = {
    "corpus_sha256": "test-corpus",
    "chunks_sha256": "test-chunks",
    "chunk_config_sha256": None,
}


def test_incomplete_raw_index_recovery_preserves_prior_index(
    tmp_path,
) -> None:
    session = tmp_path / "raw" / "zq1" / "sessions" / "s01.json"
    session.parent.mkdir(parents=True)
    session.write_text('{"status":"running"}\n', encoding="utf-8")
    manifest = {
        "raw_index": "raw/index.json",
        "raw_index_sha256": _write_raw_index(tmp_path),
    }
    session.write_text('{"status":"completed"}\n', encoding="utf-8")

    evaluation._recover_incomplete_raw_index(tmp_path, manifest)

    evaluation._verify_raw_index(tmp_path, manifest)
    recovery_path = next((tmp_path / "raw" / "recovery").glob("*/recovery.json"))
    recovery = read_json(recovery_path)
    assert "zq1/sessions/s01.json" in recovery["changed"]
    assert (recovery_path.parent / "previous-index.json").is_file()
    assert manifest["raw_recoveries"]


class _UnusedRetriever:
    pass


class _ProbeModel:
    triggered = False
    requests = []

    def complete_json(self, messages, *, stage):
        del stage
        self.__class__.requests.append(copy.deepcopy(list(messages)))
        if not self.__class__.triggered:
            self.__class__.triggered = True
            return {
                "action": "tool",
                "tool_calls": [
                    {
                        "name": "search_papers",
                        "arguments": {
                            "query": "Self-RAG retrieval reflection",
                            "top_k": 2,
                        },
                    }
                ],
            }
        return {
            "action": "capability",
            "answer": "固定探针说明。",
            "claims": [],
            "gaps": [],
        }


class _CapabilityModel:
    def complete_json(self, messages, *, stage):
        del messages, stage
        return {
            "action": "capability",
            "answer": "固定探针说明。",
            "claims": [],
            "gaps": [],
        }


class _InterruptResumeModel:
    fail_positions = {4, 7}
    total_calls = 0
    calls_by_run = []

    def __init__(self):
        self.run_number = len(self.__class__.calls_by_run)
        self.__class__.calls_by_run.append(0)

    def complete_json(self, messages, *, stage):
        del messages, stage
        self.__class__.total_calls += 1
        self.__class__.calls_by_run[self.run_number] += 1
        if self.__class__.total_calls in self.__class__.fail_positions:
            raise KeyboardInterrupt("测试注入中断")
        return {
            "action": "capability",
            "answer": "中断恢复探针。",
            "claims": [],
            "gaps": [],
        }


def _run_with_fake_identity(**kwargs):
    original = evaluation._resource_identity
    evaluation._resource_identity = lambda: copy.deepcopy(RESOURCE_IDENTITY)
    try:
        return run_evaluation(**kwargs)
    finally:
        evaluation._resource_identity = original


@pytest.fixture(scope="module")
def completed_qa_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa-probe")
    payload = read_json(
        Path("data/agent_eval/pilot-qa-draft-v3.json"),
        description="QA 题库",
    )
    marker = "LEAK-MARKER-7F3B9C"
    scoring = payload["records"][0]["scoring"]
    scoring["required_points"].append(marker)
    scoring["forbidden_conclusions"].append(marker)
    scoring["evidence"][0]["supports"].append(marker)
    dataset = root / "dataset.json"
    _atomic_write(
        dataset,
        (
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    _ProbeModel.triggered = False
    _ProbeModel.requests = []
    result = _run_with_fake_identity(
        card="QA-pilot",
        dataset_path=dataset,
        mode="offline",
        run_id="qa-probe",
        runs_root=root / "runs",
        models={"slot": _ProbeModel()},
    )
    return {
        "root": root,
        "run_dir": Path(result["run_dir"]),
        "marker": marker,
        "result": result,
    }


@pytest.fixture(scope="module")
def completed_m1_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("m1-probe")
    result = _run_with_fake_identity(
        card="M1",
        dataset_path="data/agent_eval/m1-draft-v1.json",
        mode="offline",
        run_id="m1-probe",
        runs_root=root / "runs",
        models={
            "shared": _CapabilityModel(),
            "slot": _CapabilityModel(),
        },
        retrievers={
            "shared": _UnusedRetriever(),
            "slot": _UnusedRetriever(),
        },
    )
    return Path(result["run_dir"])


def test_stage_two_execution_records_tool_roundtrip_without_scoring_leak(
    completed_qa_run,
):
    result = completed_qa_run["result"]
    run_dir = completed_qa_run["run_dir"]
    marker = completed_qa_run["marker"]

    assert result["planned"] == 16
    assert result["completed"] == 16
    assert result["plan"]["groups"] == 4
    assert result["plan"]["rounds"] == 16
    assert result["plan"]["response_rounds"] == 10

    serialized_requests = json.dumps(
        _ProbeModel.requests, ensure_ascii=False
    )
    assert marker not in serialized_requests
    assert any(
        message.get("role") == "tool"
        for request in _ProbeModel.requests
        for message in request
    )
    raw_files = [
        run_dir / "raw" / "slot" / "sessions" / "s01.json",
        run_dir / "raw" / "slot" / "traces" / "s01.jsonl",
    ]
    assert all(marker not in path.read_text(encoding="utf-8") for path in raw_files)
    assert verify_evaluation(run_dir)["status"] == "ok"


def test_rescore_is_read_only_repeatable_and_verifiable(completed_qa_run):
    run_dir = completed_qa_run["run_dir"]

    first = rescore_run(run_dir)
    second = rescore_run(run_dir)

    assert first["model_calls"] == 0
    assert first["units"] == 16
    assert first["report_digest"] == second["report_digest"]
    assert (
        verify_evaluation(
            run_dir, report_dir=first["output_dir"]
        )["status"]
        == "ok"
    )


def test_cli_score_and_verify_exit_zero_and_live_requires_budget(
    completed_qa_run, tmp_path, capsys
):
    from myagent.evaluation.agent_eval import main

    run_dir = completed_qa_run["run_dir"]
    output_dir = tmp_path / "cli-recalc"
    assert (
        main(
            [
                "score",
                "--run-dir",
                str(run_dir),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "verify",
                "--run-dir",
                str(run_dir),
                "--report-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "run",
                "--card",
                "QA-pilot",
                "--dataset",
                "data/agent_eval/pilot-qa-draft-v3.json",
                "--mode",
                "live",
                "--run-id",
                "must-not-run",
            ]
        )
        == 2
    )
    assert "逐卡确认" in capsys.readouterr().out


def _clone(run_dir, tmp_path, name):
    target = tmp_path / name
    shutil.copytree(run_dir, target)
    return target


def _refresh_raw_index(run_dir):
    manifest = read_json(run_dir / "manifest.json")
    manifest["raw_index_sha256"] = _write_raw_index(run_dir)
    _atomic_write(
        run_dir / "manifest.json",
        (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )


def test_verify_rejects_raw_digest_and_attempt_tampering(
    completed_qa_run, tmp_path
):
    source = completed_qa_run["run_dir"]
    raw_changed = _clone(source, tmp_path, "raw-changed")
    session = raw_changed / "raw" / "slot" / "sessions" / "s01.json"
    session.write_text(
        session.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AgentEvaluationError, match="原始文件摘要"):
        verify_evaluation(raw_changed)

    attempt_changed = _clone(source, tmp_path, "attempt-changed")
    session_path = (
        attempt_changed / "raw" / "slot" / "sessions" / "s01.json"
    )
    archive = read_json(session_path)
    archive["turns"][0]["attempts"][0]["action"] = "clarify"
    _atomic_write(
        session_path,
        (
            json.dumps(archive, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    _refresh_raw_index(attempt_changed)
    with pytest.raises(AgentEvaluationError, match="归一化结果"):
        verify_evaluation(attempt_changed)


def test_verify_rejects_rehashed_summary_missing_history_and_duplicates(
    completed_qa_run, tmp_path
):
    source = completed_qa_run["run_dir"]
    summary_changed = _clone(source, tmp_path, "summary-changed")
    summary_path = summary_changed / "reports" / "summary.json"
    summary = read_json(summary_path)
    summary["configs"]["slot"]["strict_task_success"]["numerator"] = 15
    core = {key: value for key, value in summary.items() if key != "report_digest"}
    summary["report_digest"] = canonical_sha256(core)
    _atomic_write(
        summary_path,
        (
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    with pytest.raises(AgentEvaluationError, match="只读复算"):
        verify_evaluation(summary_changed)

    missing_history = _clone(source, tmp_path, "missing-history")
    session_path = (
        missing_history / "raw" / "slot" / "sessions" / "s01.json"
    )
    archive = read_json(session_path)
    archive["turns"][0]["attempts"] = []
    archive["turns"][0]["scoring_attempt_id"] = None
    _atomic_write(
        session_path,
        (
            json.dumps(archive, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    _refresh_raw_index(missing_history)
    plan_path = missing_history / "plan.json"
    plan = read_json(plan_path)
    first = next(
        unit
        for unit in plan["units"]
        if unit["config_id"] == "slot" and unit["round"] == 1
    )
    first["attempts"] = []
    first["selected_attempt_id"] = None
    _atomic_write(
        plan_path,
        (
            json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    with pytest.raises(AgentEvaluationError, match="缺少已计分历史"):
        verify_evaluation(missing_history)

    duplicate_record = _clone(source, tmp_path, "duplicate-record")
    snapshot_path = duplicate_record / "inputs" / "dataset.json"
    snapshot = read_json(snapshot_path)
    snapshot["records"].append(copy.deepcopy(snapshot["records"][0]))
    _atomic_write(
        snapshot_path,
        (
            json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    manifest_path = duplicate_record / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["inputs"]["dataset_content_sha256"] = canonical_sha256(snapshot)
    _atomic_write(
        manifest_path,
        (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    with pytest.raises(AgentEvaluationError, match="重复题号"):
        verify_evaluation(duplicate_record)

    duplicate_plan = _clone(source, tmp_path, "duplicate-plan")
    plan_path = duplicate_plan / "plan.json"
    plan = read_json(plan_path)
    plan["units"][1]["unit_id"] = plan["units"][0]["unit_id"]
    _atomic_write(
        plan_path,
        (
            json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    with pytest.raises(AgentEvaluationError, match="重复配置×单位"):
        verify_evaluation(duplicate_plan)


def test_verify_rejects_cross_configuration_parameters(
    completed_m1_run, tmp_path
):
    clone = _clone(completed_m1_run, tmp_path, "cross-config")
    plan_path = clone / "plan.json"
    plan = read_json(plan_path)
    manifest = read_json(clone / "manifest.json")
    shared = next(
        item for item in manifest["configurations"] if item["id"] == "shared"
    )
    slot_unit = next(
        unit for unit in plan["units"] if unit["config_id"] == "slot"
    )
    slot_unit["agent_config"] = copy.deepcopy(shared["agent_config"])
    _atomic_write(
        plan_path,
        (
            json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8"),
    )
    with pytest.raises(AgentEvaluationError, match="配置与 manifest 不一致"):
        verify_evaluation(clone)


def test_two_interruptions_resume_without_repeating_completed_turns(
    tmp_path,
):
    _InterruptResumeModel.fail_positions = {4, 7}
    _InterruptResumeModel.total_calls = 0
    _InterruptResumeModel.calls_by_run = []
    runs_root = tmp_path / "runs"

    with pytest.raises(KeyboardInterrupt):
        _run_with_fake_identity(
            card="QA-pilot",
            dataset_path="data/agent_eval/pilot-qa-draft-v3.json",
            mode="offline",
            run_id="interrupts",
            runs_root=runs_root,
            models={"slot": lambda: _InterruptResumeModel()},
            retrievers={"slot": _UnusedRetriever()},
        )
    with pytest.raises(KeyboardInterrupt):
        _run_with_fake_identity(
            card="QA-pilot",
            dataset_path="data/agent_eval/pilot-qa-draft-v3.json",
            mode="offline",
            run_id="interrupts",
            resume=True,
            runs_root=runs_root,
            models={"slot": lambda: _InterruptResumeModel()},
            retrievers={"slot": _UnusedRetriever()},
        )
    result = _run_with_fake_identity(
        card="QA-pilot",
        dataset_path="data/agent_eval/pilot-qa-draft-v3.json",
        mode="offline",
        run_id="interrupts",
        resume=True,
        runs_root=runs_root,
        models={"slot": lambda: _InterruptResumeModel()},
        retrievers={"slot": _UnusedRetriever()},
    )

    assert _InterruptResumeModel.calls_by_run == [4, 3, 11]
    assert result["completed"] == 16
    run_dir = Path(result["run_dir"])
    plan = read_json(run_dir / "plan.json")
    attempts = [
        attempt for unit in plan["units"] for attempt in unit["attempts"]
    ]
    assert sum(item["status"] == "cancelled" for item in attempts) == 2
    assert sum(item["status"] == "completed" for item in attempts) == 16
    assert verify_evaluation(run_dir)["status"] == "ok"


def _server(handler_function):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            handler_function(self)

        def log_message(self, format, *args):
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}/v1"


def _envelope(content, *, usage=True):
    payload = {
        "model": "local-stub",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content, ensure_ascii=False),
                }
            }
        ],
    }
    if usage:
        payload["usage"] = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        }
    return payload


def test_real_client_protocol_output_reserve_and_hard_cost_cap(tmp_path):
    state = {"calls": 0, "payloads": []}

    def handler(request):
        body = json.loads(
            request.rfile.read(int(request.headers["Content-Length"]))
        )
        state["calls"] += 1
        state["payloads"].append(body)
        response = _envelope(
            {
                "action": "capability",
                "answer": "仅作协议探针。",
                "claims": [],
                "gaps": [],
            }
        )
        data = json.dumps(response).encode("utf-8")
        request.send_response(200)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    server, thread, base_url = _server(handler)
    try:
        client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="test-secret",
                model="local-stub",
                timeout_seconds=2,
            )
        )
        budget = _RunBudget(
            tmp_path,
            pricing={
                "input_usd_per_million": 100_000,
                "output_usd_per_million": 50_000,
            },
            max_cost_usd=60,
            max_tested_model_calls=3,
        )
        wrapped = _BudgetedModel(
            client,
            budget=budget,
            kind="tested",
            output_token_reserve=1_024,
        )
        first = wrapped.complete_json(
            [{"role": "user", "content": "固定协议探针"}],
            stage="test",
        )
        second = wrapped.complete_json(
            [{"role": "user", "content": "下一次应被费用上限阻断"}],
            stage="test",
        )

        assert first.ok is True
        assert second.ok is False
        assert second.error_kind == "budget_exceeded"
        assert state["calls"] == 1
        assert state["payloads"][0]["max_tokens"] == 1_024
        assert budget.snapshot()["tested_model_calls"] == 1
        assert budget.snapshot()["cost_usd"] > 0
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_unknown_usage_stays_unknown_and_timeout_is_reported():
    def handler(request):
        request.rfile.read(int(request.headers["Content-Length"]))
        time.sleep(0.15)
        response = _envelope(
            {
                "action": "capability",
                "answer": "超时探针。",
                "claims": [],
                "gaps": [],
            },
            usage=False,
        )
        try:
            data = json.dumps(response).encode("utf-8")
            request.send_response(200)
            request.send_header("Content-Type", "application/json")
            request.send_header("Content-Length", str(len(data)))
            request.end_headers()
            request.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    server, thread, base_url = _server(handler)
    try:
        timeout_client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="test-secret",
                model="local-stub",
                timeout_seconds=0.05,
            )
        )
        timed_out = timeout_client.complete_json(
            [{"role": "user", "content": "超时"}],
            stage="timeout",
        )
        assert timed_out.ok is False
        assert timed_out.error_kind == "timeout"

        unknown_client = OpenAICompatibleClient(
            ModelConfig(
                base_url=base_url,
                api_key="test-secret",
                model="local-stub",
                timeout_seconds=1,
            )
        )
        unknown = unknown_client.complete_json(
            [{"role": "user", "content": "未知用量"}],
            stage="unknown",
        )
        assert unknown.ok is True
        assert unknown.usage["available"] is False
        assert unknown.usage["input_tokens"] is None
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_live_mode_protocol_stub_uses_independent_judge_and_separate_usage(
    tmp_path, monkeypatch
):
    state = {"execute": 0, "judge": 0, "payloads": []}

    def handler(request):
        body = json.loads(
            request.rfile.read(int(request.headers["Content-Length"]))
        )
        state["payloads"].append(body)
        system = body["messages"][0]["content"]
        if "独立的论文问答评测裁判" in system:
            state["judge"] += 1
            sample = json.loads(body["messages"][1]["content"])
            points = [
                {
                    "text": point,
                    "kind": kind,
                    "status": "missing",
                    "reason": "协议桩未提供要点覆盖。",
                }
                for kind, field in (
                    ("required", "required_points"),
                    ("optional", "optional_points"),
                )
                for point in sample.get(field, [])
            ]
            paper_answer = "answer" in sample.get("expected_actions", [])
            content = {
                "ready": True,
                "statement_audit_complete": True,
                "points": points,
                "claims": [
                    {
                        "text": sample.get("answer", ""),
                        "status": (
                            "unsupported" if paper_answer else "supported"
                        ),
                        "evidence_chunk_ids": [],
                        "citation_chunk_ids": [],
                        "reason": "本地裁判协议桩。",
                    }
                ],
                "forbidden_conclusions": [
                    {
                        "conclusion": conclusion,
                        "present": False,
                        "reason": "协议桩未发现禁止结论。",
                    }
                    for conclusion in sample.get(
                        "forbidden_conclusions", []
                    )
                ],
                "notes": "仅验证协议格式。",
            }
        else:
            state["execute"] += 1
            content = {
                "action": "capability",
                "answer": "真实模型协议桩固定回答。",
                "claims": [],
                "gaps": [],
            }
        response = _envelope(content)
        data = json.dumps(response).encode("utf-8")
        request.send_response(200)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    server, thread, base_url = _server(handler)
    try:
        monkeypatch.setenv("PAPERHELPER_BASE_URL", base_url)
        monkeypatch.setenv("PAPERHELPER_API_KEY", "test-secret")
        monkeypatch.setenv("PAPERHELPER_MODEL", "local-stub")
        run = _run_with_fake_identity(
            card="QA-pilot",
            dataset_path="data/agent_eval/pilot-qa-draft-v3.json",
            mode="live",
            run_id="live-protocol",
            runs_root=tmp_path / "runs",
            live_approved=True,
            max_cost_usd=1.0,
            input_usd_per_million=1.0,
            output_usd_per_million=2.0,
            retrievers={"slot": _UnusedRetriever()},
        )
        summary = read_json(Path(run["run_dir"]) / "reports" / "summary.json")

        assert run["completed"] == 16
        assert state["execute"] == 16
        assert state["judge"] == 16
        assert summary["mode"] == "live"
        assert summary["configs"]["slot"]["review"]["reviewed"] == 16
        assert summary["configs"]["slot"]["review"]["pending"] == 0
        tested = summary["configs"]["slot"]["usage"]["usage"]
        review = summary["review_usage"]["slot"]["usage"]
        assert tested["input_tokens"] == 1_600
        assert tested["output_tokens"] == 320
        assert review["input_tokens"] == 1_600
        assert review["output_tokens"] == 320
        estimated = summary["configs"]["slot"]["usage"]["estimated_usage"]
        assert estimated["available"] is True
        assert estimated["input_tokens"] > 0
        assert summary["configs"]["slot"]["usage"]["cost_usd"] > 0
        assert summary["review_usage"]["slot"]["cost_usd"] > 0
        manifest = read_json(Path(run["run_dir"]) / "manifest.json")
        assert manifest["budget_execution"]["tested_model_calls"] == 16
        assert manifest["budget_execution"]["cost_usd"] > 0
        assert verify_evaluation(run["run_dir"])["status"] == "ok"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
