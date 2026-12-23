import json
from pathlib import Path


def write_question(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


class StubRewriter:
    identity = {
        "provider": "openai_compatible",
        "model": "stub-rewriter",
        "revision": "test-v1",
        "temperature": 0.0,
        "max_tokens": 128,
    }

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]):
        from myagent.query_rewrite import RewriteModelResult

        self.calls.append(messages)
        return RewriteModelResult(
            ok=True,
            raw_output='{"query":"How does Self-RAG judge relevance and support?"}',
            model="stub-rewriter",
            usage={
                "available": True,
                "input_tokens": 20,
                "output_tokens": 12,
                "total_tokens": 32,
            },
            elapsed_ms=12.5,
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "未配置单价",
            },
        )


def test_rewrite_batch_isolates_visible_input_and_reuses_snapshot(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import run_rewrite_batch

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "dev" / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "Self-RAG 怎样判断材料是否有用和有依据？",
            "standalone_query": "不得送入 P2 的已消解查询",
            "paper_ids": ["selfrag"],
            "paper_hint": "explicit",
            "facets": {"F1": "私有要点"},
            "evidence": [{"quote": "私有原文"}],
            "annotation": {"version": 3},
        },
    )
    rewriter = StubRewriter()
    output_dir = tmp_path / "runs"

    first = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=output_dir,
        rewriter=rewriter,
    )

    assert first["planned"] == 1
    assert first["completed"] == 1
    assert first["failed"] == 0
    assert first["processed_this_run"] == 1
    assert first["reused_this_run"] == 0
    assert len(rewriter.calls) == 1
    messages = rewriter.calls[0]
    visible_text = "\n".join(message["content"] for message in messages)
    assert "Self-RAG 怎样判断材料是否有用和有依据？" in visible_text
    for hidden in (
        "不得送入 P2 的已消解查询",
        "selfrag",
        "explicit",
        "私有要点",
        "私有原文",
    ):
        assert hidden not in visible_text

    run_dir = Path(first["run_dir"])
    snapshot = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    assert snapshot["status"] == "completed"
    assert snapshot["protocol"] == "P2"
    assert snapshot["question_version"] == 3
    assert snapshot["visible_input"] == {
        "question": "Self-RAG 怎样判断材料是否有用和有依据？",
        "history": [],
    }
    assert snapshot["query"] == (
        "How does Self-RAG judge relevance and support?"
    )
    assert snapshot["raw_output"] == (
        '{"query":"How does Self-RAG judge relevance and support?"}'
    )
    assert snapshot["model"] == "stub-rewriter"
    assert snapshot["prompt_version"]
    assert snapshot["prompt_sha256"]
    assert snapshot["visible_input_sha256"]
    assert snapshot["usage"]["total_tokens"] == 32
    assert snapshot["cost"]["available"] is False
    assert snapshot["elapsed_ms"] >= 0

    second = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=output_dir,
        rewriter=rewriter,
    )

    assert second["run_id"] == first["run_id"]
    assert len(rewriter.calls) == 1
    assert second["processed_this_run"] == 0
    assert second["reused_this_run"] == 1


class FailFirstQuestionRewriter(StubRewriter):
    def __init__(self, failing_question: str) -> None:
        super().__init__()
        self.failing_question = failing_question
        self.should_fail = True

    def complete(self, messages: list[dict[str, str]]):
        from myagent.query_rewrite import RewriteModelResult

        self.calls.append(messages)
        if (
            self.should_fail
            and self.failing_question in messages[-1]["content"]
        ):
            return RewriteModelResult(
                ok=False,
                raw_output=None,
                model="stub-rewriter",
                usage={
                    "available": False,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                },
                elapsed_ms=3.0,
                cost={
                    "available": False,
                    "amount": None,
                    "currency": "USD",
                    "reason": "未产生用量",
                },
                status_code=429,
                error_kind="rate_limit",
                error="服务限流",
            )
        return super().complete(messages)


def test_rewrite_failure_is_isolated_and_retry_counts_each_question_once(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import run_rewrite_batch

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "第一题会发生改写失败",
        },
    )
    write_question(
        questions_dir / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "question": "第二题应正常完成",
        },
    )
    rewriter = FailFirstQuestionRewriter("第一题")
    output_dir = tmp_path / "runs"

    failed = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=output_dir,
        rewriter=rewriter,
    )

    assert failed["completed"] == 1
    assert failed["failed"] == 1
    assert failed["status"] == "incomplete"
    run_dir = Path(failed["run_dir"])
    first = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    second = json.loads(
        (run_dir / "questions" / "DEV-002.json").read_text(encoding="utf-8")
    )
    assert first["status"] == "failed"
    assert first["error_kind"] == "rate_limit"
    assert first["query"] is None
    assert second["status"] == "completed"

    rewriter.should_fail = False
    recovered = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=output_dir,
        rewriter=rewriter,
    )

    assert recovered["run_id"] == failed["run_id"]
    assert recovered["completed"] == 2
    assert recovered["failed"] == 0
    assert recovered["status"] == "complete"
    assert recovered["processed_this_run"] == 1
    assert recovered["reused_this_run"] == 1
    retried = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    assert retried["status"] == "completed"
    assert retried["attempt"] == 2
    attempts = [
        json.loads(line)
        for line in (run_dir / "attempts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    first_attempts = [
        row for row in attempts if row["question_id"] == "DEV-001"
    ]
    assert [row["status"] for row in first_attempts] == [
        "failed",
        "completed",
    ]


class MappingRewriter(StubRewriter):
    def __init__(
        self,
        queries: dict[str, str],
        failing_questions: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.queries = queries
        self.failing_questions = failing_questions or set()

    def complete(self, messages: list[dict[str, str]]):
        from myagent.query_rewrite import RewriteModelResult

        self.calls.append(messages)
        visible = json.loads(messages[-1]["content"])
        question = visible["question"]
        if question in self.failing_questions:
            return RewriteModelResult(
                ok=False,
                raw_output=None,
                model="stub-rewriter",
                usage={
                    "available": False,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                },
                elapsed_ms=1.0,
                cost={
                    "available": False,
                    "amount": None,
                    "currency": "USD",
                    "reason": "未产生用量",
                },
                error_kind="model_error",
                error="注入失败",
            )
        query = self.queries[question]
        return RewriteModelResult(
            ok=True,
            raw_output=json.dumps({"query": query}, ensure_ascii=False),
            model="stub-rewriter",
            usage={
                "available": True,
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
            elapsed_ms=2.0,
            cost={
                "available": False,
                "amount": None,
                "currency": "USD",
                "reason": "未配置单价",
            },
        )


def test_p2_bm25_uses_snapshots_and_missing_rewrite_only_fails_p2_task(
    tmp_path: Path,
) -> None:
    from tests.experiments.test_retrieval_batch import (
        build_toy_batch_resources,
        flatten_options,
        run_cli,
    )
    from myagent.query_rewrite import run_rewrite_batch
    from myagent.retrieval_batch import run_bm25_batch

    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "原问一",
            "standalone_query": "retrieval token",
        },
    )
    write_question(
        questions_dir / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "question": "原问二",
            "standalone_query": "retrieval token",
        },
    )
    common = {
        "questions_dir": questions_dir,
        "split": "dev",
        "output_dir": resources / "runs",
        "config_path": Path(options["--config"]),
        "index_path": Path(options["--index"]),
        "manifest_path": Path(options["--index-manifest"]),
        "chunks_path": Path(options["--chunks"]),
        "chunks_manifest_path": Path(options["--chunks-manifest"]),
        "chunk_config_path": Path(options["--chunk-config"]),
        "metadata_path": Path(options["--metadata"]),
        "text_dir": Path(options["--text-dir"]),
    }
    p1 = run_bm25_batch(**common)
    rewriter = MappingRewriter(
        {"原问一": "episodic memory", "原问二": "memory"},
        failing_questions={"原问二"},
    )
    rewrites = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=resources / "rewrites",
        rewriter=rewriter,
    )

    p2 = run_bm25_batch(
        **common,
        protocol="P2",
        rewrite_run_dir=Path(rewrites["run_dir"]),
    )

    assert p1["run_id"].startswith("p1-bm25-")
    assert p1["completed"] == 2
    assert p2["run_id"].startswith("p2-bm25-")
    assert p2["protocol"] == "P2"
    assert p2["completed"] == 1
    assert p2["failed"] == 1
    assert p2["status"] == "incomplete"
    p2_run_dir = Path(p2["run_dir"])
    first = json.loads(
        (p2_run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    second = json.loads(
        (p2_run_dir / "questions" / "DEV-002.json").read_text(encoding="utf-8")
    )
    assert first["query"] == "episodic memory"
    assert first["query_source"] == "auto_rewrite"
    assert first["rewrite_snapshot"]["question_id"] == "DEV-001"
    assert second["status"] == "failed"
    assert second["error_type"] == "rewrite_unavailable"
    assert second["candidates"] == []
    p1_first = json.loads(
        (
            Path(p1["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert p1_first["query"] == "retrieval token"
    assert p1_first["query_source"] == "standalone_query"

    rewriter.failing_questions.clear()
    recovered_rewrites = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=resources / "rewrites",
        rewriter=rewriter,
    )
    assert recovered_rewrites["completed"] == 2
    recovered_p2 = run_bm25_batch(
        **common,
        protocol="P2",
        rewrite_run_dir=Path(recovered_rewrites["run_dir"]),
    )
    assert recovered_p2["run_id"] == p2["run_id"]
    assert recovered_p2["completed"] == 2
    assert recovered_p2["failed"] == 0
    assert recovered_p2["processed_this_run"] == 1
    assert recovered_p2["reused_this_run"] == 1
    cli_result = run_cli(
        "retrieve-batch",
        "--method",
        "bm25",
        "--protocol",
        "p2",
        "--questions-dir",
        str(questions_dir),
        "--split",
        "dev",
        "--rewrite-run-dir",
        str(recovered_rewrites["run_dir"]),
        "--output-dir",
        str(common["output_dir"]),
        *flatten_options(options),
    )
    assert cli_result.returncode == 0, cli_result.stderr
    assert "复用 2" in cli_result.stdout


def test_compare_rewrite_runs_reports_ranking_changes_and_surface_losses(
    tmp_path: Path,
) -> None:
    from tests.experiments.test_retrieval_batch import (
        build_toy_batch_resources,
        run_cli,
    )
    from myagent.query_rewrite import (
        compare_rewrite_runs,
        run_rewrite_batch,
    )
    from myagent.retrieval_batch import run_bm25_batch

    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    original_question = (
        "AnyTool 最多调用 10 次 API，预算 200,000 tokens 吗？"
    )
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": original_question,
            "standalone_query": "retrieval token",
        },
    )
    common = {
        "questions_dir": questions_dir,
        "split": "dev",
        "output_dir": resources / "runs",
        "config_path": Path(options["--config"]),
        "index_path": Path(options["--index"]),
        "manifest_path": Path(options["--index-manifest"]),
        "chunks_path": Path(options["--chunks"]),
        "chunks_manifest_path": Path(options["--chunks-manifest"]),
        "chunk_config_path": Path(options["--chunk-config"]),
        "metadata_path": Path(options["--metadata"]),
        "text_dir": Path(options["--text-dir"]),
    }
    p1 = run_bm25_batch(**common)
    rewriter = MappingRewriter(
        {original_question: "How many API calls can AnyTool make?"}
    )
    rewrites = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=resources / "rewrites",
        rewriter=rewriter,
    )
    p2 = run_bm25_batch(
        **common,
        protocol="P2",
        rewrite_run_dir=Path(rewrites["run_dir"]),
    )

    report = compare_rewrite_runs(
        Path(p1["run_dir"]),
        Path(p2["run_dir"]),
    )

    assert report["protocols"] == {"p1": "P1", "p2": "P2"}
    assert report["retrieval_config_compatible"] is True
    assert report["planned"] == 1
    assert report["paired_valid"] == 1
    assert report["unpaired"] == []
    item = report["questions"][0]
    assert item["question_id"] == "DEV-001"
    assert item["original_question"] == original_question
    assert item["p1_query"] == "retrieval token"
    assert item["p2_query"] == "How many API calls can AnyTool make?"
    assert item["p1"]["top5_chunk_ids"]
    assert item["p2"]["top5_chunk_ids"] == []
    assert item["ranking"]["top5_removed"] == item["p1"]["top5_chunk_ids"]
    assert item["ranking"]["top5_added"] == []
    checks = item["surface_checks"]
    assert checks["numeric_missing"] == ["10", "200,000"]
    assert checks["ascii_entity_missing"] == []
    assert checks["source_pronouns"] == []
    assert checks["constraint_warning"] is True
    assert "numeric_missing" in checks["warnings"]
    assert "constraint_missing_signal" in checks["warnings"]
    assert checks["semantic_review_required"] is True
    assert item["raw_output"] == json.dumps(
        {"query": "How many API calls can AnyTool make?"},
        ensure_ascii=False,
    )
    output_path = resources / "comparison.json"
    cli_result = run_cli(
        "compare-rewrites",
        "--p1-run",
        str(p1["run_dir"]),
        "--p2-run",
        str(p2["run_dir"]),
        "--output",
        str(output_path),
    )
    assert cli_result.returncode == 0, cli_result.stderr
    assert "冻结检索配置一致" in cli_result.stdout
    assert json.loads(output_path.read_text(encoding="utf-8"))[
        "paired_valid"
    ] == 1


def test_openai_compatible_rewriter_records_usage_cost_and_sanitizes_error(
    monkeypatch,
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from myagent.query_rewrite import (
        ModelConfig,
        OpenAICompatibleRewriter,
    )

    received: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            if body["messages"][-1]["content"].endswith('"failure"}'):
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"bad key secret-key-123")
                return
            response = {
                "model": "served-rewriter-v2",
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"query":"How does Self-RAG judge evidence?"}'
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            }
            encoded = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = ModelConfig(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="secret-key-123",
            model="configured-rewriter",
            timeout_seconds=5.0,
        )
        rewriter = OpenAICompatibleRewriter(
            config,
            max_tokens=128,
            input_usd_per_million=1.0,
            output_usd_per_million=2.0,
        )

        result = rewriter.complete(
            [
                {"role": "system", "content": "rewrite"},
                {"role": "user", "content": '{"question":"正常"}'},
            ]
        )
        failure = rewriter.complete(
            [
                {"role": "system", "content": "rewrite"},
                {"role": "user", "content": '{"question":"failure"}'},
            ]
        )
    finally:
        server.shutdown()
        server.server_close()

    assert result.ok is True
    assert result.raw_output == (
        '{"query":"How does Self-RAG judge evidence?"}'
    )
    assert result.model == "served-rewriter-v2"
    assert result.usage == {
        "available": True,
        "input_tokens": 20,
        "output_tokens": 10,
        "total_tokens": 30,
    }
    assert result.cost["available"] is True
    assert result.cost["currency"] == "USD"
    assert abs(result.cost["amount"] - 0.00004) < 1e-12
    assert received[0]["path"] == "/v1/chat/completions"
    assert received[0]["authorization"] == "Bearer secret-key-123"
    assert received[0]["body"]["temperature"] == 0
    assert received[0]["body"]["max_tokens"] == 128
    assert failure.ok is False
    assert failure.error_kind == "http_error"
    assert failure.status_code == 401
    assert "secret-key-123" not in (failure.error or "")
    assert "[已脱敏]" in (failure.error or "")


def test_rewrite_batch_cli_reads_model_config_and_saves_snapshot(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            response = {
                "model": "served-rewriter-v2",
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"query":"How does Self-RAG judge evidence?"}'
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            }
            encoded = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "Self-RAG 怎样判断材料是否有用？",
            "standalone_query": "不得使用的独立查询",
        },
    )
    output_dir = tmp_path / "rewrites"
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    environment = dict(os.environ)
    for name in (
        "PAPERHELPER_BASE_URL",
        "PAPERHELPER_API_KEY",
        "PAPERHELPER_MODEL",
        "PAPERHELPER_MODEL_REVISION",
        "PAPERHELPER_TIMEOUT_SECONDS",
        "PAPERHELPER_INPUT_USD_PER_MILLION",
        "PAPERHELPER_OUTPUT_USD_PER_MILLION",
    ):
        environment.pop(name, None)
    environment.update(
        {
            "PAPERHELPER_BASE_URL": (
                f"http://127.0.0.1:{server.server_port}/v1"
            ),
            "PAPERHELPER_API_KEY": "secret-key-123",
            "PAPERHELPER_MODEL": "configured-rewriter",
            "PAPERHELPER_MODEL_REVISION": "rev-test",
            "PAPERHELPER_INPUT_USD_PER_MILLION": "1",
            "PAPERHELPER_OUTPUT_USD_PER_MILLION": "2",
        }
    )
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "myagent",
                "rewrite-batch",
                "--questions-dir",
                str(questions_dir),
                "--split",
                "dev",
                "--output-dir",
                str(output_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert completed.returncode == 0, completed.stderr
    assert "P2 改写批次" in completed.stdout
    run_dir = next(path for path in output_dir.iterdir() if path.is_dir())
    snapshot = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    assert snapshot["query"] == "How does Self-RAG judge evidence?"
    assert snapshot["model"] == "configured-rewriter"
    assert snapshot["model_identity"]["revision"] == "rev-test"
    assert snapshot["cost"]["available"] is True


def test_rewrite_batch_cli_reports_missing_model_configuration(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    import sys

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "原问",
        },
    )
    environment = dict(os.environ)
    for name in list(environment):
        if name.startswith("PAPERHELPER_"):
            environment.pop(name)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "myagent",
            "rewrite-batch",
            "--questions-dir",
            str(questions_dir),
            "--split",
            "dev",
            "--output-dir",
            str(tmp_path / "rewrites"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=False,
    )

    assert completed.returncode != 0
    assert "PAPERHELPER_BASE_URL" in completed.stderr
    assert "PAPERHELPER_API_KEY" in completed.stderr


def test_invalid_model_output_is_failed_but_raw_output_is_preserved(
    tmp_path: Path,
) -> None:
    from myagent.query_rewrite import (
        RewriteModelResult,
        run_rewrite_batch,
    )

    class InvalidOutputRewriter(StubRewriter):
        def complete(self, messages: list[dict[str, str]]):
            self.calls.append(messages)
            return RewriteModelResult(
                ok=True,
                raw_output="先解释再回答，不是 JSON",
                model="stub-rewriter",
                usage={
                    "available": True,
                    "input_tokens": 4,
                    "output_tokens": 6,
                    "total_tokens": 10,
                },
                elapsed_ms=1.0,
                cost={
                    "available": False,
                    "amount": None,
                    "currency": "USD",
                    "reason": "未配置单价",
                },
            )

    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "question": "原问",
        },
    )
    result = run_rewrite_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=tmp_path / "rewrites",
        rewriter=InvalidOutputRewriter(),
    )

    assert result["completed"] == 0
    assert result["failed"] == 1
    snapshot = json.loads(
        (
            Path(result["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert snapshot["status"] == "failed"
    assert snapshot["error_kind"] == "invalid_output"
    assert snapshot["raw_output"] == "先解释再回答，不是 JSON"
    assert snapshot["query"] is None
