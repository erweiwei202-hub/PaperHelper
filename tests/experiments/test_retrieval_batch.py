import json
import subprocess
import sys
from pathlib import Path


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def write_question(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_toy_batch_resources(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    from myagent.bm25 import build_bm25_index
    from myagent.chunk_store import build_chunk_store

    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    metadata = [
        {"paper_id": "toy-a", "title": "Doc A"},
        {"paper_id": "toy-b", "title": "Doc B"},
        {"paper_id": "toy-c", "title": "Doc C"},
    ]
    metadata_path.write_text(
        "\n".join(json.dumps(row) for row in metadata) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (text_dir / "toy-a.txt").write_text(
        "episodic memory buffer and reflection\n",
        encoding="utf-8",
        newline="\n",
    )
    (text_dir / "toy-b.txt").write_text(
        "episodic memory memory spans multiple trials\n",
        encoding="utf-8",
        newline="\n",
    )
    (text_dir / "toy-c.txt").write_text(
        "retrieval token and critique token\n",
        encoding="utf-8",
        newline="\n",
    )
    chunk_config = tmp_path / "chunking.json"
    chunk_config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_1000_200",
                "method": "window",
                "window_size": 1000,
                "overlap": 200,
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    chunks_manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=chunk_config,
        chunks_path=chunks_path,
        manifest_path=chunks_manifest_path,
    )
    bm25_config = tmp_path / "bm25.json"
    bm25_config.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    index_manifest = tmp_path / "index" / "bm25_manifest.json"
    build_bm25_index(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config,
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=bm25_config,
        index_path=index_path,
        manifest_path=index_manifest,
    )
    options = {
        "--config": str(bm25_config),
        "--index": str(index_path),
        "--index-manifest": str(index_manifest),
        "--chunks": str(chunks_path),
        "--chunks-manifest": str(chunks_manifest_path),
        "--chunk-config": str(chunk_config),
        "--metadata": str(metadata_path),
        "--text-dir": str(text_dir),
    }
    return tmp_path, options


def flatten_options(options: dict[str, str]) -> list[str]:
    return [item for pair in options.items() for item in pair]


def test_batch_cli_selects_split_and_range_and_saves_replayable_results(
    tmp_path: Path,
) -> None:
    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    write_question(
        questions_dir / "dev" / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "episodic memory",
            "question": "不应被送入检索的原始问题",
            "annotation": {"version": 1},
        },
    )
    write_question(
        questions_dir / "dev" / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "standalone_query": "retrieval token",
            "annotation": {"version": 2},
        },
    )
    write_question(
        questions_dir / "dev" / "DEV-003.json",
        {
            "id": "DEV-003",
            "split": "dev",
            "standalone_query": "memory",
            "annotation": {"version": 1},
        },
    )
    write_question(
        questions_dir / "val" / "VAL-001.json",
        {
            "id": "VAL-001",
            "split": "val",
            "standalone_query": "memory",
            "annotation": {"version": 1},
        },
    )
    output_dir = resources / "runs"

    result = run_cli(
        "retrieve-batch",
        "--method",
        "bm25",
        "--questions-dir",
        str(questions_dir),
        "--split",
        "dev",
        "--from-id",
        "DEV-001",
        "--to-id",
        "DEV-002",
        "--output-dir",
        str(output_dir),
        *flatten_options(options),
    )

    assert result.returncode == 0, result.stderr
    assert "计划 2 题" in result.stdout
    assert "完成 2" in result.stdout
    run_directories = [path for path in output_dir.iterdir() if path.is_dir()]
    assert len(run_directories) == 1
    run_dir = run_directories[0]
    summary = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["planned_question_ids"] == ["DEV-001", "DEV-002"]
    assert summary["selection"]["split"] == "dev"
    assert summary["selection"]["from_id"] == "DEV-001"
    assert summary["selection"]["to_id"] == "DEV-002"
    assert summary["completed"] == 2
    assert summary["empty"] == 0
    assert summary["failed"] == 0
    assert summary["pending"] == 0

    first = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    assert first["question_id"] == "DEV-001"
    assert first["query"] == "episodic memory"
    assert first["query_source"] == "standalone_query"
    assert first["status"] == "completed"
    assert first["question_version"] == 1
    assert first["question_source_path"].endswith(
        str(Path("dev") / "DEV-001.json")
    )
    assert first["candidate_depth"] == 20
    assert len(first["candidates"]) == 2
    assert len(first["direct_top5"]) == 2
    assert first["direct_top5"] == first["candidates"][:5]
    assert first["run_version"] == summary["run_version"]
    assert first["index_version"]["fingerprint_sha256"]
    assert first["corpus_version"]["fingerprint_sha256"]
    assert first["elapsed_ms"] >= 0
    for candidate in first["candidates"]:
        assert candidate["chunk_id"]
        assert candidate["paper_id"] in {"toy-a", "toy-b", "toy-c"}
        assert candidate["line_start"] <= candidate["line_end"]
        assert candidate["source_path"].endswith(".txt")
        assert candidate["snippet"]

    assert not (run_dir / "questions" / "DEV-003.json").exists()
    assert not (run_dir / "questions" / "VAL-001.json").exists()


def test_batch_matches_single_query_and_keeps_successful_empty_distinct(
    tmp_path: Path,
) -> None:
    from myagent.bm25 import search_bm25

    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "memory",
        },
    )
    write_question(
        questions_dir / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "standalone_query": "zz_no_matching_term",
        },
    )
    output_dir = resources / "runs"

    result = run_cli(
        "retrieve-batch",
        "--method",
        "bm25",
        "--questions-dir",
        str(questions_dir),
        "--split",
        "dev",
        "--output-dir",
        str(output_dir),
        *flatten_options(options),
    )

    assert result.returncode == 0, result.stderr
    run_dir = next(path for path in output_dir.iterdir() if path.is_dir())
    summary = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["completed"] == 1
    assert summary["empty"] == 1
    assert summary["failed"] == 0

    first = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    single = search_bm25(
        "memory",
        limit=20,
        config_path=Path(options["--config"]),
        index_path=Path(options["--index"]),
        manifest_path=Path(options["--index-manifest"]),
        chunks_path=Path(options["--chunks"]),
        chunks_manifest_path=Path(options["--chunks-manifest"]),
        chunk_config_path=Path(options["--chunk-config"]),
        metadata_path=Path(options["--metadata"]),
        text_dir=Path(options["--text-dir"]),
    )
    assert [row["chunk_id"] for row in first["candidates"]] == [
        row["chunk_id"] for row in single["hits"]
    ]
    assert [row["score"] for row in first["candidates"]] == [
        row["score"] for row in single["hits"]
    ]

    empty = json.loads(
        (run_dir / "questions" / "DEV-002.json").read_text(encoding="utf-8")
    )
    assert empty["status"] == "completed_empty"
    assert empty["candidates"] == []
    assert empty["direct_top5"] == []
    assert empty["error_type"] is None


def test_batch_resume_only_fills_missing_question_result(
    tmp_path: Path,
) -> None:
    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    for number, query in ((1, "memory"), (2, "retrieval token")):
        write_question(
            questions_dir / f"DEV-{number:03d}.json",
            {
                "id": f"DEV-{number:03d}",
                "split": "dev",
                "standalone_query": query,
            },
        )
    output_dir = resources / "runs"
    command = (
        "retrieve-batch",
        "--method",
        "bm25",
        "--questions-dir",
        str(questions_dir),
        "--split",
        "dev",
        "--output-dir",
        str(output_dir),
        *flatten_options(options),
    )
    first = run_cli(*command)
    assert first.returncode == 0, first.stderr
    run_dir = next(path for path in output_dir.iterdir() if path.is_dir())
    first_result_path = run_dir / "questions" / "DEV-001.json"
    second_result_path = run_dir / "questions" / "DEV-002.json"
    first_before = first_result_path.read_bytes()
    second_result_path.unlink()

    second = run_cli(*command)

    assert second.returncode == 0, second.stderr
    assert "本次处理 1，复用 1" in second.stdout
    assert first_result_path.read_bytes() == first_before
    summary = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["processed_this_run"] == 1
    assert summary["reused_this_run"] == 1
    assert summary["completed"] == 2
    assert summary["pending"] == 0


def test_batch_retries_failed_question_in_same_run(
    tmp_path: Path, monkeypatch
) -> None:
    import myagent.retrieval_batch as batch

    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "memory",
        },
    )
    output_dir = resources / "runs"
    batch_options = {
        "questions_dir": questions_dir,
        "split": "dev",
        "output_dir": output_dir,
        "config_path": Path(options["--config"]),
        "index_path": Path(options["--index"]),
        "manifest_path": Path(options["--index-manifest"]),
        "chunks_path": Path(options["--chunks"]),
        "chunks_manifest_path": Path(options["--chunks-manifest"]),
        "chunk_config_path": Path(options["--chunk-config"]),
        "metadata_path": Path(options["--metadata"]),
        "text_dir": Path(options["--text-dir"]),
    }
    original_search = batch.search_bm25

    def fail_once(*args, **kwargs):
        raise RuntimeError("故意注入的一次执行失败")

    monkeypatch.setattr(batch, "search_bm25", fail_once)
    failed = batch.run_bm25_batch(**batch_options)
    assert failed["failed"] == 1
    assert failed["completed"] == 0
    assert failed["status"] == "incomplete"
    failed_result = json.loads(
        (Path(failed["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed_result["status"] == "failed"
    assert failed_result["error_type"] == "execution_error"
    assert failed_result["attempt"] == 1

    monkeypatch.setattr(batch, "search_bm25", original_search)
    retried = batch.run_bm25_batch(**batch_options)
    assert retried["run_id"] == failed["run_id"]
    assert retried["failed"] == 0
    assert retried["completed"] == 1
    assert retried["processed_this_run"] == 1
    assert retried["status"] == "complete"
    retried_result = json.loads(
        (Path(retried["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert retried_result["status"] == "completed"
    assert retried_result["attempt"] == 2
    attempts = [
        json.loads(line)
        for line in (Path(retried["run_dir"]) / "attempts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["status"] for row in attempts] == ["failed", "completed"]


def test_batch_distinguishes_execution_failure_and_stale_index(
    tmp_path: Path,
) -> None:
    resources, options = build_toy_batch_resources(tmp_path)
    questions_dir = resources / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "memory",
        },
    )
    write_question(
        questions_dir / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "standalone_query": "???",
        },
    )
    output_dir = resources / "runs"
    command = (
        "retrieve-batch",
        "--method",
        "bm25",
        "--questions-dir",
        str(questions_dir),
        "--split",
        "dev",
        "--output-dir",
        str(output_dir),
        *flatten_options(options),
    )

    mixed = run_cli(*command)

    assert mixed.returncode == 1
    assert "失败 1" in mixed.stdout
    mixed_run_dir = next(path for path in output_dir.iterdir() if path.is_dir())
    mixed_summary = json.loads(
        (mixed_run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert mixed_summary["completed"] == 1
    assert mixed_summary["failed"] == 1
    assert mixed_summary["status"] == "incomplete"
    failed = json.loads(
        (mixed_run_dir / "questions" / "DEV-002.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed["status"] == "failed"
    assert failed["error_type"] == "execution_error"
    assert "检索词不能为空" in failed["error"]

    bm25_config = Path(options["--config"])
    config_payload = json.loads(bm25_config.read_text(encoding="utf-8"))
    config_payload["default_top_k"] = 6
    bm25_config.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_question(
        questions_dir / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "standalone_query": "retrieval token",
        },
    )

    stale = run_cli(*command)

    assert stale.returncode == 1
    assert "失败 2" in stale.stdout
    stale_run_dir = next(
        path
        for path in output_dir.iterdir()
        if path.is_dir() and path != mixed_run_dir
    )
    stale_summary = json.loads(
        (stale_run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert stale_summary["completed"] == 0
    assert stale_summary["failed"] == 2
    for question_id in ("DEV-001", "DEV-002"):
        result = json.loads(
            (
                stale_run_dir / "questions" / f"{question_id}.json"
            ).read_text(encoding="utf-8")
        )
        assert result["status"] == "failed"
        assert result["error_type"] == "stale_index"
