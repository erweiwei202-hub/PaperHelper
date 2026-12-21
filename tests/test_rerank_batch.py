import hashlib
import json
import shutil
from pathlib import Path

from myagent.rerank_batch import compare_rerank_cache, run_rerank_batch


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class FakeReranker:
    identity = {
        "model": "BAAI/bge-reranker-v2-m3",
        "precision": "fixture",
        "batch_size": 4,
    }
    cache_identity = identity

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[list[str]] = []

    def score_pairs(self, pairs: list[dict]) -> dict:
        self.calls.append([pair["chunk_id"] for pair in pairs])
        return {
            "scores": [self.scores[pair["chunk_id"]] for pair in pairs],
            "token_records": [
                {
                    "query_tokens": 4,
                    "document_tokens": 8,
                    "original_tokens": 16,
                    "input_tokens": 16,
                    "truncated_tokens": 0,
                    "truncated_side": None,
                }
                for pair in pairs
            ],
            "batch_size": 4,
            "actual_max_length": 16,
            "truncated_count": 0,
        }


def _candidate(rank: int, chunk_id: str) -> dict:
    text = f"Evidence body for {chunk_id}."
    return {
        "rank": rank,
        "chunk_id": chunk_id,
        "paper_id": "paper-a",
        "title": "Paper A",
        "section": "Results",
        "line_start": rank,
        "line_end": rank + 1,
        "char_start": rank * 10,
        "char_end": rank * 10 + len(text),
        "text_sha256": _sha256(text),
        "text_chars": len(text),
        "source_path": "paper.txt",
        "snippet": text,
        "text": text,
        "score": 1.0 / rank,
    }


def _write_source_run(root: Path) -> Path:
    run_dir = root / "source"
    candidates = [
        _candidate(rank, f"c{rank}")
        for rank in range(1, 7)
    ]
    completed = {
        "schema_version": 1,
        "run_id": "p1-bm25-source",
        "run_version": "source-version",
        "protocol": "P1",
        "method": "bm25",
        "question_id": "DEV-001",
        "split": "dev",
        "question_version": 1,
        "query": "真实中文查询",
        "query_source": "standalone_query",
        "candidate_depth": 20,
        "final_depth": 5,
        "status": "completed",
        "error_type": None,
        "error": None,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "direct_top5": candidates[:5],
        "elapsed_ms": 12.0,
        "timings_ms": {"bm25_search_ms": 10.0},
    }
    empty = {
        **completed,
        "question_id": "DEV-002",
        "query": "没有命中的查询",
        "status": "completed_empty",
        "candidate_count": 0,
        "candidates": [],
        "direct_top5": [],
    }
    failed = {
        **completed,
        "question_id": "DEV-003",
        "query": "源检索失败",
        "status": "failed",
        "error_type": "execution_error",
        "error": "source failed",
        "candidate_count": 0,
        "candidates": [],
        "direct_top5": [],
    }
    for payload in (completed, empty, failed):
        _write_json(
            run_dir / "questions" / f"{payload['question_id']}.json",
            payload,
        )
    _write_json(
        run_dir / "summary.json",
        {
            "schema_version": 1,
            "run_id": "p1-bm25-source",
            "run_version": "source-version",
            "protocol": "P1",
            "method": "bm25",
            "question_set_sha256": "question-set",
            "selection": {
                "split": "dev",
                "from_id": "DEV-001",
                "to_id": "DEV-003",
                "protocol": "P1",
            },
            "planned": 3,
            "completed": 1,
            "empty": 1,
            "failed": 1,
            "pending": 0,
            "questions": [
                {
                    "question_id": payload["question_id"],
                    "status": payload["status"],
                    "error_type": payload["error_type"],
                    "result_path": str(
                        Path("questions") / f"{payload['question_id']}.json"
                    ),
                }
                for payload in (completed, empty, failed)
            ],
        },
    )
    return run_dir


def test_rerank_batch_preserves_candidates_and_uses_stable_order(tmp_path):
    source = _write_source_run(tmp_path)
    reranker = FakeReranker(
        {
            "c1": 0.7,
            "c2": 1.0,
            "c3": 0.7,
            "c4": 0.2,
            "c5": 0.6,
            "c6": 0.1,
        }
    )

    summary = run_rerank_batch(
        source_run_dir=source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=tmp_path / "cache",
        cache_mode="disabled",
        reranker=reranker,
    )

    assert summary["method"] == "bm25_rerank"
    assert summary["rerank_enabled"] is True
    assert summary["planned"] == 3
    assert summary["completed"] == 1
    assert summary["empty"] == 1
    assert summary["failed"] == 1
    assert reranker.calls == [["c1", "c2", "c3", "c4", "c5", "c6"]]

    result = json.loads(
        (Path(summary["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert [item["chunk_id"] for item in result["candidates"]] == [
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
    ]
    assert [item["chunk_id"] for item in result["direct_top5"]] == [
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
    ]
    assert [item["chunk_id"] for item in result["reranked_top5"]] == [
        "c2",
        "c1",
        "c3",
        "c5",
        "c4",
    ]
    assert [item["reranked_rank"] for item in result["reranked_candidates"]] == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert result["rerank"]["candidate_set_preserved"] is True
    assert result["rerank"]["requested_pairs"] == 6
    assert result["rerank"]["scored_pairs"] == 6
    assert result["rerank"]["cache_hits"] == 0
    assert result["rerank"]["cache_condition"] == "disabled"

    empty_result = json.loads(
        (Path(summary["run_dir"]) / "questions" / "DEV-002.json").read_text(
            encoding="utf-8"
        )
    )
    failed_result = json.loads(
        (Path(summary["run_dir"]) / "questions" / "DEV-003.json").read_text(
            encoding="utf-8"
        )
    )
    assert empty_result["status"] == "completed_empty"
    assert empty_result["reranked_candidates"] == []
    assert failed_result["status"] == "failed"
    assert failed_result["error"] == "source failed"


def _clone_source_with_method(
    source: Path, destination: Path, method: str
) -> Path:
    shutil.copytree(source, destination)
    summary_path = destination / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["method"] = method
    summary["run_id"] = f"p1-{method}-source"
    summary["run_version"] = f"{method}-source-version"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for path in (destination / "questions").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["method"] = method
        payload["run_id"] = summary["run_id"]
        payload["run_version"] = summary["run_version"]
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return destination


def test_rerank_cache_reuses_pairs_across_recall_paths(tmp_path):
    bm25_source = _write_source_run(tmp_path)
    dense_source = _clone_source_with_method(
        bm25_source, tmp_path / "dense-source", "dense"
    )
    reranker = FakeReranker(
        {
            "c1": 0.7,
            "c2": 1.0,
            "c3": 0.7,
            "c4": 0.2,
            "c5": 0.6,
            "c6": 0.1,
        }
    )
    cache_dir = tmp_path / "cache"

    first = run_rerank_batch(
        source_run_dir=bm25_source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=cache_dir,
        cache_mode="fill",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    second = run_rerank_batch(
        source_run_dir=dense_source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=cache_dir,
        cache_mode="fill",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )

    assert len(reranker.calls) == 1
    first_result = json.loads(
        (Path(first["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    second_result = json.loads(
        (Path(second["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert first_result["rerank"]["cache_condition"] == "cold_fill"
    assert first_result["rerank"]["scored_pairs"] == 6
    assert second_result["rerank"]["cache_condition"] == "warm_hit"
    assert second_result["rerank"]["scored_pairs"] == 0
    assert second_result["rerank"]["cache_hits"] == 6
    assert [
        item["chunk_id"] for item in first_result["reranked_top5"]
    ] == [item["chunk_id"] for item in second_result["reranked_top5"]]

    rerun = run_rerank_batch(
        source_run_dir=bm25_source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=cache_dir,
        cache_mode="fill",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    assert rerun["reused_this_run"] == 1
    assert len(reranker.calls) == 1


def test_rerank_run_identity_ignores_source_summary_run_counters(
    tmp_path: Path,
):
    source = _write_source_run(tmp_path)
    reranker = FakeReranker(
        {
            "c1": 0.7,
            "c2": 1.0,
            "c3": 0.7,
            "c4": 0.2,
            "c5": 0.6,
            "c6": 0.1,
        }
    )
    options = {
        "source_run_dir": source,
        "output_dir": tmp_path / "rerank-runs",
        "cache_dir": tmp_path / "cache",
        "cache_mode": "fill",
        "reranker": reranker,
        "from_id": "DEV-001",
        "to_id": "DEV-001",
    }
    first = run_rerank_batch(**options)

    summary_path = source / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["processed_this_run"] = 0
    summary["reused_this_run"] = 3
    _write_json(summary_path, summary)
    rerun = run_rerank_batch(**options)

    assert rerun["run_id"] == first["run_id"]
    assert rerun["reused_this_run"] == 1
    assert rerun["processed_this_run"] == 0


class _FlakyReranker(FakeReranker):
    def __init__(self):
        super().__init__({"c1": 0.1})
        self.failed = False

    def score_pairs(self, pairs):
        if not self.failed:
            self.failed = True
            return {
                "scores": [float("nan")] * len(pairs),
                "token_records": [],
                "batch_size": 4,
                "actual_max_length": 16,
                "truncated_count": 0,
            }
        self.calls.append([pair["chunk_id"] for pair in pairs])
        return {
            "scores": [float(index) for index in range(len(pairs))],
            "token_records": [],
            "batch_size": 4,
            "actual_max_length": 16,
            "truncated_count": 0,
        }


def test_failed_rerank_does_not_cache_invalid_score_and_retry_works(tmp_path):
    source = _write_source_run(tmp_path)
    reranker = _FlakyReranker()
    cache_dir = tmp_path / "cache"
    output_dir = tmp_path / "rerank-runs"

    failed = run_rerank_batch(
        source_run_dir=source,
        output_dir=output_dir,
        cache_dir=cache_dir,
        cache_mode="fill",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    failed_result = json.loads(
        (Path(failed["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed_result["status"] == "failed"
    assert failed_result["error_type"] == "rerank_error"

    retried = run_rerank_batch(
        source_run_dir=source,
        output_dir=output_dir,
        cache_dir=cache_dir,
        cache_mode="fill",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    retried_result = json.loads(
        (Path(retried["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert retried_result["status"] == "completed"
    assert retried_result["rerank"]["scored_pairs"] == 6
    assert retried_result["rerank"]["cache_hits"] == 0
    assert retried_result["rerank"]["cache_condition"] == "cold_fill"
    assert len(reranker.calls) == 1


def test_bm25_candidate_without_full_text_is_resolved_from_chunk_store(
    tmp_path,
):
    source = _write_source_run(tmp_path)
    result_path = source / "questions" / "DEV-001.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    full_texts = {}
    for candidate in result["candidates"]:
        full_text = candidate.pop("text")
        full_texts[candidate["chunk_id"]] = full_text
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(
            json.dumps({"chunk_id": chunk_id, "text": text})
            for chunk_id, text in full_texts.items()
        )
        + "\n",
        encoding="utf-8",
    )
    reranker = FakeReranker(
        {
            "c1": 0.7,
            "c2": 1.0,
            "c3": 0.7,
            "c4": 0.2,
            "c5": 0.6,
            "c6": 0.1,
        }
    )

    summary = run_rerank_batch(
        source_run_dir=source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=tmp_path / "cache",
        cache_mode="disabled",
        reranker=reranker,
        chunks_path=chunks_path,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    output = json.loads(
        (Path(summary["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert [item["text"] for item in output["candidates"]] == [
        full_texts[f"c{rank}"] for rank in range(1, 7)
    ]


def test_disabled_cold_and_warm_cache_produce_identical_ranking(tmp_path):
    candidates = [
        _candidate(rank, f"c{rank}")
        for rank in range(1, 7)
    ]
    reranker = FakeReranker(
        {
            "c1": 0.7,
            "c2": 1.0,
            "c3": 0.7,
            "c4": 0.2,
            "c5": 0.6,
            "c6": 0.1,
        }
    )

    report = compare_rerank_cache(
        candidates,
        query="真实中文查询",
        reranker=reranker,
        cache_dir=tmp_path / "cache",
    )

    assert report["ranking_identical"] is True
    assert report["top5_identical"] is True
    assert report["conditions"]["disabled"]["cache_condition"] == "disabled"
    assert report["conditions"]["disabled"]["scored_pairs"] == 6
    assert report["conditions"]["cold_fill"]["cache_condition"] == "cold_fill"
    assert report["conditions"]["cold_fill"]["scored_pairs"] == 6
    assert report["conditions"]["warm_hit"]["cache_condition"] == "warm_hit"
    assert report["conditions"]["warm_hit"]["scored_pairs"] == 0
    assert report["conditions"]["warm_hit"]["cache_hits"] == 6
    assert report["conditions"]["disabled"]["ranked_chunk_ids"] == [
        "c2",
        "c1",
        "c3",
        "c5",
        "c4",
        "c6",
    ]


def test_rerank_batch_accepts_fewer_than_five_candidates(tmp_path):
    source = _write_source_run(tmp_path)
    result_path = source / "questions" / "DEV-001.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["candidates"] = result["candidates"][:3]
    result["direct_top5"] = result["candidates"]
    result["candidate_count"] = 3
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reranker = FakeReranker({"c1": 0.1, "c2": 0.9, "c3": 0.5})

    summary = run_rerank_batch(
        source_run_dir=source,
        output_dir=tmp_path / "rerank-runs",
        cache_dir=tmp_path / "cache",
        cache_mode="disabled",
        reranker=reranker,
        from_id="DEV-001",
        to_id="DEV-001",
    )
    output = json.loads(
        (Path(summary["run_dir"]) / "questions" / "DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    assert [item["chunk_id"] for item in output["reranked_top5"]] == [
        "c2",
        "c3",
        "c1",
    ]
    assert output["rerank"]["candidate_set_preserved"] is True
