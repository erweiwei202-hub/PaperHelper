import math
import json
from pathlib import Path

import pytest


def channel_hits(chunk_ids: list[str]) -> list[dict]:
    return [
        {
            "chunk_id": chunk_id,
            "score": float(len(chunk_ids) - rank + 1),
        }
        for rank, chunk_id in enumerate(chunk_ids, start=1)
    ]


def test_rrf_trace_matches_worked_example_and_records_all_contributions():
    from myagent.hybrid import fuse_channel_results

    dense = channel_hits(["A", "B", "C"])
    bm25 = channel_hits(["B", "D", "A"])

    trace = fuse_channel_results(dense, bm25)

    assert [entry["chunk_id"] for entry in trace["top20"]] == [
        "B",
        "A",
        "D",
        "C",
    ]
    best = trace["top20"][0]
    assert best["channel_ranks"] == {"dense": 2, "bm25": 1}
    assert best["channel_raw_scores"] == {"dense": 2.0, "bm25": 3.0}
    assert best["channel_contributions"] == {
        "dense": 1 / 62,
        "bm25": 1 / 61,
    }
    assert best["fusion_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert trace["truncated"] == []
    assert trace["tie_breaking"] == (
        "fusion_score desc; best channel rank asc; chunk_id asc"
    )
    assert trace["rrf_k"] == 60
    assert trace["channel_limit"] == 20


def test_rrf_trace_limits_each_channel_deduplicates_and_keeps_truncated_union():
    from myagent.hybrid import fuse_channel_results

    dense_ids = [f"dense-{index:02d}" for index in range(24)]
    dense_ids = [dense_ids[0], *dense_ids]
    bm25_ids = [f"shared-{index:02d}" for index in range(20)]

    trace = fuse_channel_results(
        channel_hits(dense_ids),
        channel_hits(bm25_ids),
    )

    assert len(trace["union"]) == 40
    assert len(trace["top20"]) == 20
    assert len(trace["truncated"]) == 20
    assert trace["top20"][0]["chunk_id"] != "dense-20"
    assert all(
        entry["chunk_id"].startswith(("dense-", "shared-"))
        for entry in trace["union"]
    )
    assert {entry["chunk_id"] for entry in trace["truncated"]}.isdisjoint(
        {entry["chunk_id"] for entry in trace["top20"]}
    )
    assert trace["union"][0]["fusion_rank"] == 1
    assert trace["union"][-1]["fusion_rank"] == 40
    assert trace["union"][-1]["retained_in_top20"] is False
    assert trace["channel_counts"] == {
        "dense": {"received": 25, "unique": 24, "used": 20},
        "bm25": {"received": 20, "unique": 20, "used": 20},
    }


def test_rrf_trace_tie_breaks_by_best_rank_then_chunk_id_and_handles_empty():
    from myagent.hybrid import fuse_channel_results

    trace = fuse_channel_results(
        channel_hits(["same", "chunk-a"]),
        channel_hits(["chunk-b"]),
    )

    by_id = {entry["chunk_id"]: entry for entry in trace["top20"]}
    assert by_id["chunk-a"]["fusion_score"] == pytest.approx(1 / 62)
    assert by_id["chunk-b"]["fusion_score"] == pytest.approx(1 / 61)
    assert [entry["chunk_id"] for entry in trace["top20"]] == [
        "chunk-b",
        "same",
        "chunk-a",
    ]

    tied = fuse_channel_results(
        channel_hits(["tie-b"]),
        channel_hits(["tie-a"]),
    )
    assert [entry["chunk_id"] for entry in tied["top20"]] == [
        "tie-a",
        "tie-b",
    ]
    assert math.isclose(
        tied["top20"][0]["fusion_score"],
        tied["top20"][1]["fusion_score"],
    )

    empty = fuse_channel_results([], [])
    assert empty["top20"] == []
    assert empty["union"] == []
    assert empty["truncated"] == []


def test_rrf_trace_keeps_the_surviving_channel_order_and_counts_duplicate_once():
    from myagent.hybrid import fuse_channel_results

    dense_only = fuse_channel_results(
        channel_hits(["A", "B", "C"]),
        [],
    )
    assert [entry["chunk_id"] for entry in dense_only["top20"]] == [
        "A",
        "B",
        "C",
    ]
    assert dense_only["top20"][0]["channel_ranks"] == {
        "dense": 1,
        "bm25": None,
    }
    assert dense_only["top20"][0]["channel_contributions"] == {
        "dense": 1 / 61,
        "bm25": 0.0,
    }

    bm25_only = fuse_channel_results(
        [],
        channel_hits(["B", "D", "A"]),
    )
    assert [entry["chunk_id"] for entry in bm25_only["top20"]] == [
        "B",
        "D",
        "A",
    ]

    duplicated = fuse_channel_results(
        channel_hits(["A", "A", "B"]),
        [],
    )
    by_id = {entry["chunk_id"]: entry for entry in duplicated["union"]}
    assert by_id["A"]["channel_ranks"]["dense"] == 1
    assert by_id["A"]["channel_contributions"]["dense"] == pytest.approx(
        1 / 61
    )
    assert len(duplicated["union"]) == 2
    assert duplicated["channel_counts"]["dense"] == {
        "received": 3,
        "unique": 2,
        "used": 2,
    }


def build_hybrid_resources(tmp_path: Path) -> dict[str, Path]:
    from tests.experiments.test_dense_batch import build_dense_batch_resources

    from myagent.bm25 import build_bm25_index

    resources, _ = build_dense_batch_resources(tmp_path)
    config_path = tmp_path / "bm25.json"
    config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "bm25.sqlite"
    manifest_path = tmp_path / "bm25_manifest.json"
    build_bm25_index(
        chunks_path=resources["chunks_path"],
        chunks_manifest_path=resources["chunks_manifest_path"],
        chunk_config_path=resources["chunk_config_path"],
        metadata_path=resources["metadata_path"],
        text_dir=resources["text_dir"],
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
    )
    return {
        **resources,
        "config_path": config_path,
        "index_path": index_path,
        "manifest_path": manifest_path,
    }


def test_paper_retriever_exposes_fusion_trace_and_independent_channel_status(
    tmp_path: Path, monkeypatch
):
    from tests.experiments.test_dense_batch import DenseFakeEncoder

    import myagent.hybrid as hybrid

    resources = build_hybrid_resources(tmp_path)
    retriever = hybrid.PaperRetriever(
        resources["dense_dir"],
        {
            "chunks_path": resources["chunks_path"],
            "manifest_path": resources["chunks_manifest_path"],
            "config_path": resources["chunk_config_path"],
            "metadata_path": resources["metadata_path"],
            "text_dir": resources["text_dir"],
        },
        encoder=DenseFakeEncoder(),
    )
    bm25_options = {
        "config_path": resources["config_path"],
        "index_path": resources["index_path"],
        "manifest_path": resources["manifest_path"],
    }

    result = retriever.search_timed(
        "episodic memory",
        bm25_options=bm25_options,
    )

    assert result["status"] == "completed"
    assert result["channel_status"]["dense"]["status"] == "completed"
    assert result["channel_status"]["bm25"]["status"] == "completed"
    assert result["fusion"]["channel_limit"] == 20
    top = result["fusion"]["top20"][0]
    assert top["channel_ranks"]["dense"] is not None
    assert top["channel_ranks"]["bm25"] is not None
    assert top["channel_contributions"]["dense"] == pytest.approx(
        1 / (60 + top["channel_ranks"]["dense"])
    )
    assert top["channel_contributions"]["bm25"] == pytest.approx(
        1 / (60 + top["channel_ranks"]["bm25"])
    )

    def fail_bm25(*args, **kwargs):
        raise ValueError("BM25 索引损坏")

    monkeypatch.setattr(hybrid, "search_bm25", fail_bm25)
    degraded = retriever.search_timed(
        "episodic memory",
        bm25_options=bm25_options,
    )

    assert degraded["status"] == "completed_degraded"
    assert degraded["channel_status"]["bm25"]["status"] == "failed"
    assert degraded["channel_status"]["dense"]["status"] == "completed"
    assert degraded["hits"]
    assert all(
        hit["channel_ranks"]["bm25"] is None
        for hit in degraded["hits"]
    )


class FakeHybridRetriever:
    created: list["FakeHybridRetriever"] = []

    def __init__(self, directory, store_options, **kwargs):
        from myagent.chunk_store import load_chunk_records

        self.created.append(self)
        self.directory = Path(directory)
        self.options = store_options
        self.chunks = load_chunk_records(store_options["chunks_path"])
        self.load_timings_ms = {
            "chunk_store_check_ms": 1.0,
            "index_load_ms": 2.0,
            "model_load_ms": 3.0,
            "total_load_ms": 6.0,
        }
        self.kwargs = kwargs

    def search_timed(self, query: str, *, bm25_options=None):
        assert bm25_options is None
        hits = []
        for rank, chunk in enumerate(self.chunks[:20], start=1):
            hits.append(
                {
                    **chunk,
                    "rank": rank,
                    "score": float(len(self.chunks) - rank + 1),
                    "ranks": {"dense": rank},
                }
            )
        return {
            "hits": hits,
            "timings": {
                "query_tokenize_ms": 0.2,
                "query_encode_ms": 1.5,
                "dense_search_ms": 0.1,
                "total_query_ms": 1.8,
            },
        }


def fake_bm25_result(
    resources: dict[str, Path],
    query: str,
) -> dict:
    from myagent.chunk_store import load_chunk_records

    manifest = json.loads(
        resources["chunks_manifest_path"].read_text(encoding="utf-8")
    )
    chunks = load_chunk_records(resources["chunks_path"])
    hits = [
        {
            **chunk,
            "rank": rank,
            "score": float(rank + 1),
            "raw_bm25": -float(rank + 1),
        }
        for rank, chunk in enumerate(reversed(chunks[:20]), start=1)
    ]
    return {
        "query": query,
        "hits": hits,
        "tokens": query.split(),
        "fts_query": query,
        "tie_breaking": ["score desc", "chunk_id asc"],
        "index_fingerprint_sha256": "fake-bm25",
        "config_sha256": "fake-config",
        "corpus_fingerprint_sha256": manifest["corpus"][
            "fingerprint_sha256"
        ],
    }


def write_hybrid_questions(tmp_path: Path) -> Path:
    questions_dir = tmp_path / "questions"
    for question_id, split in (("DEV-001", "dev"), ("DEV-002", "dev")):
        path = questions_dir / split / f"{question_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "id": question_id,
                    "split": split,
                    "standalone_query": "episodic memory",
                    "annotation": {"version": 1},
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return questions_dir


def test_hybrid_batch_saves_recomputable_fusion_and_resumes(
    tmp_path: Path, monkeypatch
):
    import myagent.hybrid_batch as batch

    resources = build_hybrid_resources(tmp_path)
    questions_dir = write_hybrid_questions(tmp_path)
    FakeHybridRetriever.created.clear()
    monkeypatch.setattr(batch, "PaperRetriever", FakeHybridRetriever)
    monkeypatch.setattr(
        batch,
        "search_bm25",
        lambda query, **kwargs: fake_bm25_result(resources, query),
    )
    options = {
        "questions_dir": questions_dir,
        "split": "dev",
        "output_dir": tmp_path / "runs",
        **resources,
    }

    summary = batch.run_hybrid_batch(**options)

    assert summary["method"] == "hybrid"
    assert summary["run_id"].startswith("p1-hybrid-")
    assert summary["planned"] == 2
    assert summary["completed"] == 2
    assert summary["degraded"] == 0
    assert summary["failed"] == 0
    assert summary["pending"] == 0
    assert len(FakeHybridRetriever.created) == 1
    result_path = (
        Path(summary["run_dir"]) / "questions" / "DEV-001.json"
    )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["method"] == "hybrid"
    assert result["status"] == "completed"
    assert result["channel_status"]["dense"]["status"] == "completed"
    assert result["channel_status"]["bm25"]["status"] == "completed"
    assert result["direct_top5"] == result["candidates"][:5]
    assert result["candidate_count"] == len(result["candidates"]) <= 20
    candidate = result["candidates"][0]
    assert candidate["fusion_score"] == pytest.approx(
        sum(candidate["channel_contributions"].values())
    )
    assert candidate["channel_ranks"]["dense"] == 1
    assert candidate["channel_ranks"]["bm25"] == 2
    assert set(candidate["channel_contributions"]) == {"dense", "bm25"}
    assert result["fusion"]["union"]
    assert (
        len(result["fusion"]["union"])
        == len(result["fusion"]["top20"])
        + len(result["fusion"]["truncated"])
    )
    assert result["fusion"]["rrf_k"] == 60
    assert "query_encode_ms" in result["timings_ms"]
    assert "bm25_search_ms" in result["timings_ms"]
    assert "fusion_ms" in result["timings_ms"]
    assert result["load_timings_ms"]["model_load_ms"] == 3.0

    second = batch.run_hybrid_batch(**options)
    assert second["processed_this_run"] == 0
    assert second["reused_this_run"] == 2
    assert len(FakeHybridRetriever.created) == 1


def test_hybrid_batch_isolates_channel_failure_and_retries_only_degraded_question(
    tmp_path: Path, monkeypatch
):
    import myagent.hybrid_batch as batch

    resources = build_hybrid_resources(tmp_path)
    questions_dir = write_hybrid_questions(tmp_path)
    monkeypatch.setattr(batch, "PaperRetriever", FakeHybridRetriever)

    def fail_bm25(query, **kwargs):
        raise ValueError("BM25 索引损坏")

    monkeypatch.setattr(batch, "search_bm25", fail_bm25)
    options = {
        "questions_dir": questions_dir,
        "split": "dev",
        "output_dir": tmp_path / "runs",
        **resources,
    }
    degraded = batch.run_hybrid_batch(**options)

    assert degraded["completed"] == 0
    assert degraded["degraded"] == 2
    assert degraded["failed"] == 0
    assert degraded["pending"] == 2
    result = json.loads(
        (
            Path(degraded["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert result["status"] == "completed_degraded"
    assert result["channel_status"]["bm25"]["status"] == "failed"
    assert "BM25 索引损坏" in result["channel_status"]["bm25"]["error"]
    assert result["candidates"]
    assert all(
        candidate["channel_ranks"]["dense"] is not None
        for candidate in result["candidates"]
    )
    assert all(
        candidate["channel_contributions"]["bm25"] == 0.0
        for candidate in result["candidates"]
    )

    monkeypatch.setattr(
        batch,
        "search_bm25",
        lambda query, **kwargs: fake_bm25_result(resources, query),
    )
    repaired = batch.run_hybrid_batch(**options)

    assert repaired["completed"] == 2
    assert repaired["degraded"] == 0
    assert repaired["pending"] == 0
    assert repaired["processed_this_run"] == 2
    repaired_result = json.loads(
        (
            Path(repaired["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert repaired_result["status"] == "completed"
    assert repaired_result["attempt"] == 2
    attempt_lines = (
        Path(repaired["run_dir"]) / "attempts.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(attempt_lines) == 4


def test_hybrid_batch_keeps_bm25_when_dense_retriever_cannot_load(
    tmp_path: Path, monkeypatch
):
    import myagent.hybrid_batch as batch

    resources = build_hybrid_resources(tmp_path)
    questions_dir = write_hybrid_questions(tmp_path)

    class FailingDenseRetriever:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Dense 模型加载失败")

    monkeypatch.setattr(batch, "PaperRetriever", FailingDenseRetriever)
    monkeypatch.setattr(
        batch,
        "search_bm25",
        lambda query, **kwargs: fake_bm25_result(resources, query),
    )

    summary = batch.run_hybrid_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=tmp_path / "runs",
        **resources,
    )

    assert summary["degraded"] == 2
    result = json.loads(
        (
            Path(summary["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert result["status"] == "completed_degraded"
    assert result["channel_status"]["dense"]["status"] == "failed"
    assert result["channel_status"]["bm25"]["status"] == "completed"
    assert result["candidates"]
    assert all(
        candidate["channel_ranks"]["dense"] is None
        for candidate in result["candidates"]
    )


def test_cli_exposes_hybrid_batch_path():
    from myagent.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "retrieve-batch",
            "--method",
            "hybrid",
            "--dense-dir",
            "custom-dense",
            "--model-dir",
            "custom-model",
        ]
    )
    assert args.method == "hybrid"
    assert args.dense_dir == Path("custom-dense")
    assert args.model_dir == Path("custom-model")
