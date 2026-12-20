import json
from pathlib import Path

import numpy as np

from myagent.bge import DIMENSION


class DenseFakeEncoder:
    def tokenize(self, text: str) -> list[int]:
        return [0, *(1 + (ord(char) % 17) for char in text)]

    def encode(self, rows: list[list[int]]) -> np.ndarray:
        vectors = np.zeros((len(rows), DIMENSION), dtype=np.float32)
        for row_number, row in enumerate(rows):
            vectors[row_number, 0] = sum(row) + 1
            vectors[row_number, 1] = len(row)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def write_question(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_dense_batch_resources(
    tmp_path: Path,
) -> tuple[dict[str, Path], list[dict]]:
    from myagent.chunk_store import build_chunk_store, load_chunk_records
    from myagent.vector_store import build_index

    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    metadata = [
        {"paper_id": "toy-a", "title": "Doc A"},
        {"paper_id": "toy-b", "title": "Doc B"},
    ]
    metadata_path.write_text(
        "\n".join(json.dumps(row) for row in metadata) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (text_dir / "toy-a.txt").write_text(
        "episodic memory reflection\n", encoding="utf-8", newline="\n"
    )
    (text_dir / "toy-b.txt").write_text(
        "retrieval token critique\n", encoding="utf-8", newline="\n"
    )
    chunk_config = tmp_path / "chunking.json"
    chunk_config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_120_20",
                "method": "window",
                "window_size": 120,
                "overlap": 20,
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
    dense_dir = tmp_path / "dense"
    options = {
        "chunks_path": chunks_path,
        "manifest_path": chunks_manifest_path,
        "config_path": chunk_config,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
    }
    build_index(dense_dir, options, encoder=DenseFakeEncoder())
    resources = {
        "dense_dir": dense_dir,
        "chunks_path": chunks_path,
        "chunks_manifest_path": chunks_manifest_path,
        "chunk_config_path": chunk_config,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
    }
    return resources, load_chunk_records(chunks_path)


class FakePaperRetriever:
    created: list["FakePaperRetriever"] = []

    def __init__(self, directory, store_options, **kwargs):
        from myagent.chunk_store import load_chunk_records

        self.created.append(self)
        self.directory = Path(directory)
        self.options = store_options
        self.chunks = load_chunk_records(store_options["chunks_path"])
        self.load_timings_ms = {
            "index_load_ms": 3.0,
            "model_load_ms": 5.0,
            "total_load_ms": 8.0,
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
                    "source_path": f"text/{chunk['paper_id']}.txt",
                    "text_chars": len(chunk["text"]),
                    "snippet": chunk["text"][:320],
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

    def search(self, query: str, *, bm25_options=None):
        return self.search_timed(query, bm25_options=bm25_options)["hits"]


def test_dense_batch_saves_ranked_provenance_timings_and_resumes(
    tmp_path: Path, monkeypatch
) -> None:
    import myagent.dense_batch as batch

    resources, _ = build_dense_batch_resources(tmp_path)
    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "dev" / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "episodic memory",
            "question": "不应进入检索的原始问题",
            "annotation": {"version": 1},
        },
    )
    write_question(
        questions_dir / "dev" / "DEV-002.json",
        {
            "id": "DEV-002",
            "split": "dev",
            "standalone_query": "retrieval token",
        },
    )
    write_question(
        questions_dir / "val" / "VAL-001.json",
        {
            "id": "VAL-001",
            "split": "val",
            "standalone_query": "memory",
        },
    )
    FakePaperRetriever.created.clear()
    monkeypatch.setattr(batch, "PaperRetriever", FakePaperRetriever)
    output_dir = tmp_path / "runs"
    options = {
        "questions_dir": questions_dir,
        "split": "dev",
        "from_id": "DEV-001",
        "to_id": "DEV-002",
        "output_dir": output_dir,
        **resources,
    }

    summary = batch.run_dense_batch(**options)

    assert summary["method"] == "dense"
    assert summary["run_id"].startswith("p1-dense-")
    assert summary["planned_question_ids"] == ["DEV-001", "DEV-002"]
    assert summary["completed"] == 2
    assert summary["failed"] == 0
    assert summary["pending"] == 0
    assert len(FakePaperRetriever.created) == 1
    assert FakePaperRetriever.created[0].kwargs["model_dir"] is None

    run_dir = Path(summary["run_dir"])
    result = json.loads(
        (run_dir / "questions" / "DEV-001.json").read_text(encoding="utf-8")
    )
    assert result["query"] == "episodic memory"
    assert result["question_version"] == 1
    assert result["candidate_depth"] == 20
    assert result["final_depth"] == 5
    assert result["direct_top5"] == result["candidates"][:5]
    assert result["candidates"][0]["score"] == 2.0
    assert result["candidates"][0]["source_path"].endswith(".txt")
    assert "raw_bm25" not in result["candidates"][0]
    assert result["timings_ms"]["query_encode_ms"] == 1.5
    assert result["load_timings_ms"]["model_load_ms"] == 5.0
    assert result["elapsed_ms"] >= 0
    assert result["index_version"]["version_sha256"]
    assert result["index_version"]["index_file_sha256"]

    second = batch.run_dense_batch(**options)
    assert second["processed_this_run"] == 0
    assert second["reused_this_run"] == 2


def test_dense_batch_keeps_failure_per_question(
    tmp_path: Path, monkeypatch
) -> None:
    import myagent.dense_batch as batch

    resources, _ = build_dense_batch_resources(tmp_path)
    questions_dir = tmp_path / "questions"
    write_question(
        questions_dir / "DEV-001.json",
        {
            "id": "DEV-001",
            "split": "dev",
            "standalone_query": "memory",
        },
    )

    class FailingRetriever(FakePaperRetriever):
        def search_timed(self, query: str, *, bm25_options=None):
            raise ValueError("向量索引损坏")

    monkeypatch.setattr(batch, "PaperRetriever", FailingRetriever)
    summary = batch.run_dense_batch(
        questions_dir=questions_dir,
        split="dev",
        output_dir=tmp_path / "runs",
        **resources,
    )

    assert summary["status"] == "incomplete"
    assert summary["failed"] == 1
    result = json.loads(
        (
            Path(summary["run_dir"]) / "questions" / "DEV-001.json"
        ).read_text(encoding="utf-8")
    )
    assert result["status"] == "failed"
    assert result["error_type"] == "index_error"
    assert result["candidates"] == []


def test_cli_exposes_dense_index_and_batch_paths() -> None:
    from myagent.cli import build_parser

    parser = build_parser()
    batch = parser.parse_args(
        [
            "retrieve-batch",
            "--method",
            "dense",
            "--dense-dir",
            "custom-dense",
            "--model-dir",
            "custom-model",
        ]
    )
    assert batch.method == "dense"
    assert batch.dense_dir == Path("custom-dense")
    assert batch.model_dir == Path("custom-model")

    index = parser.parse_args(
        [
            "index",
            "--method",
            "dense",
            "--dense-dir",
            "custom-dense",
            "--model-dir",
            "custom-model",
        ]
    )
    assert index.method == "dense"
    assert index.dense_dir == Path("custom-dense")
    assert index.model_dir == Path("custom-model")
