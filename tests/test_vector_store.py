import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from myagent.bge import DIMENSION


class FakeEncoder:
    """用确定性向量替代真实模型，只验证索引生命周期与版本绑定。"""

    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.encoded_batches: list[list[int]] = []
        self.fail_on_call = fail_on_call

    def tokenize(self, text: str) -> list[int]:
        return [0, *(1 + (ord(char) % 17) for char in text)]

    def encode(self, rows: list[list[int]]) -> np.ndarray:
        call_number = len(self.encoded_batches) + 1
        if self.fail_on_call == call_number:
            raise RuntimeError("故意注入的编码中断")
        self.encoded_batches.append([len(row) for row in rows])
        vectors = np.zeros((len(rows), DIMENSION), dtype=np.float32)
        for row_number, row in enumerate(rows):
            vectors[row_number, 0] = sum(row) + 1
            vectors[row_number, 1] = len(row)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_toy_vector_resources(
    tmp_path: Path, paper_count: int = 2
) -> tuple[Path, dict[str, Path], list[dict]]:
    from myagent.chunk_store import build_chunk_store, load_chunk_records

    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    metadata = [
        {"paper_id": f"toy-{number}", "title": f"Toy {number}"}
        for number in range(paper_count)
    ]
    metadata_path.write_text(
        "\n".join(json.dumps(row) for row in metadata) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for number in range(paper_count):
        (text_dir / f"toy-{number}.txt").write_text(
            f"toy section {number}\n" + ("memory retrieval evidence " * 80) + "\n",
            encoding="utf-8",
            newline="\n",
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
    manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=chunk_config,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )
    options = {
        "chunks_path": chunks_path,
        "manifest_path": manifest_path,
        "config_path": chunk_config,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
    }
    return tmp_path / "dense", options, load_chunk_records(chunks_path)


def test_build_publishes_validated_index_report_and_reloads(tmp_path: Path) -> None:
    from myagent.vector_store import build_index, load_index, snapshot

    dense_dir, options, records = build_toy_vector_resources(
        tmp_path, paper_count=2
    )
    encoder = FakeEncoder()

    report = build_index(dense_dir, options, encoder=encoder)

    archive_path = dense_dir / "index.zip"
    report_path = dense_dir / "index_report.json"
    assert archive_path.is_file()
    assert report_path.is_file()
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "manifest.json",
            "index.faiss",
            "checksums.json",
        }
        assert all(
            item.date_time == (1980, 1, 1, 0, 0, 0)
            for item in archive.infolist()
        )
        manifest = json.loads(archive.read("manifest.json"))
        checksums = json.loads(archive.read("checksums.json"))
        assert manifest["chunk_ids"] == [
            record["chunk_id"] for record in records
        ]
        assert checksums["index_sha256"]
        assert checksums["manifest_sha256"]

    expected_version = snapshot(options)[1]
    index = load_index(dense_dir, expected_version)
    query = np.zeros(DIMENSION, dtype=np.float32)
    query[0] = 1
    hits = index.search(query, limit=20)
    assert 0 < len(hits) <= len(records)
    assert len({chunk_id for chunk_id, _ in hits}) == len(hits)
    assert report["status"] == "complete"
    assert report["chunk_count"] == len(records)
    assert report["vector_checks"]["dtype"] == "float32"
    assert report["vector_checks"]["finite"] is True
    assert report["vector_checks"]["nonzero"] is True
    assert report["vector_checks"]["l2_normalized"] is True
    assert report["vector_checks"]["shape"] == [
        len(records),
        DIMENSION,
    ]
    assert report["truncation"]["truncated_count"] == 0
    assert report["index"]["vector_bytes"] == len(records) * DIMENSION * 4
    assert report["index"]["file_bytes"] == archive_path.stat().st_size
    assert report["timings"]["total_seconds"] > 0
    assert report["resources"]["peak_working_set_bytes"] > 0
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["checkpoint"]["encoded_chunks"] == len(records)
    assert report["checkpoint"]["reused_chunks"] == 0
    assert len(encoder.encoded_batches) >= 1


def test_interrupted_build_reuses_complete_batches_without_publishing(
    tmp_path: Path,
) -> None:
    from myagent.vector_store import build_index, load_index, snapshot

    dense_dir, options, records = build_toy_vector_resources(
        tmp_path, paper_count=4
    )
    first = FakeEncoder(fail_on_call=2)

    with pytest.raises(RuntimeError, match="故意注入"):
        build_index(dense_dir, options, encoder=first)

    assert not (dense_dir / "index.zip").exists()
    assert not (dense_dir / "index_report.json").exists()
    version = snapshot(options)[1]
    with pytest.raises(ValueError, match="尚未完成"):
        load_index(dense_dir, version)

    resumed_encoder = FakeEncoder()
    report = build_index(dense_dir, options, encoder=resumed_encoder)
    assert report["checkpoint"]["reused_chunks"] > 0
    assert report["checkpoint"]["encoded_chunks"] > 0
    assert (
        report["checkpoint"]["encoded_chunks"]
        + report["checkpoint"]["reused_chunks"]
        == len(records)
    )

    query = np.zeros(DIMENSION, dtype=np.float32)
    query[0] = 1
    resumed_index = load_index(dense_dir, version)
    resumed_hits = resumed_index.search(query, limit=len(records))

    clean_dir = tmp_path / "clean-dense"
    build_index(clean_dir, options, encoder=FakeEncoder())
    clean_index = load_index(clean_dir, version)
    assert resumed_hits == clean_index.search(query, limit=len(records))


def test_load_index_distinguishes_corrupt_and_stale_versions(
    tmp_path: Path,
) -> None:
    from myagent.vector_store import build_index, load_index, snapshot

    dense_dir, options, _ = build_toy_vector_resources(tmp_path)
    build_index(dense_dir, options, encoder=FakeEncoder())
    version = snapshot(options)[1]

    stale_version = {**version, "corpus": "changed-corpus"}
    with pytest.raises(ValueError, match="已过期"):
        load_index(dense_dir, stale_version)

    archive_path = dense_dir / "index.zip"
    payload = archive_path.read_bytes()
    archive_path.write_bytes(payload[:-17] + b"not-a-valid-tail")
    with pytest.raises(ValueError, match="损坏"):
        load_index(dense_dir, version)


def test_corrupt_checkpoint_batch_is_reencoded(tmp_path: Path) -> None:
    from myagent.vector_store import build_index

    dense_dir, options, records = build_toy_vector_resources(
        tmp_path, paper_count=4
    )
    with pytest.raises(RuntimeError, match="故意注入"):
        build_index(
            dense_dir,
            options,
            encoder=FakeEncoder(fail_on_call=2),
        )

    checkpoint_batch = next(
        (dense_dir / "checkpoints").rglob("batch-000000.npz")
    )
    checkpoint_batch.write_bytes(b"corrupt checkpoint")
    resumed = FakeEncoder()
    report = build_index(dense_dir, options, encoder=resumed)

    assert report["checkpoint"]["reused_chunks"] == 0
    assert report["checkpoint"]["encoded_chunks"] == len(records)
    assert len(resumed.encoded_batches) == report["checkpoint"]["batch_count"]
