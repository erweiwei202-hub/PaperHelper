import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from myagent.bge import FILES, MODEL_DIR, assemble_weight_parts, verify_model_file
from myagent.chunk_store import load_chunk_records
from myagent.corpus import PROJECT_ROOT


def test_model_file_diagnostics_include_reason_and_retry(tmp_path: Path) -> None:
    missing = tmp_path / "model_int8.onnx"
    with pytest.raises(FileNotFoundError) as missing_error:
        verify_model_file(missing, FILES["model_int8.onnx"])
    missing_message = str(missing_error.value)
    assert "缺少" in missing_message
    assert str(missing) in missing_message
    assert "重试" in missing_message

    corrupt = tmp_path / "tokenizer.json"
    corrupt.write_bytes(b"not the fixed tokenizer")
    with pytest.raises(ValueError) as corrupt_error:
        verify_model_file(corrupt, FILES["tokenizer.json"])
    corrupt_message = str(corrupt_error.value)
    assert "摘要" in corrupt_message
    assert "重试" in corrupt_message


def test_assemble_weight_parts_validates_hash_before_publish(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "model"
    parts_dir = model_dir / "parts"
    parts_dir.mkdir(parents=True)
    payloads = [b"first-", b"second-", b"third"]
    for index, payload in enumerate(payloads):
        (parts_dir / f"{index:03}.bin").write_bytes(payload)
    expected_payload = b"".join(payloads)
    expected_hash = hashlib.sha256(expected_payload).hexdigest()

    stats = assemble_weight_parts(
        model_dir, expected_sha256=expected_hash
    )

    destination = model_dir / "model_int8.onnx"
    assert destination.read_bytes() == expected_payload
    assert stats["shard_count"] == 3
    assert stats["byte_count"] == len(expected_payload)
    assert stats["sha256"] == expected_hash
    assert not destination.with_name(destination.name + ".assembling").exists()

    bad_dir = tmp_path / "bad-model"
    bad_parts = bad_dir / "parts"
    bad_parts.mkdir(parents=True)
    (bad_parts / "000.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError) as error:
        assemble_weight_parts(
            bad_dir, expected_sha256="0" * 64
        )
    message = str(error.value)
    assert "摘要" in message
    assert "重试" in message
    assert not (bad_dir / "model_int8.onnx").exists()
    assert not (bad_dir / "model_int8.onnx.assembling").exists()


def test_faiss_ranking_matches_direct_cosine_with_literal_example() -> None:
    from myagent.bge_smoke import compare_faiss_and_cosine

    vectors = np.zeros((4, 1024), dtype=np.float32)
    vectors[0, :2] = [3, 0]
    vectors[1, :2] = [1, 1]
    vectors[2, :2] = [0, 1]
    vectors[3, :2] = [-1, 0]
    query = np.zeros(1024, dtype=np.float32)
    query[0] = 1

    result = compare_faiss_and_cosine(
        ["a", "b", "c", "d"], vectors, query
    )

    expected_scores = pytest.approx([1, 1 / math.sqrt(2), 0, -1])
    for source in ("faiss", "cosine"):
        assert [hit["chunk_id"] for hit in result[source]] == [
            "a",
            "b",
            "c",
            "d",
        ]
        assert [hit["score"] for hit in result[source]] == expected_scores
    assert result["verification"]["rank_match"] is True
    assert result["verification"]["score_match"] is True
    assert result["verification"]["max_score_abs_difference"] < 1e-6


def test_dev001_smoke_documents_cover_both_facets_and_keep_distractors(
    dev001_text_dir,
) -> None:
    from myagent.bge_smoke import select_smoke_documents
    from myagent.facet_eval import map_evidence

    question = json.loads(
        (PROJECT_ROOT / "data/retrieval/dev/DEV-001.json").read_text(
            encoding="utf-8"
        )
    )
    chunks = load_chunk_records()
    mapped = map_evidence(question, chunks, text_dir=dev001_text_dir)
    documents = select_smoke_documents(
        question, chunks, text_dir=dev001_text_dir
    )

    supports = [item for item in documents if item["role"] == "support"]
    distractors = [item for item in documents if item["role"] == "distractor"]
    assert len(supports) == 2
    assert len(distractors) == 3
    assert set().union(*(item["facets"] for item in supports)) == set(
        question["facets"]
    )
    assert all(item["chunk_id"] in mapped for item in supports)
    assert all(item["chunk_id"] not in mapped for item in distractors)
    assert {item["paper_id"] for item in distractors} == {
        "reflexion",
        "selfrag",
        "selfrefine",
    }


@pytest.mark.skipif(
    not (MODEL_DIR / "model_int8.onnx").is_file(),
    reason="本地未恢复 BGE-M3 INT8 ONNX 权重",
)
def test_real_bge_m3_cli_smoke_verifies_faiss_and_records_cost(
    tmp_path: Path,
) -> None:
    output = tmp_path / "bge-smoke.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "myagent",
            "bge-smoke",
            "--model-dir",
            str(MODEL_DIR),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "BGE-M3" in result.stdout
    assert "FAISS IndexFlatIP" in result.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["measurement_type"] == "real_model_cpu_int8"
    assert report["question_id"] == "DEV-001"
    assert report["model"]["dimension"] == 1024
    assert report["model"]["pooling"] == "CLS"
    assert report["model"]["cls_token_id"] == 0
    assert report["query"]["token_count"] == 30
    assert report["query"]["starts_with_cls"] is True
    assert report["truncation"]["truncated_count"] == 0
    assert report["vector_checks"]["finite"] is True
    assert report["vector_checks"]["nonzero"] is True
    assert report["vector_checks"]["l2_normalized"] is True
    assert report["verification"]["rank_match"] is True
    assert report["verification"]["score_match"] is True
    assert report["timings"]["model_load_seconds"] > 0
    assert report["timings"]["document_encode_seconds"] > 0
    assert report["timings"]["query_encode_seconds"] > 0
    assert report["timings"]["faiss_search_seconds"] > 0
    assert report["resources"]["peak_working_set_bytes"] > 0
    assert [item["role"] for item in report["documents"][:2]] == [
        "support",
        "support",
    ]
