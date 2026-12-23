"""分批编码论文，按语料和模型版本隔离检查点，完整发布 FAISS 索引。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile, ZipInfo

import faiss
import numpy as np

from myagent.retrieval.bge import (
    BATCH_SIZE,
    DIMENSION,
    ENCODING,
    MAX_LENGTH,
    MODEL_DIR,
    BgeEncoder,
)
from myagent.corpus.chunk_store import (
    _write_files_atomically,
    check_chunk_store,
    load_chunk_records,
)
from myagent.retrieval.dense import DenseIndex
from myagent.common.runtime import peak_working_set_bytes


SCHEMA_VERSION = 2
CHECKPOINT_SCHEMA_VERSION = 1
INDEX_FILE_NAME = "index.zip"
REPORT_FILE_NAME = "index_report.json"
_SUCCESSFUL_ARCHIVE_NAMES = {
    "manifest.json",
    "index.faiss",
    "checksums.json",
}


def _canonical_json_bytes(payload: Any, *, indent: int | None = None) -> bytes:
    if indent is None:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    else:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=indent,
        ) + "\n"
    return text.encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _version_sha256(version: dict[str, Any]) -> str:
    return _sha256_bytes(_canonical_json_bytes(version))


def snapshot(store_options: dict) -> tuple[list[dict], dict]:
    """校验当前块库并生成绑定语料、分块、模型和有序块 ID 的版本。"""
    summary = check_chunk_store(**store_options)
    records = load_chunk_records(store_options["chunks_path"])
    version = {
        "schema": SCHEMA_VERSION,
        "encoder": ENCODING,
        "corpus": summary["corpus_fingerprint_sha256"],
        "chunk_config": summary["config_sha256"],
        "chunks": summary["chunks_sha256"],
        "paper_count": summary["paper_count"],
        "chunk_count": summary["chunk_count"],
        "chunk_ids": [row["chunk_id"] for row in records],
    }
    if len(version["chunk_ids"]) != version["chunk_count"]:
        raise ValueError("块库清单的块数与实际块记录不一致，请重建块库")
    return records, version


def _checkpoint_directory(directory: Path, version: dict[str, Any]) -> Path:
    return Path(directory) / "checkpoints" / _version_sha256(version)


def _batch_path(directory: Path, start: int) -> Path:
    return Path(directory) / f"batch-{start:06d}.npz"


def _batch_specs(
    records: list[dict],
    rows: list[list[int]],
) -> list[dict[str, Any]]:
    """按长度组织批次，但保存原始位置以便恢复块库顺序。"""
    order = sorted(range(len(rows)), key=lambda position: len(rows[position]))
    batches: list[dict[str, Any]] = []
    for start in range(0, len(order), BATCH_SIZE):
        positions = order[start:start + BATCH_SIZE]
        batches.append(
            {
                "start": start,
                "positions": positions,
                "chunk_ids": [records[position]["chunk_id"] for position in positions],
            }
        )
    return batches


def _validate_vectors(vectors: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(vectors)
    shape = list(matrix.shape)
    dtype_name = str(matrix.dtype)
    if matrix.ndim != 2 or matrix.shape[1] != DIMENSION:
        raise ValueError(
            f"向量矩阵形状异常：{matrix.shape}，期望 (N, {DIMENSION})"
        )
    if matrix.dtype != np.float32:
        raise ValueError(f"向量矩阵必须是 float32，实际为 {matrix.dtype}")
    finite = bool(np.isfinite(matrix).all())
    if not finite:
        raise ValueError("向量矩阵含非有限值，拒绝发布索引")
    norms = np.linalg.norm(matrix, axis=1)
    nonzero = bool((norms > 0).all())
    l2_normalized = bool(
        np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)
    )
    if not nonzero:
        raise ValueError("向量矩阵含零向量，拒绝发布索引")
    if not l2_normalized:
        raise ValueError("向量矩阵未按行 L2 归一化，拒绝发布索引")
    return {
        "shape": shape,
        "dtype": dtype_name,
        "finite": finite,
        "nonzero": nonzero,
        "l2_normalized": l2_normalized,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }


def _load_batch(
    path: Path,
    expected_positions: list[int],
    expected_chunk_ids: list[str],
) -> np.ndarray | None:
    """只复用内容、位置和块 ID 全部匹配的完整 L2 归一化批次。"""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            vectors = np.asarray(data["vectors"])
            positions = np.asarray(data["positions"])
            chunk_ids = np.asarray(data["chunk_ids"]).astype(str).tolist()
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        return None
    if vectors.shape != (len(expected_positions), DIMENSION):
        return None
    if vectors.dtype != np.float32:
        return None
    if positions.tolist() != expected_positions:
        return None
    if chunk_ids != expected_chunk_ids:
        return None
    if not np.isfinite(vectors).all():
        return None
    norms = np.linalg.norm(vectors, axis=1)
    if not (norms > 0).all() or not np.allclose(
        norms, 1.0, atol=1e-5, rtol=0.0
    ):
        return None
    return vectors


def _tokenize_records(
    records: list[dict],
    encoder: BgeEncoder,
) -> tuple[list[list[int]], float]:
    started = time.perf_counter()
    rows: list[list[int]] = []
    for record in records:
        try:
            rows.append(encoder.tokenize(record["text"]))
        except ValueError as error:
            raise ValueError(
                f"块 {record['chunk_id']} 编码输入无效：{error}"
            ) from error
    return rows, time.perf_counter() - started


def encode_chunks_with_report(
    records: list[dict],
    encoder: BgeEncoder,
    directory: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按版本目录保存完整批次，并在返回前恢复原始块库顺序。"""
    if not records:
        raise ValueError("没有可编码的论文块")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows, tokenize_seconds = _tokenize_records(records, encoder)
    lengths = [len(row) for row in rows]
    truncated_count = sum(length > MAX_LENGTH for length in lengths)
    specs = _batch_specs(records, rows)
    vectors = np.empty((len(records), DIMENSION), dtype=np.float32)
    encoded_batches = 0
    reused_batches = 0
    encoded_chunks = 0
    reused_chunks = 0
    encode_started = time.perf_counter()
    for batch_number, spec in enumerate(specs, start=1):
        positions = spec["positions"]
        chunk_ids = spec["chunk_ids"]
        path = _batch_path(directory, spec["start"])
        batch = _load_batch(path, positions, chunk_ids)
        if batch is None:
            batch = np.asarray(
                encoder.encode([rows[position] for position in positions]),
                dtype=np.float32,
            )
            if batch.shape != (len(positions), DIMENSION):
                raise ValueError(
                    f"第 {batch_number} 批输出形状异常：{batch.shape}，"
                    f"期望 ({len(positions)}, {DIMENSION})"
                )
            if not np.isfinite(batch).all():
                raise ValueError(f"第 {batch_number} 批输出含非有限值")
            norms = np.linalg.norm(batch, axis=1)
            if not (norms > 0).all():
                raise ValueError(f"第 {batch_number} 批输出含零向量")
            if not np.allclose(norms, 1.0, atol=1e-5, rtol=0.0):
                raise ValueError(f"第 {batch_number} 批输出未按行 L2 归一化")
            payload = io.BytesIO()
            np.savez(
                payload,
                vectors=batch,
                positions=np.asarray(positions, dtype=np.int64),
                chunk_ids=np.asarray(chunk_ids),
            )
            _write_files_atomically([(path, payload.getvalue())])
            encoded_batches += 1
            encoded_chunks += len(positions)
        else:
            reused_batches += 1
            reused_chunks += len(positions)
        vectors[positions] = batch
        if batch_number == 1 or batch_number == len(specs) or batch_number % 50 == 0:
            print(
                f"编码 {min(batch_number * BATCH_SIZE, len(records))}/"
                f"{len(records)}，复用 {reused_chunks} 块",
                flush=True,
            )
    encode_seconds = time.perf_counter() - encode_started
    report = {
        "tokenization_seconds": tokenize_seconds,
        "encode_seconds": encode_seconds,
        "max_observed_tokens": max(lengths),
        "truncated_count": truncated_count,
        "input_lengths": lengths,
        "batch_count": len(specs),
        "batch_size": BATCH_SIZE,
        "encoded_batches": encoded_batches,
        "reused_batches": reused_batches,
        "encoded_chunks": encoded_chunks,
        "reused_chunks": reused_chunks,
    }
    return vectors, report


def encode_chunks(
    records: list[dict],
    encoder: BgeEncoder,
    directory: Path,
) -> np.ndarray:
    """兼容原有调用，返回按块库原始顺序排列的向量。"""
    vectors, _ = encode_chunks_with_report(records, encoder, directory)
    return vectors


def _read_verified_archive(
    directory: Path,
    version: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    path = Path(directory) / INDEX_FILE_NAME
    if not path.is_file():
        checkpoint_directory = _checkpoint_directory(directory, version)
        checkpoint_files = (
            sorted(checkpoint_directory.glob("batch-*.npz"))
            if checkpoint_directory.is_dir()
            else []
        )
        if checkpoint_files:
            raise ValueError(
                "向量索引尚未完成：已有 "
                f"{len(checkpoint_files)} 个完整检查点批次，最终索引尚未发布。"
                "请重新执行 `python -m myagent index --method dense` "
                "复用检查点并完成发布。"
            )
        raise ValueError(
            "缺少完整的向量索引，请执行 "
            "`python -m myagent index --method dense`。"
        )
    try:
        file_bytes = path.read_bytes()
        with ZipFile(io.BytesIO(file_bytes)) as archive:
            names = set(archive.namelist())
            if names != _SUCCESSFUL_ARCHIVE_NAMES:
                raise ValueError("索引压缩包成员不完整")
            manifest_bytes = archive.read("manifest.json")
            index_bytes = archive.read("index.faiss")
            checksums = json.loads(archive.read("checksums.json"))
            manifest = json.loads(manifest_bytes)
            if checksums.get("manifest_sha256") != _sha256_bytes(
                manifest_bytes
            ) or checksums.get("index_sha256") != _sha256_bytes(index_bytes):
                raise ValueError("索引压缩包摘要不一致")
    except (
        OSError,
        BadZipFile,
        KeyError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(
            f"向量索引损坏：{error}。请重新执行 "
            "`python -m myagent index --method dense` 重建。"
        ) from error
    if manifest != version:
        raise ValueError(
            "向量索引已过期（stale）：语料、分块、模型或编码配置已变更；"
            "请重新执行 `python -m myagent index --method dense`。"
        )
    metadata = {
        "manifest": manifest,
        "manifest_sha256": checksums["manifest_sha256"],
        "index_sha256": checksums["index_sha256"],
        "file_sha256": _sha256_bytes(file_bytes),
        "file_bytes": len(file_bytes),
    }
    return index_bytes, metadata


def read_index_manifest(
    directory: Path,
    version: dict[str, Any],
) -> dict[str, Any]:
    """读取并校验完整索引的清单和摘要，不加载模型或查询。"""
    _, metadata = _read_verified_archive(Path(directory), version)
    return metadata


def load_index(directory: Path, version: dict) -> DenseIndex:
    """只加载清单、维度和摘要均与当前块库匹配的完整索引。"""
    try:
        index_bytes, _ = _read_verified_archive(Path(directory), version)
        index = DenseIndex.from_bytes(version["chunk_ids"], index_bytes)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            f"向量索引损坏：{error}。请重新执行 "
            "`python -m myagent index --method dense` 重建。"
        ) from error
    if index.index.d != DIMENSION:
        raise ValueError(
            f"向量索引损坏：维度为 {index.index.d}，期望 {DIMENSION}。"
            "请重新建立索引。"
        )
    return index


def _archive_payload(
    version: dict[str, Any],
    index: DenseIndex,
) -> tuple[bytes, str]:
    manifest_bytes = _canonical_json_bytes(version, indent=2)
    index_bytes = faiss.serialize_index(index.index).tobytes()
    checksums = {
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "index_sha256": _sha256_bytes(index_bytes),
    }
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        for name, data in (
            ("manifest.json", manifest_bytes),
            ("index.faiss", index_bytes),
            (
                "checksums.json",
                _canonical_json_bytes(checksums, indent=2),
            ),
        ):
            info = ZipInfo(
                filename=name,
                date_time=(1980, 1, 1, 0, 0, 0),
            )
            info.compress_type = 0
            info.external_attr = 0o600 << 16
            archive.writestr(info, data)
    return payload.getvalue(), _sha256_bytes(index_bytes)


def _validate_archive_before_publish(
    payload: bytes,
    version: dict[str, Any],
) -> None:
    """在原子替换正式索引前，重新解包核对成员、摘要、ID 和维度。"""
    try:
        with ZipFile(io.BytesIO(payload)) as archive:
            if set(archive.namelist()) != _SUCCESSFUL_ARCHIVE_NAMES:
                raise ValueError("压缩包成员不完整")
            manifest_bytes = archive.read("manifest.json")
            index_bytes = archive.read("index.faiss")
            checksums = json.loads(archive.read("checksums.json"))
            if json.loads(manifest_bytes) != version:
                raise ValueError("压缩包清单与当前版本不一致")
            if checksums.get("manifest_sha256") != _sha256_bytes(
                manifest_bytes
            ) or checksums.get("index_sha256") != _sha256_bytes(index_bytes):
                raise ValueError("压缩包摘要不一致")
            index = DenseIndex.from_bytes(version["chunk_ids"], index_bytes)
            if index.index.ntotal != len(version["chunk_ids"]):
                raise ValueError("索引行数与块 ID 数量不一致")
            if index.index.d != DIMENSION:
                raise ValueError("索引维度与编码配置不一致")
    except (BadZipFile, KeyError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"索引发布前校验失败：{error}") from error


def _encoder_identity(encoder: BgeEncoder) -> dict[str, Any]:
    files = getattr(encoder, "files", None)
    if not isinstance(files, dict):
        files = {}
    return {
        **ENCODING,
        "files": {
            name: {
                "path": Path(info.get("path", name)).name,
                "bytes": info.get("bytes"),
                "sha256": info.get("sha256"),
            }
            for name, info in sorted(files.items())
            if isinstance(info, dict)
        },
    }


def build_index(
    directory: Path,
    store_options: dict,
    *,
    encoder: BgeEncoder | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """编码并原子发布完整索引，返回可回查的建库报告。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    total_started = time.perf_counter()

    snapshot_started = time.perf_counter()
    records, version = snapshot(store_options)
    snapshot_seconds = time.perf_counter() - snapshot_started
    version_sha256 = _version_sha256(version)
    checkpoints = _checkpoint_directory(directory, version)
    marker_payload = {
        "schema": CHECKPOINT_SCHEMA_VERSION,
        "version_sha256": version_sha256,
        "version": version,
    }
    _write_files_atomically(
        [
            (
                checkpoints / "checkpoint.json",
                _canonical_json_bytes(marker_payload, indent=2),
            )
        ]
    )

    model_started = time.perf_counter()
    actual_encoder = encoder or BgeEncoder(model_dir or MODEL_DIR)
    model_load_seconds = time.perf_counter() - model_started

    vectors, encoding = encode_chunks_with_report(
        records, actual_encoder, checkpoints
    )
    vector_checks = _validate_vectors(vectors)
    if encoding["truncated_count"]:
        raise ValueError("存在超长块，未按截断策略发布索引")

    index_started = time.perf_counter()
    index = DenseIndex(version["chunk_ids"], vectors)
    index_build_seconds = time.perf_counter() - index_started

    publish_started = time.perf_counter()
    archive_bytes, index_sha256 = _archive_payload(version, index)
    _validate_archive_before_publish(archive_bytes, version)
    index_path = directory / INDEX_FILE_NAME
    _write_files_atomically([(index_path, archive_bytes)])
    publish_seconds = time.perf_counter() - publish_started

    timings = {
        "snapshot_seconds": snapshot_seconds,
        "model_load_seconds": model_load_seconds,
        "tokenization_seconds": encoding["tokenization_seconds"],
        "encode_seconds": encoding["encode_seconds"],
        "index_build_seconds": index_build_seconds,
        "publish_seconds": publish_seconds,
        "total_seconds": time.perf_counter() - total_started,
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "measurement_type": (
            "test_encoder"
            if encoder is not None
            else "real_model_cpu_int8"
        ),
        "status": "complete",
        "version_sha256": version_sha256,
        "version_binding": {
            "corpus_fingerprint_sha256": version["corpus"],
            "chunk_config_sha256": version["chunk_config"],
            "chunks_sha256": version["chunks"],
            "paper_count": version["paper_count"],
            "chunk_count": version["chunk_count"],
            "chunk_ids_sha256": _sha256_bytes(
                _canonical_json_bytes(version["chunk_ids"])
            ),
            "encoder": version["encoder"],
        },
        "model": _encoder_identity(actual_encoder),
        "chunk_count": len(records),
        "index": {
            "path": str(index_path),
            "type": "FAISS IndexFlatIP",
            "metric": "inner_product",
            "normalized": True,
            "dimension": DIMENSION,
            "row_count": len(records),
            "vector_dtype": "float32",
            "vector_bytes": vectors.nbytes,
            "file_bytes": len(archive_bytes),
            "file_sha256": _sha256_bytes(archive_bytes),
            "index_sha256": index_sha256,
            "tie_breaking": "score 降序；同分保留块库原始插入顺序",
        },
        "truncation": {
            "policy": ENCODING["truncation"],
            "max_length": MAX_LENGTH,
            "max_observed_tokens": encoding["max_observed_tokens"],
            "truncated_count": encoding["truncated_count"],
            "input_lengths": encoding["input_lengths"],
        },
        "vector_checks": vector_checks,
        "checkpoint": {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "directory": str(checkpoints),
            "batch_size": encoding["batch_size"],
            "batch_count": encoding["batch_count"],
            "encoded_batches": encoding["encoded_batches"],
            "reused_batches": encoding["reused_batches"],
            "encoded_chunks": encoding["encoded_chunks"],
            "reused_chunks": encoding["reused_chunks"],
        },
        "timings": timings,
        "resources": {
            "peak_working_set_bytes": peak_working_set_bytes(),
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ENCODING["onnxruntime"],
            "tokenizers": ENCODING["tokenizers"],
            "encoder_intra_op_threads": getattr(
                actual_encoder, "intra_op_threads", None
            ),
        },
    }
    report_path = directory / REPORT_FILE_NAME
    _write_files_atomically(
        [
            (
                report_path,
                _canonical_json_bytes(report, indent=2),
            )
        ]
    )
    print(
        f"FAISS 索引已写入 {index_path}，{len(records)} × {DIMENSION}，"
        f"文件 {len(archive_bytes)} 字节",
        flush=True,
    )
    return report
