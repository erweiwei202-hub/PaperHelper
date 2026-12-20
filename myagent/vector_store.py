"""分批编码论文，按语料和模型版本隔离检查点，完整发布 FAISS 索引。"""

import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import faiss
import numpy as np

from myagent.bge import BATCH_SIZE, DIMENSION, ENCODING, BgeEncoder
from myagent.chunk_store import _write_files_atomically, check_chunk_store, load_chunk_records
from myagent.dense import DenseIndex


def snapshot(store_options: dict) -> tuple[list[dict], dict]:
    summary = check_chunk_store(**store_options)
    records = load_chunk_records(store_options["chunks_path"])
    version = {
        "schema": 1,
        "encoder": ENCODING,
        "corpus": summary["corpus_fingerprint_sha256"],
        "chunk_config": summary["config_sha256"],
        "chunks": summary["chunks_sha256"],
        "chunk_ids": [row["chunk_id"] for row in records],
    }
    return records, version


def _load_batch(path: Path, size: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"]
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        return None
    if vectors.shape != (size, DIMENSION) or vectors.dtype != np.float32:
        return None
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        return None
    return vectors


def encode_chunks(records: list[dict], encoder: BgeEncoder, directory: Path) -> np.ndarray:
    rows = [encoder.tokenize(record["text"]) for record in records]
    # 相近长度放在同一批，回填时仍按块库原始顺序写入。
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    vectors = np.empty((len(rows), DIMENSION), dtype=np.float32)
    print(f"共 {len(rows)} 块，最长 {len(rows[order[-1]])} tokens，截断 0 块", flush=True)
    started = time.monotonic()
    reused = 0
    for start in range(0, len(rows), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        path = directory / f"{start:06}.npz"
        batch = _load_batch(path, len(indices))
        if batch is None:
            batch = encoder.encode([rows[i] for i in indices])
            payload = io.BytesIO()
            np.savez(payload, vectors=batch)
            _write_files_atomically([(path, payload.getvalue())])
        else:
            reused += len(indices)
        vectors[indices] = batch
        done = start + len(indices)
        if start == 0 or done % 100 == 0 or done == len(rows):
            elapsed = time.monotonic() - started
            print(f"编码 {done}/{len(rows)}，复用 {reused} 块，{elapsed:.1f} 秒", flush=True)
    return vectors


def load_index(directory: Path, version: dict) -> DenseIndex:
    path = directory / "index.zip"
    if not path.is_file():
        raise ValueError("缺少完整的向量索引，请执行 python -m myagent index --method dense")
    try:
        with ZipFile(path) as archive:
            if json.loads(archive.read("manifest.json")) != version:
                raise ValueError("语料、分块或模型已变更，请重新建立向量索引")
            index = DenseIndex.from_bytes(version["chunk_ids"], archive.read("index.faiss"))
    except (BadZipFile, KeyError, RuntimeError) as error:
        raise ValueError("向量索引损坏，请重新执行建库命令") from error
    if index.index.d != DIMENSION:
        raise ValueError("向量索引维度不匹配，请重新建立索引")
    return index


def build_index(directory: Path, store_options: dict) -> None:
    records, version = snapshot(store_options)
    manifest = json.dumps(version, sort_keys=True).encode("utf-8")
    checkpoints = directory / hashlib.sha256(manifest).hexdigest()
    print(f"检查点：{checkpoints}", flush=True)
    vectors = encode_chunks(records, BgeEncoder(), checkpoints)
    index = DenseIndex(version["chunk_ids"], vectors)
    # 同一文件原子替换，查询只会读到完整匹配的清单与索引。
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("index.faiss", faiss.serialize_index(index.index).tobytes())
    path = directory / "index.zip"
    _write_files_atomically([(path, payload.getvalue())])
    print(f"FAISS 索引已写入 {path}，{len(records)} × {DIMENSION}")
