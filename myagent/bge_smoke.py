"""用真实 BGE-M3 INT8 模型核对跨语言编码、FAISS 排序和查询成本。"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from myagent.bge import (
    BATCH_SIZE,
    DIMENSION,
    ENCODING,
    MAX_LENGTH,
    MODEL_DIR,
    BgeEncoder,
)
from myagent.chunk_store import DEFAULT_CHUNKS_PATH, load_chunk_records
from myagent.corpus import PROJECT_ROOT
from myagent.dense import DenseIndex, normalize_vectors
from myagent.facet_eval import map_evidence


DEFAULT_QUESTION_PATH = PROJECT_ROOT / "data" / "retrieval" / "dev" / "DEV-001.json"
DEFAULT_SMOKE_OUTPUT = PROJECT_ROOT / "runs" / "ticket-03-bge-m3-smoke.json"


def _first_unused(
    chunks: list[dict],
    used: set[str],
    predicate,
    label: str,
) -> dict:
    for chunk in chunks:
        if chunk["chunk_id"] in used:
            continue
        if predicate(chunk):
            return chunk
    raise ValueError(f"DEV-001 冒烟集合缺少{label}，请检查当前块库")


def select_smoke_documents(
    question: dict,
    chunks: list[dict],
) -> list[dict]:
    """为 DEV-001 选择两个支持块和三个具名来源的干扰块。"""
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    mapped = map_evidence(question, chunks)
    ordered_supports = sorted(
        mapped,
        key=lambda chunk_id: (-len(mapped[chunk_id]), chunk_id),
    )
    support_ids = ordered_supports[:2]
    if len(support_ids) < 2:
        support_ids.extend(
            chunk_id
            for chunk_id in sorted(mapped)
            if chunk_id not in support_ids
        )
    support_ids = support_ids[:2]
    if len(support_ids) != 2:
        raise ValueError("DEV-001 至少需要两个支持块")

    documents = [
        {
            **by_id[chunk_id],
            "role": "support",
            "facets": sorted(mapped[chunk_id]),
        }
        for chunk_id in support_ids
    ]
    used = set(support_ids)

    reflection = _first_unused(
        chunks,
        used,
        lambda chunk: chunk["paper_id"] == "reflexion"
        and "self-reflection" in chunk["text"].lower(),
        " Reflexion 反思主题干扰块",
    )
    documents.append(
        {**reflection, "role": "distractor", "facets": []}
    )
    used.add(reflection["chunk_id"])

    refinement = _first_unused(
        chunks,
        used,
        lambda chunk: chunk["paper_id"] == "selfrefine",
        " Self-Refine 跨论文干扰块",
    )
    documents.append(
        {**refinement, "role": "distractor", "facets": []}
    )
    used.add(refinement["chunk_id"])

    same_paper = _first_unused(
        chunks,
        used,
        lambda chunk: chunk["paper_id"] == "selfrag"
        and chunk["chunk_id"] not in mapped
        and "self-rag" in chunk["text"].lower(),
        " Self-RAG 同论文未支持干扰块",
    )
    documents.append(
        {**same_paper, "role": "distractor", "facets": []}
    )
    return documents


def compare_faiss_and_cosine(
    chunk_ids: list[str],
    document_vectors: np.ndarray,
    query_vector: np.ndarray,
) -> dict[str, object]:
    """用同一组归一化向量核对 IndexFlatIP 与直接余弦的分数和名次。"""
    ids = list(chunk_ids)
    documents = normalize_vectors(np.asarray(document_vectors, dtype=np.float32))
    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim != 1:
        raise ValueError("查询向量必须是一维数组")
    normalized_query = normalize_vectors(query[None, :])[0]

    index = DenseIndex(ids, documents)
    faiss_raw = index.search(normalized_query, limit=len(ids))
    faiss_hits = [
        {"rank": rank, "chunk_id": chunk_id, "score": score}
        for rank, (chunk_id, score) in enumerate(faiss_raw, start=1)
    ]

    scores = documents @ normalized_query
    order = np.argsort(-scores, kind="stable")
    cosine_hits = [
        {
            "rank": rank,
            "chunk_id": ids[position],
            "score": float(scores[position]),
        }
        for rank, position in enumerate(order, start=1)
    ]
    rank_match = [hit["chunk_id"] for hit in faiss_hits] == [
        hit["chunk_id"] for hit in cosine_hits
    ]
    max_difference = max(
        abs(float(left["score"]) - float(right["score"]))
        for left, right in zip(faiss_hits, cosine_hits)
    )
    tolerance = 1e-6
    return {
        "faiss": faiss_hits,
        "cosine": cosine_hits,
        "verification": {
            "rank_match": rank_match,
            "score_match": max_difference <= tolerance,
            "max_score_abs_difference": max_difference,
            "tolerance": tolerance,
        },
    }


def peak_working_set_bytes() -> int:
    """返回进程峰值常驻内存；Windows 用 psapi，其他系统用 resource。"""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)

    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _vector_sha256(vector: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(vector, dtype=np.float32).tobytes(order="C")
    ).hexdigest()


def run_bge_smoke(
    model_dir: Path = MODEL_DIR,
    question_path: Path = DEFAULT_QUESTION_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
) -> dict[str, object]:
    """在 DEV-001 小组证据上运行一次真实模型并返回完整可复算记录。"""
    question = json.loads(Path(question_path).read_text(encoding="utf-8"))
    chunks = load_chunk_records(chunks_path)
    documents = select_smoke_documents(question, chunks)
    query = question["standalone_query"]

    started = time.perf_counter()
    encoder = BgeEncoder(model_dir)
    model_load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    query_tokens = encoder.tokenize(query)
    query_tokenize_seconds = time.perf_counter() - started

    started = time.perf_counter()
    document_tokens = [encoder.tokenize(item["text"]) for item in documents]
    document_tokenize_seconds = time.perf_counter() - started

    started = time.perf_counter()
    vector_batches = [
        encoder.encode(document_tokens[index:index + BATCH_SIZE])
        for index in range(0, len(document_tokens), BATCH_SIZE)
    ]
    document_vectors = np.concatenate(vector_batches, axis=0)
    document_encode_seconds = time.perf_counter() - started

    started = time.perf_counter()
    cold_query_vector = encoder.encode([query_tokens])[0]
    cold_query_encode_seconds = time.perf_counter() - started

    started = time.perf_counter()
    query_vector = encoder.encode([query_tokens])[0]
    query_encode_seconds = time.perf_counter() - started

    chunk_ids = [item["chunk_id"] for item in documents]
    comparison = compare_faiss_and_cosine(
        chunk_ids, document_vectors, query_vector
    )
    verification = comparison["verification"]
    if not (
        verification["rank_match"] and verification["score_match"]
    ):
        raise ValueError(
            "FAISS IndexFlatIP 与直接余弦的排名或分数不一致："
            f"{verification}。请检查向量归一化和索引配置后重试。"
        )

    faiss_index = DenseIndex(chunk_ids, document_vectors)
    started = time.perf_counter()
    faiss_index.search(query_vector, limit=len(documents))
    faiss_search_seconds = time.perf_counter() - started

    normalized_documents = normalize_vectors(document_vectors)
    normalized_query = normalize_vectors(query_vector[None, :])[0]
    started = time.perf_counter()
    direct_scores = normalized_documents @ normalized_query
    np.argsort(-direct_scores, kind="stable")
    cosine_search_seconds = time.perf_counter() - started

    all_vectors = np.vstack([query_vector[None, :], document_vectors])
    norms = np.linalg.norm(all_vectors, axis=1)
    lengths = [len(query_tokens), *(len(row) for row in document_tokens)]
    truncated_count = sum(max(0, length - MAX_LENGTH) for length in lengths)
    document_by_id = {item["chunk_id"]: item for item in documents}
    ranked_documents = []
    for hit in comparison["faiss"]:
        document = document_by_id[hit["chunk_id"]]
        token_index = chunk_ids.index(hit["chunk_id"]) + 1
        ranked_documents.append(
            {
                "rank": hit["rank"],
                "score": hit["score"],
                "chunk_id": hit["chunk_id"],
                "role": document["role"],
                "facets": document["facets"],
                "paper_id": document["paper_id"],
                "title": document.get("title", ""),
                "line_start": document["line_start"],
                "line_end": document["line_end"],
                "token_count": lengths[token_index],
                "text_sha256": hashlib.sha256(
                    document["text"].encode("utf-8")
                ).hexdigest(),
                "text": document["text"],
            }
        )

    return {
        "schema_version": 1,
        "measurement_type": "real_model_cpu_int8",
        "status": "ok",
        "question_id": question["id"],
        "question": query,
        "model": {
            **ENCODING,
            "model_name": ENCODING["model"],
            "files": {
                name: {
                    "path": Path(info["path"]).name,
                    "bytes": info["bytes"],
                    "sha256": info["sha256"],
                }
                for name, info in encoder.files.items()
            },
            "inputs": encoder.inputs,
            "outputs": encoder.outputs,
            "cls_token_id": encoder.cls_token_id,
        },
        "query": {
            "token_count": len(query_tokens),
            "starts_with_cls": query_tokens[0] == encoder.cls_token_id,
            "vector_dimension": int(query_vector.shape[0]),
            "vector_norm": float(norms[0]),
            "vector_sha256": _vector_sha256(query_vector),
        },
        "documents": ranked_documents,
        "candidate_count": len(ranked_documents),
        "truncation": {
            "policy": ENCODING["truncation"],
            "max_length": MAX_LENGTH,
            "truncated_count": truncated_count,
            "max_observed_tokens": max(lengths),
            "input_lengths": lengths,
        },
        "vector_checks": {
            "shape": [len(documents), DIMENSION],
            "dtype": str(document_vectors.dtype),
            "finite": bool(np.isfinite(all_vectors).all()),
            "nonzero": bool((norms > 0).all()),
            "l2_normalized": bool(
                np.allclose(norms, 1.0, atol=1e-5, rtol=0.0)
            ),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
        },
        "ranking": comparison,
        "verification": {
            **verification,
            "index_type": "FAISS IndexFlatIP",
            "order": "score descending; FAISS insertion order for ties",
            "cosine_formula": "L2-normalized query dot L2-normalized document",
        },
        "timings": {
            "model_load_seconds": model_load_seconds,
            "query_tokenize_seconds": query_tokenize_seconds,
            "document_tokenize_seconds": document_tokenize_seconds,
            "document_encode_seconds": document_encode_seconds,
            "cold_query_encode_seconds": cold_query_encode_seconds,
            "query_encode_seconds": query_encode_seconds,
            "faiss_search_seconds": faiss_search_seconds,
            "cosine_search_seconds": cosine_search_seconds,
            "warm_query_total_seconds": (
                query_encode_seconds + faiss_search_seconds
            ),
        },
        "resources": {
            "peak_working_set_bytes": peak_working_set_bytes(),
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "separate_from_simulation": (
            "本记录只来自真实 BGE-M3 INT8 ONNX 推理；"
            "既有 384 维随机向量微基准不并入本成绩。"
        ),
        "query_vector_repeat_max_abs_difference": float(
            np.max(np.abs(cold_query_vector - query_vector))
        ),
    }


def _seconds(value: float) -> str:
    return f"{value:.3f} 秒"


def _mib(byte_count: int) -> str:
    return f"{byte_count / (1024 * 1024):.1f} MiB"


def format_smoke_report(report: dict[str, object]) -> str:
    """把冒烟报告排成可核对来源、分数、耗时和校验结果的命令行文本。"""
    model = report["model"]
    query = report["query"]
    timings = report["timings"]
    resources = report["resources"]
    truncation = report["truncation"]
    verification = report["verification"]
    lines = [
        f"BGE-M3 跨语言稠密检索冒烟：{report['question_id']}",
        f"问题：{report['question']}",
        (
            f"模型：{model['model']} revision {model['revision']}，"
            f"CPU INT8 ONNX，{model['dimension']} 维，"
            f"池化 {model['pooling']}（{model['pooling_rule']}，"
            f"token id={model['cls_token_id']}）"
        ),
        (
            f"输入：查询 {query['token_count']} tokens；"
            f"最长 {truncation['max_observed_tokens']} tokens；"
            f"上限 {truncation['max_length']}；"
            f"截断 {truncation['truncated_count']} 条"
        ),
        (
            "耗时："
            f"加载 {_seconds(timings['model_load_seconds'])}，"
            f"文档编码 {_seconds(timings['document_encode_seconds'])}，"
            f"查询编码 {_seconds(timings['query_encode_seconds'])}，"
            f"FAISS 搜索 {_seconds(timings['faiss_search_seconds'])}，"
            f"热查询总耗时 {_seconds(timings['warm_query_total_seconds'])}"
        ),
        (
            f"资源：峰值常驻内存 {_mib(resources['peak_working_set_bytes'])}，"
            f"CPU {resources['cpu_count']} 逻辑核，{resources['machine']}"
        ),
        (
            "校验：FAISS IndexFlatIP 与直接余弦"
            f"排名{'一致' if verification['rank_match'] else '不一致'}，"
            "最大分数差 "
            f"{verification['max_score_abs_difference']:.3e}"
        ),
        "排序：",
    ]
    for item in report["documents"]:
        excerpt = " ".join(item["text"].split())[:220]
        lines.extend(
            [
                (
                    f"{item['rank']}. score={item['score']:.6f} | "
                    f"{item['role']} | {item['paper_id']} "
                    f"第 {item['line_start']}-{item['line_end']} 行 | "
                    f"{item['chunk_id']}"
                ),
                f"   {excerpt}",
            ]
        )
    return "\n".join(lines)
