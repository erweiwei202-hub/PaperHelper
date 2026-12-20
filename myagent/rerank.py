"""固定 BAAI/bge-reranker-v2-m3 的配对打分与持久化分数缓存。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import onnxruntime as ort
import tokenizers

from myagent.corpus import PROJECT_ROOT


CACHE_SCHEMA_VERSION = 1
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "rerank"
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MODEL_REPOSITORY = "onnx-community/bge-reranker-v2-m3-ONNX"
MODEL_REVISION = "cb859a7bfce86974a7e15899e2f993b4c9aa108c"
MODEL_SOURCE_BASE = (
    "https://www.modelscope.cn/api/v1/models/"
    f"{MODEL_REPOSITORY}/repo"
)
MODEL_DIR = PROJECT_ROOT / "models" / "bge-reranker-v2-m3"
MAX_LENGTH = 1024
# 批大小 4 实测时 INT8 原始分数会随同批配对变化；正式运行固定逐对打分。
BATCH_SIZE = 1
INTRA_OP_THREADS = max(1, min(4, os.cpu_count() or 4))
INPUT_FORMAT = "xlm-roberta-query-sep-sep-document-v1"
TRUNCATION_RULE = "document-tail-first-then-query-tail-v1"
COMMON_MODEL_FILES = {
    "config.json": (
        848,
        "122e922dcfed6503c8721e6fe1daf090340c3d95ca7f3aa3a72730b321a51cfd",
    ),
    "quantize_config.json": (
        310,
        "9b60b5877b9a1687b5cddbc06124a974cb7536af9dbf5295279bf73c3823170c",
    ),
    "special_tokens_map.json": (
        964,
        "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    ),
    "tokenizer.json": (
        17082900,
        "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
    ),
    "tokenizer_config.json": (
        1203,
        "b87c8703482b0300d3da30e201519aa641f6a450f5eb5bf1e624afbf70c74d80",
    ),
}
PRECISION_MODEL_FILES = {
    "int8": {
        "onnx/model_int8.onnx": (
            570727094,
            "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
        ),
    },
    "fp16": {
        "onnx/model_fp16.onnx": (
            1136209678,
            "9b26f9185d2d26051f724c9fc3565e5d9614a9dd459b784c806c246232a70fe3",
        ),
    },
}


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def hardware_payload() -> dict[str, Any]:
    total_memory_bytes: int | None = None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total_memory_bytes = int(status.ullTotalPhys)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "total_memory_bytes": total_memory_bytes,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_files(precision: str) -> dict[str, tuple[int, str]]:
    try:
        precision_files = PRECISION_MODEL_FILES[precision]
    except KeyError as error:
        raise ValueError(
            f"重排精度只能是 {sorted(PRECISION_MODEL_FILES)}，实际 {precision!r}"
        ) from error
    return {**COMMON_MODEL_FILES, **precision_files}


def _file_issues(
    model_dir: Path, expected_files: Mapping[str, tuple[int, str]]
) -> list[str]:
    issues: list[str] = []
    for relative_path, (expected_size, expected_sha256) in (
        expected_files.items()
    ):
        path = Path(model_dir) / relative_path
        if not path.is_file():
            issues.append(f"{relative_path} 缺失")
            continue
        if path.stat().st_size != expected_size:
            issues.append(
                f"{relative_path} 大小不符"
                f"（应为 {expected_size}，实际 {path.stat().st_size}）"
            )
            continue
        actual_sha256 = _file_sha256(path)
        if actual_sha256 != expected_sha256:
            issues.append(
                f"{relative_path} SHA-256 不符"
                f"（应为 {expected_sha256}，实际 {actual_sha256}）"
            )
    return issues


def ensure_model_files(
    model_dir: Path = MODEL_DIR,
    *,
    precision: str = "int8",
    download_if_missing: bool = False,
    timeout_seconds: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """按固定修订校验或下载重排模型；摘要不符时绝不投入使用。"""
    model_dir = Path(model_dir)
    expected_files = _expected_files(precision)
    issues = _file_issues(model_dir, expected_files)
    if issues and not download_if_missing:
        command = (
            "python -X utf8 -c \"from myagent.rerank import ensure_model_files; "
            f"ensure_model_files(r'{model_dir}', precision='{precision}', "
            "download_if_missing=True)\""
        )
        raise FileNotFoundError(
            f"重排模型未就绪：{model_dir}；" + "；".join(issues)
            + f"。可重试：{command}"
        )
    if timeout_seconds <= 0:
        raise ValueError("下载超时秒数必须大于 0")
    if issues:
        model_dir.mkdir(parents=True, exist_ok=True)
        for relative_path, (expected_size, expected_sha256) in (
            expected_files.items()
        ):
            destination = model_dir / relative_path
            if (
                destination.is_file()
                and destination.stat().st_size == expected_size
                and _file_sha256(destination) == expected_sha256
            ):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.part"
            )
            query = urllib.parse.urlencode(
                {
                    "Revision": MODEL_REVISION,
                    "FilePath": relative_path,
                }
            )
            request = urllib.request.Request(
                f"{MODEL_SOURCE_BASE}?{query}",
                headers={"User-Agent": "paper-agent-rerank/1"},
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=timeout_seconds
                ) as response, temporary.open("wb") as handle:
                    while block := response.read(1024 * 1024):
                        handle.write(block)
                if temporary.stat().st_size != expected_size:
                    raise ValueError(
                        f"{relative_path} 下载大小不符"
                        f"（应为 {expected_size}，实际 {temporary.stat().st_size}）"
                    )
                actual_sha256 = _file_sha256(temporary)
                if actual_sha256 != expected_sha256:
                    raise ValueError(
                        f"{relative_path} 下载 SHA-256 不符"
                        f"（应为 {expected_sha256}，实际 {actual_sha256}）"
                    )
                os.replace(temporary, destination)
            except (
                OSError,
                urllib.error.URLError,
                TimeoutError,
                ValueError,
            ) as error:
                temporary.unlink(missing_ok=True)
                raise ValueError(
                    f"下载或校验重排模型文件 {relative_path} 失败：{error}。"
                    "确认网络后可重试同一命令；已通过校验的文件不会重复下载。"
                ) from error
        remaining = _file_issues(model_dir, expected_files)
        if remaining:
            raise ValueError("重排模型仍不完整：" + "；".join(remaining))
    return {
        relative_path: {
            "size": expected_size,
            "sha256": expected_sha256,
        }
        for relative_path, (expected_size, expected_sha256) in (
            expected_files.items()
        )
    }


class CrossEncoderReranker:
    """BAAI/bge-reranker-v2-m3 的本地 CPU ONNX Cross-Encoder。"""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        *,
        precision: str = "int8",
        max_length: int = MAX_LENGTH,
        batch_size: int = BATCH_SIZE,
        threads: int = INTRA_OP_THREADS,
        download_if_missing: bool = False,
    ) -> None:
        if max_length < 8:
            raise ValueError("重排最大输入长度至少为 8")
        if batch_size <= 0:
            raise ValueError("重排批大小必须大于 0")
        if threads <= 0:
            raise ValueError("重排 CPU 线程数必须大于 0")
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.max_length = max_length
        self.batch_size = batch_size
        self.threads = threads
        self.files = ensure_model_files(
            self.model_dir,
            precision=precision,
            download_if_missing=download_if_missing,
        )
        tokenizer_path = self.model_dir / "tokenizer.json"
        raw_tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer = raw_tokenizer.compile()
        self.cls_token_id = self.tokenizer.token_to_id("<s>")
        self.pad_token_id = self.tokenizer.token_to_id("<pad>")
        self.sep_token_id = self.tokenizer.token_to_id("</s>")
        if None in {
            self.cls_token_id,
            self.pad_token_id,
            self.sep_token_id,
        }:
            raise ValueError("重排分词器缺少 <s>、<pad> 或 </s>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry(
            "session.intra_op.allow_spinning", "0"
        )
        model_file = next(
            relative_path
            for relative_path in PRECISION_MODEL_FILES[precision]
        )
        self.model_path = self.model_dir / model_file
        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:
            raise ValueError(
                f"重排模型加载失败：{error}。"
                "请核对权重完整性和 ONNX Runtime 版本后重试。"
            ) from error
        self.inputs = [node.name for node in self.session.get_inputs()]
        self.outputs = [node.name for node in self.session.get_outputs()]
        missing_inputs = {"input_ids", "attention_mask"}.difference(
            self.inputs
        )
        if missing_inputs:
            raise ValueError(
                f"重排模型缺少输入：{sorted(missing_inputs)}"
            )
        preferred_outputs = ("logits", "scores", "output")
        self.output_name = next(
            (
                name
                for name in preferred_outputs
                if name in self.outputs
            ),
            self.outputs[0] if self.outputs else "",
        )
        if not self.output_name:
            raise ValueError("重排模型没有可读取的输出")
        self.identity = {
            "model": MODEL_NAME,
            "conversion_repository": MODEL_REPOSITORY,
            "revision": MODEL_REVISION,
            "precision": precision,
            "files": self.files,
            "max_length": max_length,
            "batch_size": batch_size,
            "threads": threads,
            "input_format": INPUT_FORMAT,
            "truncation": TRUNCATION_RULE,
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "score_semantics": "raw logits; higher is more relevant",
        }
        self.cache_identity = {
            "model": MODEL_NAME,
            "conversion_repository": MODEL_REPOSITORY,
            "revision": MODEL_REVISION,
            "precision": precision,
            "files": self.files,
            "max_length": max_length,
            "batch_size": batch_size,
            "input_format": INPUT_FORMAT,
            "truncation": TRUNCATION_RULE,
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
            "inputs": self.inputs,
            "score_semantics": "raw logits; higher is more relevant",
        }
        self.warmup_report: dict[str, Any] | None = None

    def warmup(self) -> dict[str, Any]:
        started = time.perf_counter_ns()
        result = self.score_pairs(
            [
                {
                    "query": "warmup query",
                    "text": "warmup evidence text",
                }
            ]
        )
        report = {
            "pairs": 1,
            "elapsed_ms": (
                time.perf_counter_ns() - started
            ) / 1_000_000,
            "input_tokens": (
                result["token_records"][0]["input_tokens"]
                if result["token_records"]
                else None
            ),
            "score": result["scores"][0],
        }
        self.warmup_report = report
        return report

    def _encode_ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def tokenize_pair(self, query: str, document: str) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("重排查询不能为空")
        if not isinstance(document, str) or not document.strip():
            raise ValueError("重排证据正文不能为空")
        query_ids = self._encode_ids(query)
        document_ids = self._encode_ids(document)
        special_count = 4
        capacity = self.max_length - special_count
        query_kept_count = min(len(query_ids), capacity)
        remaining = capacity - query_kept_count
        document_kept_count = min(len(document_ids), remaining)
        query_kept = query_ids[:query_kept_count]
        document_kept = document_ids[:document_kept_count]
        dropped_query = len(query_ids) - len(query_kept)
        dropped_document = len(document_ids) - len(document_kept)
        if dropped_query and dropped_document:
            truncated_side = "both"
        elif dropped_query:
            truncated_side = "query"
        elif dropped_document:
            truncated_side = "document"
        else:
            truncated_side = None
        dropped_tokens = dropped_query + dropped_document
        if dropped_query:
            first_dropped_position = len(query_kept)
        elif dropped_document:
            first_dropped_position = len(document_kept)
        else:
            first_dropped_position = None
        ids = (
            [int(self.cls_token_id)]
            + query_kept
            + [int(self.sep_token_id), int(self.sep_token_id)]
            + document_kept
            + [int(self.sep_token_id)]
        )
        if len(ids) > self.max_length:
            raise AssertionError("重排截断后仍超过最大长度")
        record = {
            "query_tokens": len(query_ids),
            "document_tokens": len(document_ids),
            "original_tokens": len(query_ids) + len(document_ids),
            "input_tokens": len(ids),
            "kept_query_tokens": len(query_kept),
            "kept_document_tokens": len(document_kept),
            "truncated_query_tokens": dropped_query,
            "truncated_document_tokens": dropped_document,
            "truncated_tokens": dropped_tokens,
            "truncated_side": truncated_side,
            "first_dropped_position": first_dropped_position,
            "truncation_positions": {
                "query": (
                    len(query_kept) if dropped_query else None
                ),
                "document": (
                    len(document_kept) if dropped_document else None
                ),
            },
        }
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "type_ids": [0] * len(ids),
            "record": record,
        }

    def score_pairs(self, pairs: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(pairs, list):
            raise ValueError("配对输入必须是列表")
        features = [
            self.tokenize_pair(str(pair["query"]), str(pair["text"]))
            for pair in pairs
        ]
        records = [feature["record"] for feature in features]
        scores: list[float] = []
        for start in range(0, len(features), self.batch_size):
            batch = features[start:start + self.batch_size]
            width = max(len(item["input_ids"]) for item in batch)
            input_ids = np.full(
                (len(batch), width),
                int(self.pad_token_id),
                dtype=np.int64,
            )
            attention_mask = np.zeros(
                (len(batch), width), dtype=np.int64
            )
            type_ids = np.zeros((len(batch), width), dtype=np.int64)
            for row, item in enumerate(batch):
                length = len(item["input_ids"])
                input_ids[row, :length] = item["input_ids"]
                attention_mask[row, :length] = item["attention_mask"]
                type_ids[row, :length] = item["type_ids"]
            feed = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = type_ids
            try:
                raw = self.session.run([self.output_name], feed)[0]
            except Exception as error:
                raise ValueError(
                    f"重排推理失败：{error}。可用同一候选快照重试。"
                ) from error
            output = np.asarray(raw)
            if output.ndim == 1:
                batch_scores = output
            elif output.ndim == 2 and output.shape[1] == 1:
                batch_scores = output[:, 0]
            elif (
                output.ndim == 2
                and output.shape[0] == 1
                and output.shape[1] == len(batch)
            ):
                batch_scores = output[0, :]
            else:
                raise ValueError(
                    f"重排输出形状异常：{output.shape}，"
                    "期望每对得到一个原始相关性分数。"
                )
            if len(batch_scores) != len(batch):
                raise ValueError("重排输出条数与输入配对数不一致")
            for value in batch_scores.tolist():
                score = float(value)
                if not math.isfinite(score):
                    raise ValueError("重排模型返回了非有限分数")
                scores.append(score)
        return {
            "scores": scores,
            "token_records": records,
            "batch_size": self.batch_size,
            "actual_max_length": max(
                (record["input_tokens"] for record in records), default=0
            ),
            "truncated_count": sum(
                1
                for record in records
                if record["truncated_tokens"] > 0
            ),
        }


class PairScoreCache:
    """按完整配对身份保存原始有效分数；失败与非有限值永不写入。"""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        *,
        cache_identity: Mapping[str, Any],
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_identity = dict(cache_identity)
        self.identity_sha256 = canonical_sha256(
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "cache_identity": self.cache_identity,
            }
        )
        self.path = self.cache_dir / "scores.sqlite3"
        try:
            self.connection = sqlite3.connect(self.path)
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_scores (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    model_identity_sha256 TEXT NOT NULL,
                    score REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self.connection.commit()
        except sqlite3.DatabaseError as error:
            raise ValueError(
                f"重排分数缓存损坏或不可用：{self.path}。"
                "请确认该路径可写，或清理损坏缓存后重试。"
            ) from error

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "PairScoreCache":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def key(
        self,
        *,
        query: str,
        chunk_id: str,
        text_sha256: str,
    ) -> str:
        if not query.strip():
            raise ValueError("重排查询不能为空")
        if not chunk_id.strip():
            raise ValueError("重排块 ID 不能为空")
        if len(text_sha256) != 64:
            raise ValueError("重排正文字段指纹必须是 SHA-256")
        return canonical_sha256(
            {
                "cache_key_version": CACHE_SCHEMA_VERSION,
                "query": query,
                "chunk_id": chunk_id,
                "text_sha256": text_sha256,
                "model_identity_sha256": self.identity_sha256,
            }
        )

    def lookup(
        self,
        *,
        query: str,
        chunk_id: str,
        text_sha256: str,
    ) -> float | None:
        key = self.key(
            query=query,
            chunk_id=chunk_id,
            text_sha256=text_sha256,
        )
        row = self.connection.execute(
            "SELECT score FROM pair_scores WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        score = float(row[0])
        if not math.isfinite(score):
            self.connection.execute(
                "DELETE FROM pair_scores WHERE cache_key = ?",
                (key,),
            )
            self.connection.commit()
            return None
        return score

    def store(
        self,
        *,
        query: str,
        chunk_id: str,
        text_sha256: str,
        score: float,
    ) -> None:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("只能缓存数值型重排分数")
        numeric_score = float(score)
        if not math.isfinite(numeric_score):
            raise ValueError("非有限重排分数不能写入缓存")
        key = self.key(
            query=query,
            chunk_id=chunk_id,
            text_sha256=text_sha256,
        )
        created_at = datetime.now(timezone.utc).isoformat()
        self.connection.execute(
            """
            INSERT OR REPLACE INTO pair_scores (
                cache_key,
                query,
                chunk_id,
                text_sha256,
                model_identity_sha256,
                score,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                query,
                chunk_id,
                text_sha256,
                self.identity_sha256,
                numeric_score,
                created_at,
            ),
        )
        self.connection.commit()
