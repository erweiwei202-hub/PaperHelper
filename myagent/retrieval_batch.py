"""可续跑的固定查询检索批次，先支持 P1 BM25 基线。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from myagent.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    search_bm25,
)
from myagent.chunking import DEFAULT_CONFIG_PATH as DEFAULT_CHUNK_CONFIG_PATH
from myagent.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.corpus import (
    DEFAULT_METADATA_PATH,
    DEFAULT_TEXT_DIR,
    PROJECT_ROOT,
)
from myagent.query_rewrite import PROTOCOL as P2_PROTOCOL
from myagent.query_rewrite import build_visible_input
from myagent.runtime import runtime_payload


SCHEMA_VERSION = 1
RUNNER_VERSION = "retrieval-batch-bm25-v1"
CANDIDATE_DEPTH = 20
FINAL_DEPTH = 5
DEFAULT_QUESTIONS_DIR = PROJECT_ROOT / "data" / "retrieval"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "retrieval"
_QUESTION_ID_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)-(?P<number>\d+)$")
_QUESTION_FILE_RE = re.compile(r"^[A-Za-z]+-\d+\.json$")
_SUCCESS_STATES = {"completed", "completed_empty"}
_BM25_IMPLEMENTATION_PATH = Path(search_bm25.__code__.co_filename)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_size(path: Path) -> int | None:
    try:
        return Path(path).stat().st_size
    except OSError:
        return None


def _text_tree_sha256(text_dir: Path) -> str | None:
    text_dir = Path(text_dir)
    if not text_dir.is_dir():
        return None
    files = sorted(
        (path.relative_to(text_dir).as_posix(), path)
        for path in text_dir.rglob("*.txt")
        if path.is_file()
    )
    payload = [
        (relative_path, _file_sha256(path))
        for relative_path, path in files
    ]
    return _canonical_sha256(payload)


def _code_version() -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return {"revision": "unknown", "dirty": None}
    return {
        "revision": (
            revision.stdout.strip()
            if revision.returncode == 0
            else "unknown"
        ),
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{description}必须是 JSON 对象：{path}")
    return payload


def _question_id_key(question_id: str) -> tuple[Any, ...]:
    match = _QUESTION_ID_RE.fullmatch(question_id)
    if match:
        return (
            match.group("prefix"),
            int(match.group("number")),
            question_id,
        )
    return (question_id, -1, question_id)


def _in_id_range(
    question_id: str,
    from_id: str | None,
    to_id: str | None,
) -> bool:
    key = _question_id_key(question_id)
    if from_id is not None and key < _question_id_key(from_id):
        return False
    if to_id is not None and key > _question_id_key(to_id):
        return False
    return True


def load_batch_questions(
    questions_dir: Path,
    *,
    split: str,
    from_id: str | None = None,
    to_id: str | None = None,
) -> list[dict[str, Any]]:
    questions_dir = Path(questions_dir)
    if not questions_dir.is_dir():
        raise FileNotFoundError(f"题库目录不存在：{questions_dir}")
    normalized_split = split.strip().lower()
    if not normalized_split:
        raise ValueError("题库划分不能为空")

    questions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in sorted(questions_dir.rglob("*.json")):
        if not _QUESTION_FILE_RE.fullmatch(path.name):
            continue
        payload = _read_json_object(path, "题目文件")
        question_id = str(payload.get("id", "")).strip()
        question_split = str(payload.get("split", "")).strip().lower()
        if not question_id:
            raise ValueError(f"题目文件缺少 id：{path}")
        if question_id in seen_ids:
            raise ValueError(f"题号重复：{question_id}")
        seen_ids.add(question_id)
        if question_split != normalized_split:
            continue
        if not _in_id_range(question_id, from_id, to_id):
            continue
        standalone_query = payload.get("standalone_query")
        if not isinstance(standalone_query, str) or not standalone_query.strip():
            raise ValueError(f"题目缺少独立查询 standalone_query：{path}")
        annotation = payload.get("annotation")
        annotation_version = (
            annotation.get("version")
            if isinstance(annotation, dict)
            else None
        )
        question_version = payload.get(
            "version", annotation_version if annotation_version is not None else 1
        )
        questions.append(
            {
                "id": question_id,
                "split": question_split,
                "standalone_query": standalone_query,
                "question_version": question_version,
                "source_path": path,
            }
        )

    questions.sort(key=lambda item: _question_id_key(item["id"]))
    if not questions:
        raise ValueError(
            f"没有符合条件的 {normalized_split} 题目"
            f"（from={from_id or '起始'}，to={to_id or '末尾'}）"
        )
    return questions


def _resource_identity(
    *,
    config_path: Path,
    index_path: Path,
    manifest_path: Path,
    chunks_path: Path,
    chunks_manifest_path: Path,
    chunk_config_path: Path,
    metadata_path: Path,
    text_dir: Path,
) -> dict[str, Any]:
    manifest_payload: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest_payload = _read_json_object(manifest_path, "BM25 索引清单")
        except ValueError:
            manifest_payload = None

    index_manifest = manifest_payload or {}
    config = index_manifest.get("config") if isinstance(
        index_manifest.get("config"), dict
    ) else {}
    corpus = index_manifest.get("corpus") if isinstance(
        index_manifest.get("corpus"), dict
    ) else {}
    index = index_manifest.get("index") if isinstance(
        index_manifest.get("index"), dict
    ) else {}
    return {
        "bm25_manifest_path": str(manifest_path),
        "bm25_manifest_sha256": _file_sha256(manifest_path),
        "index_path": str(index_path),
        "index_size_bytes": index.get("index_size_bytes")
        or _file_size(index_path),
        "index_file_sha256": _file_sha256(index_path),
        "index_fingerprint_sha256": index.get("fingerprint_sha256"),
        "config_path": str(config_path),
        "config_sha256": config.get("sha256") or _file_sha256(config_path),
        "config_file_sha256": _file_sha256(config_path),
        "chunks_path": str(chunks_path),
        "chunks_sha256": corpus.get("chunks_sha256")
        or _file_sha256(chunks_path),
        "chunks_file_sha256": _file_sha256(chunks_path),
        "chunks_manifest_path": str(chunks_manifest_path),
        "chunks_manifest_sha256": _file_sha256(chunks_manifest_path),
        "chunks_manifest_file_sha256": _file_sha256(
            chunks_manifest_path
        ),
        "chunk_config_path": str(chunk_config_path),
        "chunk_config_sha256": _file_sha256(chunk_config_path),
        "chunk_config_file_sha256": _file_sha256(chunk_config_path),
        "corpus_fingerprint_sha256": corpus.get(
            "corpus_fingerprint_sha256"
        ),
        "paper_count": corpus.get("paper_count"),
        "chunk_count": corpus.get("chunk_count"),
        "metadata_path": str(metadata_path),
        "metadata_sha256": _file_sha256(metadata_path),
        "metadata_file_sha256": _file_sha256(metadata_path),
        "text_dir": str(text_dir),
        "text_tree_sha256": _text_tree_sha256(text_dir),
    }


def _load_p2_snapshots(
    rewrite_run_dir: Path,
    questions: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """读取并核对 P2 快照；单题缺失只让该题的 P2 检索失败。"""
    rewrite_run_dir = Path(rewrite_run_dir)
    summary_path = rewrite_run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"P2 改写批次摘要不存在：{summary_path}")
    summary = _read_json_object(summary_path, "P2 改写批次摘要")
    if summary.get("protocol") != P2_PROTOCOL:
        raise ValueError("改写批次不是 P2 协议")
    rewrite_identity = {
        "run_id": summary.get("run_id"),
        "run_version": summary.get("run_version"),
        "model": summary.get("model"),
        "prompt_version": summary.get("prompt_version"),
        "prompt_sha256": summary.get("prompt_sha256"),
    }
    snapshots: dict[str, dict[str, Any]] = {}
    for question in questions:
        question_id = question["id"]
        path = rewrite_run_dir / "questions" / f"{question_id}.json"
        failure = {
            "available": False,
            "query": None,
            "snapshot": None,
            "error_type": "rewrite_unavailable",
            "error": "",
        }
        if not path.is_file():
            failure["error"] = f"缺少 P2 快照：{path}"
            snapshots[question_id] = failure
            continue
        try:
            payload = _read_json_object(path, "P2 查询快照")
            source_payload = _read_json_object(
                question["source_path"], "题目文件"
            )
            expected_visible = build_visible_input(source_payload)
            expected_visible_sha256 = _canonical_sha256(expected_visible)
        except (OSError, ValueError, TypeError) as error:
            failure["error"] = f"{type(error).__name__}: {error}"
            snapshots[question_id] = failure
            continue

        if payload.get("status") != "completed":
            failure["error"] = (
                f"P2 快照未成功：{payload.get('error_kind') or 'unknown'}"
            )
            snapshots[question_id] = failure
            continue
        expected_checks = (
            payload.get("protocol") == P2_PROTOCOL,
            payload.get("question_id") == question_id,
            payload.get("question_version")
            == question["question_version"],
            payload.get("visible_input") == expected_visible,
            payload.get("visible_input_sha256") == expected_visible_sha256,
            payload.get("model") == summary.get("model", {}).get("model"),
            payload.get("model_identity") == summary.get("model"),
            payload.get("prompt_version") == summary.get("prompt_version"),
            payload.get("prompt_sha256") == summary.get("prompt_sha256"),
        )
        query = payload.get("query")
        if (
            not all(expected_checks)
            or not isinstance(query, str)
            or not query.strip()
        ):
            failure["error"] = "P2 快照与当前题目、模型或提示词版本不一致"
            snapshots[question_id] = failure
            continue

        snapshots[question_id] = {
            "available": True,
            "query": query,
            "snapshot": {
                "path": str(path),
                "sha256": _file_sha256(path),
                "run_id": payload.get("run_id"),
                "run_version": payload.get("run_version"),
                "question_id": payload.get("question_id"),
                "question_version": payload.get("question_version"),
                "visible_input_sha256": payload.get(
                    "visible_input_sha256"
                ),
                "model": payload.get("model"),
                "model_identity": payload.get("model_identity"),
                "prompt_version": payload.get("prompt_version"),
                "prompt_sha256": payload.get("prompt_sha256"),
                "attempt": payload.get("attempt"),
            },
            "error_type": None,
            "error": None,
        }
    return snapshots, rewrite_identity


def _run_identity(
    questions: Sequence[dict[str, Any]],
    resources: dict[str, Any],
    *,
    protocol: str = "P1",
    rewrite_identity: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    if protocol == "P1":
        question_snapshot = [
            {
                "id": question["id"],
                "split": question["split"],
                "standalone_query": question["standalone_query"],
                "question_version": question["question_version"],
            }
            for question in questions
        ]
    else:
        question_snapshot = [
            {
                "id": question["id"],
                "split": question["split"],
                "question_version": question["question_version"],
            }
            for question in questions
        ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "protocol": protocol,
        "method": "bm25",
        "question_snapshot": question_snapshot,
        "resources": resources,
    }
    if protocol == "P2":
        payload["rewrite"] = rewrite_identity
    digest = _canonical_sha256(payload)
    return f"{protocol.lower()}-bm25-{digest[:12]}", digest, _canonical_sha256(
        question_snapshot
    )


def _classify_error(error: Exception) -> str:
    message = str(error).lower()
    if "stale" in message or "过期" in message:
        return "stale_index"
    if "incompatible" in message or "不兼容" in message or "损坏" in message:
        return "index_error"
    if isinstance(error, (FileNotFoundError, KeyError, TypeError)):
        return "configuration_error"
    if isinstance(error, sqlite3.Error):
        return "index_error"
    return "execution_error"


def _candidate_payload(hit: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": hit["chunk_id"],
        "paper_id": hit["paper_id"],
        "title": hit["title"],
        "section": hit["section"],
        "section_heading_line": hit.get("section_heading_line"),
        "line_start": hit["line_start"],
        "line_end": hit["line_end"],
        "char_start": hit["char_start"],
        "char_end": hit["char_end"],
        "text_sha256": hit["text_sha256"],
        "text_chars": hit["text_chars"],
        "source_path": hit["source_path"],
        "snippet": hit["snippet"],
        "score": hit["score"],
        "raw_bm25": hit["raw_bm25"],
    }


def _result_matches_question(
    payload: dict[str, Any],
    *,
    run_version: str,
    question: dict[str, Any],
    protocol: str = "P1",
    query: str | None = None,
    query_source: str = "standalone_query",
    rewrite_snapshot_sha256: str | None = None,
) -> bool:
    if query is None:
        query = question["standalone_query"]
    return (
        payload.get("run_version") == run_version
        and payload.get("protocol") == protocol
        and payload.get("question_id") == question["id"]
        and payload.get("query") == query
        and payload.get("query_source") == query_source
        and (
            (payload.get("rewrite_snapshot") or {}).get("sha256")
            == rewrite_snapshot_sha256
        )
        and payload.get("status") in _SUCCESS_STATES
    )


def _append_attempt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
        handle.write("\n")


def _read_attempt_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        question_id = payload.get("question_id")
        if isinstance(question_id, str):
            counts[question_id] += 1
    return counts


def _summary_payload(
    *,
    run_id: str,
    run_version: str,
    question_set_sha256: str,
    questions: Sequence[dict[str, Any]],
    resources: dict[str, Any],
    selection: dict[str, Any],
    run_dir: Path,
    processed_this_run: int,
    reused_this_run: int,
    protocol: str = "P1",
    rewrite_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    statuses: dict[str, str] = {}
    entries: list[dict[str, Any]] = []
    elapsed_values: list[float] = []
    for question in questions:
        question_id = question["id"]
        result_path = run_dir / "questions" / f"{question_id}.json"
        if not result_path.is_file():
            statuses[question_id] = "pending"
            entries.append(
                {
                    "question_id": question_id,
                    "status": "pending",
                    "error_type": None,
                    "result_path": str(result_path),
                }
            )
            continue
        try:
            payload = _read_json_object(result_path, "题目运行结果")
        except (OSError, ValueError):
            statuses[question_id] = "failed"
            entries.append(
                {
                    "question_id": question_id,
                    "status": "failed",
                    "error_type": "corrupt_result",
                    "result_path": str(result_path),
                }
            )
            continue
        status = str(payload.get("status", "failed"))
        statuses[question_id] = status
        elapsed = payload.get("elapsed_ms")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            elapsed_values.append(float(elapsed))
        entries.append(
            {
                "question_id": question_id,
                "status": status,
                "error_type": payload.get("error_type"),
                "result_path": str(result_path),
            }
        )

    counts = Counter(statuses.values())
    completed = counts["completed"]
    empty = counts["completed_empty"]
    failed = counts["failed"] + counts.get("corrupt_result", 0)
    pending = counts["pending"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "run_id": run_id,
        "run_version": run_version,
        "protocol": protocol,
        "method": "bm25",
        "query_source": (
            "standalone_query" if protocol == "P1" else "auto_rewrite"
        ),
        "candidate_depth": CANDIDATE_DEPTH,
        "final_depth": FINAL_DEPTH,
        "question_set_sha256": question_set_sha256,
        "selection": selection,
        "planned": len(questions),
        "planned_question_ids": [question["id"] for question in questions],
        "completed": completed,
        "empty": empty,
        "failed": failed,
        "pending": pending,
        "finished": completed + empty,
        "processed_this_run": processed_this_run,
        "reused_this_run": reused_this_run,
        "status": "complete" if failed == 0 and pending == 0 else "incomplete",
        "index_version": {
            key: resources.get(key)
            for key in (
                "index_fingerprint_sha256",
                "config_sha256",
                "chunks_sha256",
                "corpus_fingerprint_sha256",
                "index_file_sha256",
                "bm25_manifest_sha256",
            )
        },
        "corpus_version": {
            "fingerprint_sha256": resources.get(
                "corpus_fingerprint_sha256"
            ),
            "chunks_sha256": resources.get("chunks_sha256"),
            "chunks_manifest_sha256": resources.get(
                "chunks_manifest_sha256"
            ),
            "chunk_config_sha256": resources.get("chunk_config_sha256"),
            "metadata_sha256": resources.get("metadata_sha256"),
            "text_tree_sha256": resources.get("text_tree_sha256"),
            "paper_count": resources.get("paper_count"),
            "chunk_count": resources.get("chunk_count"),
        },
        "code_version": resources.get("code_version"),
        "implementation_sha256": resources.get("implementation_sha256"),
        "index_size_bytes": resources.get("index_size_bytes"),
        "runtime": runtime_payload(elapsed_values),
        "questions": entries,
    }
    if protocol == "P2":
        summary["rewrite"] = rewrite_identity
    return summary


def run_bm25_batch(
    *,
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    split: str,
    from_id: str | None = None,
    to_id: str | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config_path: Path = DEFAULT_BM25_CONFIG_PATH,
    index_path: Path = DEFAULT_BM25_INDEX_PATH,
    manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    chunk_config_path: Path = DEFAULT_CHUNK_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    protocol: str = "P1",
    rewrite_run_dir: Path | None = None,
) -> dict[str, Any]:
    normalized_protocol = protocol.strip().upper()
    if normalized_protocol not in {"P1", "P2"}:
        raise ValueError("检索协议只能是 P1 或 P2")
    questions = load_batch_questions(
        Path(questions_dir),
        split=split,
        from_id=from_id,
        to_id=to_id,
    )
    snapshots: dict[str, dict[str, Any]] = {}
    rewrite_identity: dict[str, Any] | None = None
    if normalized_protocol == "P2":
        if rewrite_run_dir is None:
            raise ValueError("P2 检索必须指定 rewrite_run_dir")
        snapshots, rewrite_identity = _load_p2_snapshots(
            Path(rewrite_run_dir), questions
        )
    plans: dict[str, dict[str, Any]] = {}
    for question in questions:
        if normalized_protocol == "P1":
            plans[question["id"]] = {
                "available": True,
                "query": question["standalone_query"],
                "query_source": "standalone_query",
                "rewrite_snapshot": None,
                "rewrite_error_type": None,
                "rewrite_error": None,
            }
        else:
            snapshot = snapshots[question["id"]]
            plans[question["id"]] = {
                "available": snapshot["available"],
                "query": snapshot["query"],
                "query_source": "auto_rewrite",
                "rewrite_snapshot": snapshot["snapshot"],
                "rewrite_error_type": snapshot["error_type"],
                "rewrite_error": snapshot["error"],
            }
    resources = _resource_identity(
        config_path=Path(config_path),
        index_path=Path(index_path),
        manifest_path=Path(manifest_path),
        chunks_path=Path(chunks_path),
        chunks_manifest_path=Path(chunks_manifest_path),
        chunk_config_path=Path(chunk_config_path),
        metadata_path=Path(metadata_path),
        text_dir=Path(text_dir),
    )
    resources["code_version"] = _code_version()
    resources["implementation_sha256"] = _canonical_sha256(
        [
            _file_sha256(Path(__file__)),
            _file_sha256(_BM25_IMPLEMENTATION_PATH),
        ]
    )
    run_id, run_version, question_set_sha256 = _run_identity(
        questions,
        resources,
        protocol=normalized_protocol,
        rewrite_identity=rewrite_identity,
    )
    selection = {
        "questions_dir": str(Path(questions_dir)),
        "split": split.strip().lower(),
        "from_id": from_id,
        "to_id": to_id,
        "protocol": normalized_protocol,
        "rewrite_run_dir": (
            str(Path(rewrite_run_dir)) if rewrite_run_dir is not None else None
        ),
    }
    run_dir = Path(output_dir) / run_id
    questions_output_dir = run_dir / "questions"
    questions_output_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = run_dir / "attempts.jsonl"
    attempt_counts = _read_attempt_counts(attempts_path)

    processed = 0
    reused = 0
    for question in questions:
        plan = plans[question["id"]]
        rewrite_snapshot = plan["rewrite_snapshot"]
        rewrite_snapshot_sha256 = (
            rewrite_snapshot.get("sha256")
            if isinstance(rewrite_snapshot, dict)
            else None
        )
        result_path = questions_output_dir / f"{question['id']}.json"
        if result_path.is_file():
            try:
                existing = _read_json_object(result_path, "题目运行结果")
            except (OSError, ValueError):
                existing = None
            if existing is not None and _result_matches_question(
                existing,
                run_version=run_version,
                question=question,
                protocol=normalized_protocol,
                query=plan["query"],
                query_source=plan["query_source"],
                rewrite_snapshot_sha256=rewrite_snapshot_sha256,
            ):
                reused += 1
                continue

        processed += 1
        attempt_number = attempt_counts[question["id"]] + 1
        attempt_counts[question["id"]] += 1
        started = time.perf_counter_ns()
        base_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "run_id": run_id,
            "run_version": run_version,
            "protocol": normalized_protocol,
            "method": "bm25",
            "question_id": question["id"],
            "split": question["split"],
            "question_version": question["question_version"],
            "question_source_path": str(question["source_path"]),
            "query": plan["query"],
            "query_source": plan["query_source"],
            "candidate_depth": CANDIDATE_DEPTH,
            "final_depth": FINAL_DEPTH,
            "attempt": attempt_number,
            "index_version": {
                key: resources.get(key)
                for key in (
                    "index_fingerprint_sha256",
                    "config_sha256",
                    "chunks_sha256",
                    "corpus_fingerprint_sha256",
                    "index_file_sha256",
                    "bm25_manifest_sha256",
                )
            },
            "corpus_version": {
                "fingerprint_sha256": resources.get(
                    "corpus_fingerprint_sha256"
                ),
                "chunks_sha256": resources.get("chunks_sha256"),
                "chunks_manifest_sha256": resources.get(
                    "chunks_manifest_sha256"
                ),
                "chunk_config_sha256": resources.get(
                    "chunk_config_sha256"
                ),
                "metadata_sha256": resources.get("metadata_sha256"),
                "text_tree_sha256": resources.get("text_tree_sha256"),
                "paper_count": resources.get("paper_count"),
                "chunk_count": resources.get("chunk_count"),
            },
        }
        if normalized_protocol == "P2":
            base_payload["rewrite_snapshot"] = rewrite_snapshot
        if not plan["available"]:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            base_payload.update(
                {
                    "status": "failed",
                    "error_type": plan["rewrite_error_type"],
                    "error": plan["rewrite_error"],
                    "candidate_count": 0,
                    "candidates": [],
                    "direct_top5": [],
                    "elapsed_ms": elapsed_ms,
                }
            )
        else:
            try:
                search_result = search_bm25(
                    plan["query"],
                    limit=CANDIDATE_DEPTH,
                    config_path=Path(config_path),
                    index_path=Path(index_path),
                    manifest_path=Path(manifest_path),
                    chunks_path=Path(chunks_path),
                    chunks_manifest_path=Path(chunks_manifest_path),
                    chunk_config_path=Path(chunk_config_path),
                    metadata_path=Path(metadata_path),
                    text_dir=Path(text_dir),
                )
                hits = search_result["hits"]
                chunk_ids = [hit["chunk_id"] for hit in hits]
                if len(chunk_ids) != len(set(chunk_ids)):
                    raise ValueError("BM25 返回了重复块 ID")
                candidates = [
                    _candidate_payload(hit, rank)
                    for rank, hit in enumerate(
                        hits[:CANDIDATE_DEPTH], start=1
                    )
                ]
                status = "completed" if candidates else "completed_empty"
                elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
                base_payload.update(
                    {
                        "status": status,
                        "error_type": None,
                        "error": None,
                        "candidate_count": len(candidates),
                        "candidates": candidates,
                        "direct_top5": candidates[:FINAL_DEPTH],
                        "elapsed_ms": elapsed_ms,
                        "tokens": search_result["tokens"],
                        "fts_query": search_result["fts_query"],
                        "tie_breaking": search_result["tie_breaking"],
                        "index_version": {
                            **base_payload["index_version"],
                            "fingerprint_sha256": search_result[
                                "index_fingerprint_sha256"
                            ],
                            "config_sha256": search_result["config_sha256"],
                            "corpus_fingerprint_sha256": search_result[
                                "corpus_fingerprint_sha256"
                            ],
                        },
                    }
                )
            except Exception as error:
                elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1_000_000
                base_payload.update(
                    {
                        "status": "failed",
                        "error_type": _classify_error(error),
                        "error": f"{type(error).__name__}: {error}",
                        "candidate_count": 0,
                        "candidates": [],
                        "direct_top5": [],
                        "elapsed_ms": elapsed_ms,
                    }
                )

        _append_attempt(
            attempts_path,
            {
                "run_id": run_id,
                "question_id": question["id"],
                "attempt": attempt_number,
                "status": base_payload["status"],
                "error_type": base_payload["error_type"],
                "error": base_payload["error"],
                "elapsed_ms": base_payload["elapsed_ms"],
            },
        )
        _atomic_write_json(result_path, base_payload)
        _atomic_write_json(
            run_dir / "summary.json",
            _summary_payload(
                run_id=run_id,
                run_version=run_version,
                question_set_sha256=question_set_sha256,
                questions=questions,
                resources=resources,
                selection=selection,
                run_dir=run_dir,
                processed_this_run=processed,
                reused_this_run=reused,
                protocol=normalized_protocol,
                rewrite_identity=rewrite_identity,
            ),
        )

    summary = _summary_payload(
        run_id=run_id,
        run_version=run_version,
        question_set_sha256=question_set_sha256,
        questions=questions,
        resources=resources,
        selection=selection,
        run_dir=run_dir,
        processed_this_run=processed,
        reused_this_run=reused,
        protocol=normalized_protocol,
        rewrite_identity=rewrite_identity,
    )
    _atomic_write_json(run_dir / "summary.json", summary)
    return {**summary, "run_dir": str(run_dir)}


def format_batch_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"批次运行：{summary['run_id']}",
        f"运行版本：{summary['run_version']}",
        (
            f"计划 {summary['planned']} 题，完成 {summary['completed']}，"
            f"空结果 {summary['empty']}，失败 {summary['failed']}，"
            f"待补 {summary['pending']}；本次处理 "
            f"{summary['processed_this_run']}，复用 "
            f"{summary['reused_this_run']}"
        ),
        f"汇总文件：{Path(summary['run_dir']) / 'summary.json'}",
    ]
    for entry in summary["questions"]:
        line = f"{entry['question_id']}：{entry['status']}"
        if entry.get("error_type"):
            line += f"（{entry['error_type']}）"
        lines.append(line)
        result_path = Path(entry["result_path"])
        if entry["status"] not in _SUCCESS_STATES or not result_path.is_file():
            continue
        result = _read_json_object(result_path, "题目运行结果")
        for candidate in result.get("direct_top5", []):
            snippet = " ".join(str(candidate.get("snippet", "")).split())
            if len(snippet) > 120:
                snippet = snippet[:120] + "…"
            lines.append(
                f"  {candidate['rank']}. {candidate['chunk_id']} "
                f"({candidate['paper_id']} 第 {candidate['line_start']}-"
                f"{candidate['line_end']} 行，score={candidate['score']:.6f})"
            )
            if snippet:
                lines.append(f"     {snippet}")
    return "\n".join(lines)
