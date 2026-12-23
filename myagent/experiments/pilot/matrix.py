"""12 道试验题的 144 组合对账与全流程验收报告。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from myagent.review_common import (
    canonical_sha256 as _canonical_sha256,
    read_json_object,
)
from myagent.scoring_report import (
    SUCCESS_EXECUTION_STATUSES,
    _load_annotations,
    build_retrieval_report,
    load_question_catalog,
)


SCHEMA_VERSION = 1
REPORT_VERSION = "pilot-matrix-report-v1"
PROTOCOLS = ("P1", "P2")
BASE_METHODS = ("bm25", "dense", "hybrid")
CONFIG_COUNT = 12
QUESTION_COUNT = 12
PLANNED_COMBINATIONS = CONFIG_COUNT * QUESTION_COUNT
CALIBRATION_QUESTIONS = ("DEV-001",)
CANDIDATE_DEPTH = 20
FINAL_DEPTH = 5
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_SEARCH_PAIRS_PER_QUESTION = 80
MAX_RETRIEVAL_SOURCE_PAIRS = 960


def _input_identity(
    inputs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "run_id": item.get("run_id"),
            "run_version": item.get("run_version"),
            "summary_sha256": item.get("summary_sha256"),
            "result_sha256": item.get("result_sha256"),
        }
        for item in inputs
    ]


def _annotation_identity(
    annotation: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "version": annotation.get("version"),
        "pool_version": annotation.get("pool_version"),
        "content_sha256": annotation.get("content_sha256"),
        "actual_human_reviewed_pairs": annotation.get(
            "actual_human_reviewed_pairs"
        ),
        "ai_accepted_pairs": annotation.get("ai_accepted_pairs"),
        "user_waived_ai_pairs": annotation.get(
            "user_waived_ai_pairs"
        ),
        "user_ai_waiver": annotation.get("user_ai_waiver"),
        "ai_agent_adjudicated_pairs": annotation.get(
            "ai_agent_adjudicated_pairs"
        ),
        "ai_agent_screen_accepted_pairs": annotation.get(
            "ai_agent_screen_accepted_pairs"
        ),
        "ai_evidence_review_pairs": annotation.get(
            "ai_evidence_review_pairs"
        ),
        "user_confirmed_case_pairs": annotation.get(
            "user_confirmed_case_pairs"
        ),
        "ai_agent_labeled_pairs": annotation.get(
            "ai_agent_labeled_pairs"
        ),
        "ai_agent_labeling": annotation.get("ai_agent_labeling"),
    }


def _candidate_pool_identity(
    candidate_pool: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if candidate_pool is None:
        return None
    return {
        key: value
        for key, value in candidate_pool.items()
        if key not in {"pool_path", "manifest_path"}
    }


def _read_json(path: Path, description: str) -> dict[str, Any]:
    return read_json_object(Path(path), description)


def _atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _config_code(protocol: str, method: str) -> str:
    base_method = method.removesuffix("_rerank")
    codes = {"bm25": "B", "dense": "D", "hybrid": "H"}
    if base_method not in codes:
        raise ValueError(f"未知检索方法：{method}")
    suffix = "R" if method.endswith("_rerank") else ""
    return f"{protocol}-{codes[base_method]}{suffix}"


def _normalized_method(method: Any) -> tuple[str, bool]:
    value = str(method or "")
    rerank = value.endswith("_rerank")
    base_method = value.removesuffix("_rerank")
    if base_method not in BASE_METHODS:
        raise ValueError(f"未知检索方法：{value or '<empty>'}")
    return base_method, rerank


def _ranking_ids(raw: Any, label: str) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError(f"{label}必须是列表")
    return [
        str(item["chunk_id"])
        if isinstance(item, Mapping)
        else str(item)
        for item in raw
    ]


def _result_payloads(
    configs: Sequence[Mapping[str, Any]],
    question_ids: Sequence[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    results: dict[tuple[str, str], dict[str, Any]] = {}
    for config in configs:
        run_id = str(config["run_id"])
        run_dir = Path(config["run_dir"])
        for question_id in question_ids:
            path = run_dir / "questions" / f"{question_id}.json"
            if not path.is_file():
                results[(run_id, question_id)] = {}
                continue
            results[(run_id, question_id)] = _read_json(
                path, "题目运行结果"
            )
    return results


def _config_summary(
    config: Mapping[str, Any],
    plan_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    protocol = str(config.get("protocol") or "")
    method = str(config.get("method") or "")
    base_method, rerank = _normalized_method(method)
    counts = Counter(str(row["scoring_status"]) for row in plan_rows)
    execution = Counter(str(row["execution_status"]) for row in plan_rows)
    scoreable = counts["scored"] + counts["scored_empty"]
    executed = execution["completed"] + execution["completed_empty"]
    execution_failed = execution["failed"]
    return {
        "config_label": _config_code(protocol, method),
        "protocol": protocol,
        "method": method,
        "base_method": base_method,
        "rerank_enabled": rerank,
        "run_id": config["run_id"],
        "run_version": config.get("run_version"),
        "planned": int(config.get("planned", len(plan_rows))),
        "executed": executed,
        "completed": execution["completed"],
        "empty": execution["completed_empty"],
        "failed": execution_failed,
        "execution_failed": execution_failed,
        "missing": len(plan_rows) - executed - execution_failed,
        "scoreable": scoreable,
        "scored": counts["scored"],
        "scored_empty": counts["scored_empty"],
        "pending_review": counts["pending_review"],
        "missing_ideal_positives": counts["missing_ideal_positives"],
        "run_failed": counts["run_failed"],
        "metrics": config.get("metrics"),
        "first_complete_rank": config.get("first_complete_rank"),
        "latency_ms": config.get("latency_ms"),
        "rerank": config.get("rerank"),
        "resources": config.get("resources"),
        "groups": config.get("groups"),
    }


def _candidate_consistency(
    plan_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for row in plan_rows:
        key = (
            str(row["protocol"]),
            str(row["base_method"]),
            str(row["question_id"]),
        )
        indexed[(key[0], key[1], f"{key[2]}|{int(bool(row['rerank_enabled']))}")] = row
    evidence: list[dict[str, Any]] = []
    for protocol in PROTOCOLS:
        for base_method in BASE_METHODS:
            mismatched: list[str] = []
            for question_id in sorted(
                {
                    str(row["question_id"])
                    for row in plan_rows
                    if row["protocol"] == protocol
                    and row["base_method"] == base_method
                }
            ):
                direct = indexed[(protocol, base_method, f"{question_id}|0")]
                reranked = indexed[(protocol, base_method, f"{question_id}|1")]
                direct_candidates = list(direct["candidate_ids"])
                rerank_candidates = list(reranked["candidate_ids"])
                if (
                    set(direct_candidates) != set(rerank_candidates)
                    or len(direct_candidates) != len(rerank_candidates)
                    or not reranked["candidate_set_preserved"]
                ):
                    mismatched.append(question_id)
            evidence.append(
                {
                    "protocol": protocol,
                    "base_method": base_method,
                    "candidate_set_preserved": not mismatched,
                    "mismatched_question_ids": mismatched,
                }
            )
    return evidence


def _ranking_changes(
    plan_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    for row in plan_rows:
        indexed[
            (
                str(row["protocol"]),
                str(row["base_method"]),
                str(row["question_id"]),
                int(bool(row["rerank_enabled"])),
            )
        ] = row
    changes: list[dict[str, Any]] = []
    for protocol in PROTOCOLS:
        for base_method in BASE_METHODS:
            question_ids = sorted(
                {
                    str(row["question_id"])
                    for row in plan_rows
                    if row["protocol"] == protocol
                    and row["base_method"] == base_method
                }
            )
            for question_id in question_ids:
                direct = indexed[
                    (protocol, base_method, question_id, 0)
                ]
                reranked = indexed[
                    (protocol, base_method, question_id, 1)
                ]
                direct_final = list(direct["final_ids"])
                rerank_final = list(reranked["final_ids"])
                changes.append(
                    {
                        "protocol": protocol,
                        "base_method": base_method,
                        "question_id": question_id,
                        "direct_plan_id": direct["plan_id"],
                        "rerank_plan_id": reranked["plan_id"],
                        "direct_final_ids": direct_final,
                        "rerank_final_ids": rerank_final,
                        "order_changed": rerank_final != direct_final,
                        "top5_added": [
                            chunk_id
                            for chunk_id in rerank_final
                            if chunk_id not in direct_final
                        ],
                        "top5_removed": [
                            chunk_id
                            for chunk_id in direct_final
                            if chunk_id not in rerank_final
                        ],
                        "quality_delta": "requires_human_review",
                    }
                )
    return changes


def _protocol_invariants(
    plan_rows: Sequence[Mapping[str, Any]],
    raw_results: Mapping[tuple[str, str], Mapping[str, Any]],
    catalog: Mapping[str, Mapping[str, Any]],
    *,
    snapshot_root: Path | None = None,
) -> dict[str, dict[str, Any]]:
    invariants: dict[str, dict[str, Any]] = {}
    for protocol in PROTOCOLS:
        rows = [row for row in plan_rows if row["protocol"] == protocol]
        by_question: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            by_question.setdefault(str(row["question_id"]), []).append(row)
        query_mismatches = sorted(
            question_id
            for question_id, entries in by_question.items()
            if len({entry["query"] for entry in entries}) != 1
        )
        snapshot_mismatches = sorted(
            question_id
            for question_id, entries in by_question.items()
            if len(
                {
                    entry["rewrite_snapshot_sha256"]
                    for entry in entries
                }
            )
            != 1
        )
        expected_source = (
            "standalone_query" if protocol == "P1" else "auto_rewrite"
        )
        source_mismatches = sorted(
            {
                question_id
                for question_id, entries in by_question.items()
                if any(
                    entry["query_source"] != expected_source
                    for entry in entries
                )
            }
        )
        snapshot_valid = True
        catalogue_mismatches: list[str] = []
        if protocol == "P2":
            snapshot_valid = all(
                bool(row["rewrite_snapshot_sha256"]) for row in rows
            )
        else:
            catalogue_mismatches = sorted(
                question_id
                for question_id, entries in by_question.items()
                if any(
                    entry["query"]
                    != catalog[question_id].get("standalone_query")
                    for entry in entries
                )
            )
        snapshot_file_missing: set[str] = set()
        snapshot_content_mismatches: set[str] = set()
        if protocol == "P2":
            for row in rows:
                question_id = str(row["question_id"])
                raw = raw_results.get(
                    (str(row["run_id"]), question_id), {}
                )
                snapshot = raw.get("rewrite_snapshot")
                if not isinstance(snapshot, Mapping):
                    snapshot_file_missing.add(question_id)
                    continue
                snapshot_path_value = snapshot.get("path")
                if not snapshot_path_value:
                    snapshot_file_missing.add(question_id)
                    continue
                snapshot_path = Path(str(snapshot_path_value))
                if (
                    not snapshot_path.is_absolute()
                    and snapshot_root is not None
                ):
                    snapshot_path = Path(snapshot_root) / snapshot_path
                if not snapshot_path.is_file():
                    snapshot_file_missing.add(question_id)
                    continue
                try:
                    snapshot_payload = _read_json(
                        snapshot_path, "改写快照"
                    )
                except (OSError, ValueError):
                    snapshot_content_mismatches.add(question_id)
                    continue
                actual_sha256 = hashlib.sha256(
                    snapshot_path.read_bytes()
                ).hexdigest()
                if (
                    actual_sha256 != snapshot.get("sha256")
                    or not isinstance(snapshot_payload, Mapping)
                    or snapshot_payload.get("query") != row["query"]
                    or snapshot_payload.get("question_id") != question_id
                    or snapshot_payload.get("status") != "completed"
                ):
                    snapshot_content_mismatches.add(question_id)
        invariants[protocol] = {
            "query_source": expected_source,
            "query_source_consistent": not source_mismatches,
            "query_mismatch_question_ids": query_mismatches,
            "query_consistent": not query_mismatches,
            "catalog_query_applicable": protocol == "P1",
            "catalog_query_consistent": (
                not catalogue_mismatches
                if protocol == "P1"
                else None
            ),
            "catalog_query_mismatch_question_ids": catalogue_mismatches,
            "rewrite_snapshot_consistent": (
                not snapshot_mismatches and snapshot_valid
            ),
            "rewrite_snapshot_mismatch_question_ids": (
                snapshot_mismatches
            ),
            "rewrite_snapshot_content_checked": protocol == "P2",
            "rewrite_snapshot_content_consistent": (
                not snapshot_file_missing
                and not snapshot_content_mismatches
            ),
            "rewrite_snapshot_file_missing_question_ids": sorted(
                snapshot_file_missing
            ),
            "rewrite_snapshot_content_mismatch_question_ids": sorted(
                snapshot_content_mismatches
            ),
        }
    return invariants


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _retrieval_invariants(
    plan_rows: Sequence[Mapping[str, Any]],
    raw_results: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    depth_violations: set[str] = set()
    candidate_violations: set[str] = set()
    final_violations: set[str] = set()
    ordering_violations: set[str] = set()
    reranker_violations: set[str] = set()
    nonfinite_violations: set[str] = set()
    cache_conditions: Counter[str] = Counter()
    reranker_identities: dict[str, Mapping[str, Any]] = {}
    reranked_rows = 0
    for row in plan_rows:
        if row["execution_status"] not in SUCCESS_EXECUTION_STATUSES:
            continue
        plan_id = str(row["plan_id"])
        raw = raw_results.get(
            (str(row["run_id"]), str(row["question_id"])), {}
        )
        if (
            raw.get("candidate_depth") != CANDIDATE_DEPTH
            or raw.get("final_depth") != FINAL_DEPTH
        ):
            depth_violations.add(plan_id)
        candidates = raw.get("candidates")
        if not isinstance(candidates, list):
            candidates = []
        candidate_ids = [
            str(item.get("chunk_id"))
            for item in candidates
            if isinstance(item, Mapping) and item.get("chunk_id")
        ]
        if (
            len(candidate_ids) != len(candidates)
            or len(candidate_ids) > CANDIDATE_DEPTH
            or len(candidate_ids) != len(set(candidate_ids))
        ):
            candidate_violations.add(plan_id)
        final_ids = list(row["final_ids"])
        if (
            len(final_ids) > FINAL_DEPTH
            or len(final_ids) != len(set(final_ids))
        ):
            final_violations.add(plan_id)
        candidate_scores = [
            item.get("score")
            for item in candidates
            if isinstance(item, Mapping)
        ]
        if any(
            not _is_finite_number(score) for score in candidate_scores
        ):
            nonfinite_violations.add(plan_id)
        numeric_scores = [
            float(score)
            for score in candidate_scores
            if _is_finite_number(score)
        ]
        if any(
            numeric_scores[index] < numeric_scores[index + 1]
            for index in range(len(numeric_scores) - 1)
        ):
            ordering_violations.add(plan_id)
        ranks = [
            item.get("rank")
            for item in candidates
            if isinstance(item, Mapping)
        ]
        if ranks != list(range(1, len(candidates) + 1)):
            ordering_violations.add(plan_id)
        if not row["rerank_enabled"]:
            if final_ids != candidate_ids[:FINAL_DEPTH]:
                ordering_violations.add(plan_id)
            continue
        reranked_rows += 1
        stats = raw.get("rerank")
        if not isinstance(stats, Mapping):
            stats = {}
        cache_conditions[str(stats.get("cache_condition", "unknown"))] += 1
        reranker_identity = raw.get("reranker")
        if not isinstance(reranker_identity, Mapping):
            reranker_violations.add(plan_id)
        else:
            identity_key = _canonical_sha256(reranker_identity)
            reranker_identities[identity_key] = reranker_identity
            if reranker_identity.get("model") != RERANKER_MODEL:
                reranker_violations.add(plan_id)
        reranked = raw.get("reranked_candidates")
        if not isinstance(reranked, list):
            reranked = []
        reranked_ids = [
            str(item.get("chunk_id"))
            for item in reranked
            if isinstance(item, Mapping) and item.get("chunk_id")
        ]
        if (
            len(reranked_ids) != len(reranked)
            or len(reranked_ids) != len(candidate_ids)
            or set(reranked_ids) != set(candidate_ids)
        ):
            candidate_violations.add(plan_id)
        reranked_scores = [
            item.get("rerank_score")
            for item in reranked
            if isinstance(item, Mapping)
        ]
        if any(
            not _is_finite_number(score) for score in reranked_scores
        ):
            nonfinite_violations.add(plan_id)
        orderable = (
            len(reranked_scores) == len(reranked)
            and all(
                isinstance(item, Mapping)
                and _is_finite_number(item.get("rerank_score"))
                and isinstance(item.get("original_rank"), int)
                and not isinstance(item.get("original_rank"), bool)
                for item in reranked
            )
        )
        if orderable:
            expected_order = [
                str(item.get("chunk_id"))
                for item in sorted(
                    reranked,
                    key=lambda item: (
                        -float(item["rerank_score"]),
                        int(item["original_rank"]),
                    ),
                )
            ]
            if reranked_ids != expected_order:
                ordering_violations.add(plan_id)
        reranked_ranks = [
            item.get("reranked_rank")
            for item in reranked
            if isinstance(item, Mapping)
        ]
        if reranked_ranks != list(range(1, len(reranked) + 1)):
            ordering_violations.add(plan_id)
        if final_ids != reranked_ids[:FINAL_DEPTH]:
            ordering_violations.add(plan_id)
    reranker_models = sorted(
        {
            str(identity.get("model"))
            for identity in reranker_identities.values()
            if isinstance(identity, Mapping) and identity.get("model")
        }
    )
    return {
        "candidate_depth": CANDIDATE_DEPTH,
        "final_depth": FINAL_DEPTH,
        "reranker_model": RERANKER_MODEL,
        "reranked_rows_checked": reranked_rows,
        "reranker_models": reranker_models,
        "reranker_model_consistent": reranker_models == [RERANKER_MODEL],
        "reranker_identity_count": len(reranker_identities),
        "reranker_identity_consistent": (
            reranked_rows > 0 and len(reranker_identities) == 1
        ),
        "depth_violations": sorted(depth_violations),
        "candidate_violations": sorted(candidate_violations),
        "final_violations": sorted(final_violations),
        "ordering_violations": sorted(ordering_violations),
        "reranker_violations": sorted(reranker_violations),
        "nonfinite_score_violations": sorted(nonfinite_violations),
        "cache_conditions": dict(sorted(cache_conditions.items())),
    }


def _protocol_query_separation(
    plan_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    queries: dict[str, dict[str, set[str]]] = {}
    for row in plan_rows:
        queries.setdefault(str(row["protocol"]), {}).setdefault(
            str(row["question_id"]), set()
        ).add(str(row["query"]))
    p1_queries = queries.get("P1", {})
    p2_queries = queries.get("P2", {})
    same_query_question_ids = sorted(
        question_id
        for question_id in set(p1_queries) | set(p2_queries)
        if not p1_queries.get(question_id)
        or not p2_queries.get(question_id)
        or p1_queries[question_id] == p2_queries[question_id]
    )
    return {
        "questions_compared": len(
            set(p1_queries) | set(p2_queries)
        ),
        "same_query_question_ids": same_query_question_ids,
        "queries_distinct": (
            len(p1_queries) == QUESTION_COUNT
            and len(p2_queries) == QUESTION_COUNT
            and not same_query_question_ids
        ),
    }


def _candidate_pool_audit(review_root: Path | None) -> dict[str, Any] | None:
    if review_root is None:
        return None
    pool_path = Path(review_root) / "pool" / "pool.json"
    manifest_path = Path(review_root) / "pool" / "manifest.json"
    if not pool_path.is_file() or not manifest_path.is_file():
        return {
            "available": False,
            "pool_path": str(pool_path),
            "manifest_path": str(manifest_path),
            "within_limit": None,
        }
    pool = _read_json(pool_path, "候选池")
    manifest = _read_json(manifest_path, "候选池清单")
    per_question = {
        question_id: len(question.get("pairs", {}))
        for question_id, question in pool.get("questions", {}).items()
    }
    search_pairs_per_question = {
        question_id: int(question.get("deduplicated_candidates", 0))
        for question_id, question in pool.get("questions", {}).items()
    }
    total_pairs = sum(per_question.values())
    search_source_pairs = int(manifest.get("deduplicated_candidates", 0))
    max_pairs = max(search_pairs_per_question.values(), default=0)
    return {
        "available": True,
        "pool_version": pool.get("pool_version"),
        "pool_path": str(pool_path),
        "manifest_path": str(manifest_path),
        "question_count": len(per_question),
        "search_candidate_rows": manifest.get("candidate_rows"),
        "search_source_pairs": search_source_pairs,
        "deduplicated_candidate_rows": search_source_pairs,
        "initial_positives_outside_pool": manifest.get(
            "initial_positives_outside_pool"
        ),
        "source_run_count": len(manifest.get("source_runs", [])),
        "pairs_per_question": dict(sorted(per_question.items())),
        "search_pairs_per_question": dict(
            sorted(search_pairs_per_question.items())
        ),
        "max_pairs_per_question": max_pairs,
        "max_pairs_per_question_limit": MAX_SEARCH_PAIRS_PER_QUESTION,
        "total_pairs_including_initial_positives": total_pairs,
        "search_source_pairs_limit": MAX_RETRIEVAL_SOURCE_PAIRS,
        "within_limit": (
            search_source_pairs <= MAX_RETRIEVAL_SOURCE_PAIRS
            and max_pairs <= MAX_SEARCH_PAIRS_PER_QUESTION
        ),
    }


def _review_gate(
    annotations: Mapping[str, Any],
) -> dict[str, Any]:
    reviewed_pairs = sum(
        len(pairs)
        for pairs in annotations["reviewed_pool"].values()
    )
    pending_pairs = sum(
        len(items) for items in annotations["pending"].values()
    )
    disputed_pairs = sum(
        len(items) for items in annotations["disputed"].values()
    )
    actual_human_pairs = int(
        annotations.get("actual_human_reviewed_pairs", 0)
    )
    ai_accepted_pairs = int(annotations.get("ai_accepted_pairs", 0))
    user_waived_ai_pairs = int(
        annotations.get("user_waived_ai_pairs", 0)
    )
    raw_waiver = annotations.get("user_ai_waiver")
    user_ai_waiver = (
        dict(raw_waiver) if isinstance(raw_waiver, Mapping) else None
    )
    waiver_valid = bool(
        user_ai_waiver
        and user_ai_waiver.get("decision")
        == "accept_ai_without_item_review"
        and user_ai_waiver.get("reviewer_id")
        and user_ai_waiver.get("reason")
        and user_ai_waiver.get("person_review_claim") is False
    )
    ai_agent_labeled_pairs = int(
        annotations.get("ai_agent_labeled_pairs", 0)
    )
    ai_evidence_review_pairs = int(
        annotations.get("ai_evidence_review_pairs", 0)
    )
    user_confirmed_case_pairs = int(
        annotations.get("user_confirmed_case_pairs", 0)
    )
    raw_agent_labeling = annotations.get("ai_agent_labeling")
    ai_agent_labeling = (
        dict(raw_agent_labeling)
        if isinstance(raw_agent_labeling, Mapping)
        else None
    )
    ai_agent_label_valid = bool(
        ai_agent_labeling
        and ai_agent_labeling.get("decision")
        == "ai_label_without_human_review"
        and ai_agent_labeling.get("reviewer_id")
        and ai_agent_labeling.get("policy")
        and ai_agent_labeling.get("human_review_claim") is False
    )
    calculation_ready = (
        reviewed_pairs > 0
        and pending_pairs == 0
        and disputed_pairs == 0
        and (
            actual_human_pairs > 0
            or (waiver_valid and user_waived_ai_pairs > 0)
            or (
                ai_agent_label_valid
                and ai_agent_labeled_pairs > 0
            )
        )
    )
    return {
        "annotation_version": annotations.get("version"),
        "pool_version": annotations.get("pool_version"),
        "human_reviewed_pairs": reviewed_pairs,
        "actual_human_reviewed_pairs": actual_human_pairs,
        "ai_accepted_pairs": ai_accepted_pairs,
        "user_waived_ai_pairs": user_waived_ai_pairs,
        "user_ai_waiver": user_ai_waiver,
        "ai_agent_adjudicated_pairs": annotations.get(
            "ai_agent_adjudicated_pairs", 0
        ),
        "ai_agent_screen_accepted_pairs": annotations.get(
            "ai_agent_screen_accepted_pairs", 0
        ),
        "ai_evidence_review_pairs": ai_evidence_review_pairs,
        "user_confirmed_case_pairs": user_confirmed_case_pairs,
        "ai_agent_labeled_pairs": ai_agent_labeled_pairs,
        "ai_agent_labeling": ai_agent_labeling,
        "pending_review_pairs": pending_pairs,
        "disputed_pairs": disputed_pairs,
        "calculation_ready": calculation_ready,
        "formal_selection_ready": (
            reviewed_pairs > 0
            and actual_human_pairs > 0
            and pending_pairs == 0
            and disputed_pairs == 0
        ),
        "selection_ready_under_user_waiver": (
            calculation_ready and waiver_valid
        ),
        "selection_ready_under_ai_agent_labels": (
            calculation_ready and ai_agent_label_valid
        ),
        "review_basis": (
            "human_reviewed"
            if actual_human_pairs > 0 and pending_pairs == 0 and disputed_pairs == 0
            else "ai_agent_labeled"
            if calculation_ready and ai_agent_label_valid
            else "user_waived_ai_only"
            if calculation_ready and waiver_valid
            else "incomplete"
        ),
    }


def build_pilot_matrix_report(
    run_dirs: Sequence[Path],
    *,
    question_root: Path,
    annotations: Path | Mapping[str, Any],
    review_root: Path | None = None,
    snapshot_root: Path | None = None,
) -> dict[str, Any]:
    """核对 144 组合、协议隔离、候选一致性、盲审门禁与统一评分。"""
    run_paths = [Path(path) for path in run_dirs]
    if len(run_paths) != CONFIG_COUNT:
        raise ValueError(
            f"试验矩阵必须有 {CONFIG_COUNT} 个配置，实际 {len(run_paths)}"
        )
    scoring = build_retrieval_report(
        run_paths,
        question_root=Path(question_root),
        annotations=annotations,
        stage="pilot",
    )
    annotation_payload = _load_annotations(annotations)
    catalog = load_question_catalog(Path(question_root))
    configs_by_run_id = {
        str(config["run_id"]): config
        for config in scoring["configs"]
    }
    scoring_by_key = {
        (str(record["config"]["run_id"]), str(record["question_id"])): record
        for record in scoring["question_results"]
    }
    planned_question_ids = sorted(
        {
            str(question_id)
            for config in scoring["configs"]
            for question_id in config["planned_question_ids"]
        }
    )
    if len(planned_question_ids) != QUESTION_COUNT:
        raise ValueError(
            "试验矩阵每配置必须有 "
            f"{QUESTION_COUNT} 道计划题，实际 {len(planned_question_ids)}"
        )
    raw_results = _result_payloads(
        scoring["configs"], planned_question_ids
    )
    plan_rows: list[dict[str, Any]] = []
    for config in scoring["configs"]:
        protocol = str(config.get("protocol") or "")
        raw_method = str(config.get("method") or "")
        base_method, rerank_enabled = _normalized_method(raw_method)
        config_label = _config_code(protocol, raw_method)
        for question_id in config["planned_question_ids"]:
            record = scoring_by_key[(config["run_id"], question_id)]
            raw = raw_results[(config["run_id"], question_id)]
            rewrites = raw.get("rewrite_snapshot")
            rewrite_sha256 = (
                rewrites.get("sha256")
                if isinstance(rewrites, Mapping)
                else None
            )
            rerank_payload = raw.get("rerank")
            plan_rows.append(
                {
                    "plan_id": f"{config_label}:{question_id}",
                    "config_label": config_label,
                    "run_id": config["run_id"],
                    "protocol": protocol,
                    "method": raw_method,
                    "base_method": base_method,
                    "rerank_enabled": rerank_enabled,
                    "question_id": question_id,
                    "question_type": catalog[question_id].get("type"),
                    "question_version": catalog[question_id].get("version"),
                    "execution_status": record["execution_status"],
                    "error_type": record.get("error_type"),
                    "error": record.get("error"),
                    "scoring_status": record["scoring_status"],
                    "scoreable": record["scoring_status"]
                    in {"scored", "scored_empty"},
                    "query": raw.get("query"),
                    "query_source": raw.get("query_source"),
                    "rewrite_snapshot_sha256": rewrite_sha256,
                    "candidate_ids": list(record.get("candidate_ids", [])),
                    "final_ids": list(record.get("final_ids", [])),
                    "candidate_set_preserved": bool(
                        (rerank_payload or {}).get(
                            "candidate_set_preserved", not rerank_enabled
                        )
                    ),
                    "metrics": {
                        "facet_recall_at_20": record.get(
                            "facet_recall_at_20"
                        ),
                        "facet_recall_at_5": record.get(
                            "facet_recall_at_5"
                        ),
                        "complete_evidence_hit_at_5": record.get(
                            "complete_evidence_hit_at_5"
                        ),
                        "ndcg_at_5": record.get("ndcg_at_5"),
                        "first_complete_rank": record.get(
                            "first_complete_rank"
                        ),
                        "observed_depth": record.get("observed_depth"),
                        "covered_facets_at_5": record.get(
                            "covered_facets_at_5", []
                        ),
                        "missing_facets_at_5": record.get(
                            "missing_facets_at_5", []
                        ),
                    },
                }
            )

    status_counts = Counter(
        str(row["scoring_status"]) for row in plan_rows
    )
    execution_counts = Counter(
        str(row["execution_status"]) for row in plan_rows
    )
    executed = sum(
        execution_counts[state] for state in SUCCESS_EXECUTION_STATUSES
    )
    failed = execution_counts["failed"]
    missing = len(plan_rows) - executed - failed
    protocol_counts: dict[str, dict[str, int]] = {}
    for protocol in PROTOCOLS:
        rows = [row for row in plan_rows if row["protocol"] == protocol]
        counts = Counter(
            str(row["execution_status"]) for row in rows
        )
        protocol_counts[protocol] = {
            "planned": len(rows),
            "executed": sum(
                counts[state] for state in SUCCESS_EXECUTION_STATUSES
            ),
            "failed": counts["failed"],
            "missing": len(rows)
            - sum(counts[state] for state in SUCCESS_EXECUTION_STATUSES)
            - counts["failed"],
        }

    failure_counts = Counter(
        str(row["question_id"])
        for row in plan_rows
        if row["execution_status"] == "failed"
    )
    failed_rows = [
        row for row in plan_rows if row["execution_status"] == "failed"
    ]
    failure_scope = {
        "planned_p2_combinations_per_question": sum(
            1
            for row in plan_rows
            if row["protocol"] == "P2"
            and row["question_id"] == planned_question_ids[0]
        ),
        "combinations_by_question": dict(sorted(failure_counts.items())),
        "affected_protocols": sorted(
            {str(row["protocol"]) for row in failed_rows}
        ),
        "non_p2_combinations_affected": sum(
            row["protocol"] != "P2" for row in failed_rows
        ),
    }
    config_summaries = [
        _config_summary(
            config,
            [
                row
                for row in plan_rows
                if row["run_id"] == config["run_id"]
            ],
        )
        for config in scoring["configs"]
    ]
    config_summaries.sort(
        key=lambda item: (
            PROTOCOLS.index(item["protocol"]),
            _config_code(item["protocol"], item["method"]),
        )
    )

    empty_result_cases = [
        {
            "plan_id": row["plan_id"],
            "protocol": row["protocol"],
            "method": row["method"],
            "question_id": row["question_id"],
            "execution_status": row["execution_status"],
            "scoring_status": row["scoring_status"],
        }
        for row in plan_rows
        if row["execution_status"] == "completed_empty"
    ]
    failure_cases = [
        {
            "plan_id": row["plan_id"],
            "protocol": row["protocol"],
            "method": row["method"],
            "question_id": row["question_id"],
            "execution_status": row["execution_status"],
            "scoring_status": row["scoring_status"],
            "error_type": row["error_type"],
            "error": row["error"],
        }
        for row in plan_rows
        if row["execution_status"] == "failed"
        or row["scoring_status"] == "missing_ideal_positives"
    ]
    ranking_changes = _ranking_changes(plan_rows)
    protocol_invariants = _protocol_invariants(
        plan_rows,
        raw_results,
        catalog,
        snapshot_root=snapshot_root,
    )
    retrieval_invariants = _retrieval_invariants(
        plan_rows, raw_results
    )
    protocol_query_separation = _protocol_query_separation(plan_rows)
    report = {
        "schema_version": SCHEMA_VERSION,
        "report_version": REPORT_VERSION,
        "stage": "pilot",
        "calibration_questions": list(CALIBRATION_QUESTIONS),
        "reconciliation": {
            "planned": len(plan_rows),
            "executed": executed,
            "completed": execution_counts["completed"],
            "empty": execution_counts["completed_empty"],
            "failed": failed,
            "missing": missing,
            "scoreable": status_counts["scored"]
            + status_counts["scored_empty"],
            "scored": status_counts["scored"],
            "scored_empty": status_counts["scored_empty"],
            "pending_review": status_counts["pending_review"],
            "missing_ideal_positives": status_counts[
                "missing_ideal_positives"
            ],
            "run_failed_scoring": status_counts["run_failed"],
            "unpaired": max(
                0,
                len(plan_rows)
                - status_counts["scored"]
                - status_counts["scored_empty"],
            ),
        },
        "protocol_counts": protocol_counts,
        "config_summaries": config_summaries,
        "plan_matrix": plan_rows,
        "question_details": plan_rows,
        "pair_comparisons": scoring["pair_comparisons"],
        "candidate_consistency": _candidate_consistency(plan_rows),
        "ranking_changes": ranking_changes,
        "ranking_change_summary": {
            "comparisons": len(ranking_changes),
            "order_changed": sum(
                item["order_changed"] for item in ranking_changes
            ),
            "order_unchanged": sum(
                not item["order_changed"] for item in ranking_changes
            ),
            "quality_interpretation": "pending_human_review",
        },
        "protocol_invariants": protocol_invariants,
        "retrieval_invariants": retrieval_invariants,
        "protocol_query_separation": protocol_query_separation,
        "failure_scope": failure_scope,
        "failure_cases": failure_cases,
        "empty_result_cases": empty_result_cases,
        "review_gate": _review_gate(annotation_payload),
        "candidate_pool": _candidate_pool_audit(review_root),
        "annotation": scoring["annotation"],
        "inputs": scoring["inputs"],
        "trace": {
            "ranking_replayed": True,
            "candidate_sets_rechecked": True,
            "query_snapshots_rechecked": True,
            "human_review_inferred": False,
        },
    }
    report["report_id"] = _canonical_sha256(
        {
            "report_version": REPORT_VERSION,
            "stage": "pilot",
            "annotation": _annotation_identity(report["annotation"]),
            "inputs": _input_identity(report["inputs"]),
            "reconciliation": report["reconciliation"],
            "config_summaries": report["config_summaries"],
            "candidate_consistency": report["candidate_consistency"],
            "ranking_changes": report["ranking_changes"],
            "protocol_invariants": report["protocol_invariants"],
            "retrieval_invariants": report["retrieval_invariants"],
            "protocol_query_separation": report[
                "protocol_query_separation"
            ],
            "candidate_pool": _candidate_pool_identity(
                report["candidate_pool"]
            ),
            "review_gate": report["review_gate"],
        }
    )
    return report


def _percentage(value: float | None) -> str:
    return "待计分" if value is None else f"{value:.2%}"


def _pilot_score_table(report: Mapping[str, Any]) -> list[str]:
    methods = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid"}
    lines = [
        "| 查询 | 方法 | 重排 | 有效题/计划 | 前20要点召回率 | 前5要点召回率 | 前5完整命中率 | 找齐题数 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["config_summaries"]:
        query = "中文" if row["protocol"] == "P1" else "英文改写"
        method = methods[row["base_method"]]
        rerank = "是" if row["rerank_enabled"] else "否"
        valid = row["scoreable"]
        metrics = row["metrics"] or {}
        hit = metrics.get("complete_evidence_hit_at_5")
        count = f"{round(hit * valid)}/{valid}" if valid and hit is not None else "待计分"
        lines.append(
            f"| {query} | {method} | {rerank} | {valid}/{row['planned']} | "
            f"{_percentage(metrics.get('facet_recall_at_20'))} | "
            f"{_percentage(metrics.get('facet_recall_at_5'))} | "
            f"{_percentage(hit)} | {count} |"
        )
    return lines


def write_pilot_matrix_report(
    report: Mapping[str, Any],
    *,
    output_root: Path,
) -> dict[str, str]:
    report_id = str(report.get("report_id", ""))
    if not report_id:
        raise ValueError("报告缺少 report_id")
    report_dir = Path(output_root) / f"pilot-matrix-{report_id}"
    report_path = report_dir / "pilot-matrix.json"
    summary_path = report_dir / "results.md"
    manifest_path = report_dir / "manifest.json"
    review = report["review_gate"]
    review_summary = [f"标注版本 {review['annotation_version']}"]
    if review["ai_agent_labeled_pairs"]:
        review_summary.append(
            f"AI 逐项复核 {review['ai_agent_adjudicated_pairs']} 项，"
            f"沿用初筛 {review['ai_agent_screen_accepted_pairs']} 项，"
            f"证据复核 {review['ai_evidence_review_pairs']} 项，"
            f"用户确认判例 {review['user_confirmed_case_pairs']} 项"
        )
    if review["user_waived_ai_pairs"]:
        review_summary.append(f"整批接受 AI 标注 {review['user_waived_ai_pairs']} 项")
    review_summary.append(f"人工逐项审核 {review['actual_human_reviewed_pairs']} 项")
    if review["pending_review_pairs"]:
        review_summary.append(f"待审 {review['pending_review_pairs']} 项")
    summary = [
        "# 论文检索成绩 · 前五段能找齐几道题的证据？",
        "",
        "，".join(review_summary) + "。",
        "",
        "每题最多选出 20 段，直接取前 5 段或重排后取前 5 段。"
        "要点召回率按题平均，完整命中率只计找齐全部要点的题。分母为各行有效题数。",
        "",
        *_pilot_score_table(report),
        "",
        "BM25 按关键词匹配，Dense 按语义检索，Hybrid 合并两路排名。",
        "",
        "打开[逐题记录](pilot-matrix.json)，搜索题号，查看 final_ids 和 missing_facets_at_5。",
    ]
    _atomic_write_json(report_path, report)
    _atomic_write_text(summary_path, "\n".join(summary))
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    _atomic_write_json(
        manifest_path,
        {
            "schema_version": SCHEMA_VERSION,
            "report_id": report_id,
            "report_path": str(report_path),
            "report_sha256": digest,
            "reconciliation": report.get("reconciliation"),
        },
    )
    return {
        "report_id": report_id,
        "report_path": str(report_path),
        "summary_path": str(summary_path),
        "manifest_path": str(manifest_path),
    }


def format_pilot_matrix_report(report: Mapping[str, Any]) -> str:
    reconciliation = report["reconciliation"]
    review = report["review_gate"]
    lines = [
        "各方案检索成绩（按有效题计算）",
        *_pilot_score_table(report),
        "",
        f"试验矩阵报告：{report['report_id']}",
        (
            f"计划 {reconciliation['planned']}，执行 {reconciliation['executed']}，"
            f"失败 {reconciliation['failed']}，缺失 {reconciliation['missing']}"
        ),
        (
            f"可计分 {reconciliation['scoreable']}，未审 "
            f"{reconciliation['pending_review']}，unpaired "
            f"{reconciliation['unpaired']}"
        ),
        (
            f"已最终化题块对 {review['human_reviewed_pairs']}，实际人工已审 "
            f"{review.get('actual_human_reviewed_pairs', 0)}，待审 "
            f"{review['pending_review_pairs']}，争议 "
            f"{review['disputed_pairs']}"
        ),
    ]
    if review.get("ai_agent_labeled_pairs"):
        lines.append(
            f"AI 标注 {review['ai_agent_labeled_pairs']} 项"
            f"（逐项复核 {review.get('ai_agent_adjudicated_pairs', 0)}，"
            f"接受高置信初筛 "
            f"{review.get('ai_agent_screen_accepted_pairs', 0)}，"
            f"证据复核 {review.get('ai_evidence_review_pairs', 0)}，"
            f"用户确认判例 {review.get('user_confirmed_case_pairs', 0)}），"
            f"审查依据 {review.get('review_basis')}，"
            f"正式人工选型门槛 {review.get('formal_selection_ready')}"
        )
    if review.get("user_waived_ai_pairs"):
        lines.append(
            f"用户整批弃核接受 AI {review.get('user_waived_ai_pairs', 0)}，"
            f"审查依据 {review.get('review_basis')}，"
            f"正式人工选型门槛 {review.get('formal_selection_ready')}"
        )
    pool = report.get("candidate_pool")
    if pool:
        lines.append(
            f"候选池检索来源 {pool.get('search_source_pairs')} 对，"
            f"含池外初始正例共 "
            f"{pool.get('total_pairs_including_initial_positives')} 块；"
            f"总量上限 {MAX_RETRIEVAL_SOURCE_PAIRS}"
        )
    invariants = report.get("retrieval_invariants") or {}
    if invariants:
        violation_count = sum(
            len(invariants.get(key, []))
            for key in (
                "depth_violations",
                "candidate_violations",
                "final_violations",
                "ordering_violations",
                "reranker_violations",
                "nonfinite_score_violations",
            )
        )
        invariant_ok = (
            violation_count == 0
            and invariants.get("reranker_model_consistent")
            and invariants.get("reranker_identity_consistent")
        )
        lines.append(
            "固定深度/排序方向/唯一重排器："
            f"{'通过' if invariant_ok else '存在异常'}"
        )
    protocol_invariants = report.get("protocol_invariants") or {}
    if protocol_invariants:
        snapshot_ok = all(
            item.get("query_consistent")
            and item.get("query_source_consistent")
            and item.get("rewrite_snapshot_consistent")
            and item.get("rewrite_snapshot_content_consistent", True)
            for item in protocol_invariants.values()
        )
        separation = report.get("protocol_query_separation") or {}
        queries_ok = (
            snapshot_ok and separation.get("queries_distinct")
        )
        lines.append(
            f"查询与改写快照隔离：{'通过' if queries_ok else '存在异常'}"
        )
    changes = report.get("ranking_change_summary") or {}
    if changes:
        lines.append(
            f"直接/重排前五名次变化：{changes.get('order_changed', 0)}/"
            f"{changes.get('comparisons', 0)}"
        )
    for row in report["config_summaries"]:
        lines.append(
            f"{row['config_label']}：执行 {row['executed']}/{row['planned']}，"
            f"可计分 {row['scoreable']}，未审 {row['pending_review']}，"
            f"失败 {row['execution_failed']}"
        )
    return "\n".join(lines)
