"""合并检索候选并按题、块去重，形成可追溯的盲审候选池。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from copy import deepcopy
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from myagent.chunk_store import load_chunk_records
from myagent.corpus import PROJECT_ROOT
from myagent.review_semantic import (
    BgeDenseSemanticScorer,
    THRESHOLDS,
    semantic_review_decision,
)


SCHEMA_VERSION = 1
DEFAULT_REVIEW_ROOT = PROJECT_ROOT / "data" / "retrieval" / "review"
SUCCESS_STATES = {"completed", "completed_empty"}
STATE_FILENAME = "review_state.json"
ANNOTATIONS_DIR = "annotations"
CURRENT_ANNOTATIONS = "current_annotations.json"
STATUS_PENDING_AI = "pending_ai"
STATUS_AI_REVIEWED = "ai_reviewed"
STATUS_AI_REVIEWED_EMPTY = "ai_reviewed_empty"
STATUS_DISPUTED = "disputed"
STATUS_DISPUTED_AFTER_REVIEW = "disputed_after_review"
STATUS_ADJUDICATED = "adjudicated"
STATUS_ADJUDICATED_EMPTY = "adjudicated_empty"
STATUS_HUMAN_CONFIRMED = "human_confirmed"
STATUS_HUMAN_CONFIRMED_EMPTY = "human_confirmed_empty"
STATUS_AI_ACCEPTED = "ai_accepted"
STATUS_AI_ACCEPTED_EMPTY = "ai_accepted_empty"
STATUS_AI_AGENT_ADJUDICATED = "ai_agent_adjudicated"
STATUS_AI_AGENT_ADJUDICATED_EMPTY = "ai_agent_adjudicated_empty"
STATUS_AI_AGENT_SCREEN_ACCEPTED = "ai_agent_screen_accepted"
STATUS_AI_AGENT_SCREEN_ACCEPTED_EMPTY = "ai_agent_screen_accepted_empty"
USER_WAIVED_AI_SOURCE = "user_waived_ai"
STATUS_USER_WAIVED_AI = "user_waived_ai"
STATUS_USER_WAIVED_AI_EMPTY = "user_waived_ai_empty"
DISPUTED_STATUSES = {
    STATUS_DISPUTED,
    STATUS_DISPUTED_AFTER_REVIEW,
}
AI_EVIDENCE_FIELDS = (
    "model_identity",
    "input_format",
    "score_type",
    "thresholds",
    "facet_scores",
    "max_facet_score",
    "uncertain_facets",
    "uncertain_interval",
    "score_margin_to_support",
    "score_margin_to_empty",
    "decision_kind",
    "calibration",
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label}不是合法 JSON：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label}必须是 JSON 对象：{path}")
    return payload


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _question_files(question_root: Path) -> list[Path]:
    root = Path(question_root)
    if not root.is_dir():
        raise FileNotFoundError(f"题库目录不存在：{root}")
    return [
        path
        for path in sorted(root.rglob("*.json"))
        if path.parent.name in {"dev", "val"}
    ]


def _load_questions(question_root: Path) -> dict[str, dict[str, Any]]:
    questions: dict[str, dict[str, Any]] = {}
    for path in _question_files(question_root):
        payload = _read_json(path, "题目")
        question_id = str(payload.get("id", "")).strip()
        if not question_id:
            raise ValueError(f"题目缺少 id：{path}")
        if question_id in questions:
            raise ValueError(f"题号重复：{question_id}")
        questions[question_id] = payload
    if not questions:
        raise ValueError(f"题库目录中没有 dev/val 题目：{question_root}")
    return questions


def _chunk_index(chunks: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for record in chunks:
        chunk_id = str(record.get("chunk_id", "")).strip()
        if not chunk_id:
            raise ValueError("块记录缺少 chunk_id")
        if chunk_id in index:
            raise ValueError(f"块 ID 重复：{chunk_id}")
        index[chunk_id] = record
    return index


def _initial_positives(
    question: dict[str, Any], chunks: Mapping[str, dict[str, Any]]
) -> dict[str, set[str]]:
    facets = set(question.get("facets", {}))
    mapped: dict[str, set[str]] = defaultdict(set)
    for evidence in question.get("evidence", []):
        evidence_facets = set(evidence.get("facets", []))
        if not evidence_facets or not evidence_facets <= facets:
            raise ValueError(
                f"{question.get('id')} 的初始证据要点无效：{sorted(evidence_facets)}"
            )
        for chunk_id in evidence.get("mapped_chunk_ids", []):
            if chunk_id not in chunks:
                raise ValueError(
                    f"{question.get('id')} 的初始证据块不在当前块库：{chunk_id}"
                )
            mapped[chunk_id].update(evidence_facets)
    return dict(mapped)


def _source_record(
    *,
    run_dir: Path,
    result: dict[str, Any],
    candidate: dict[str, Any],
    rank_source: str = "candidates",
    original_rank: int | None = None,
    direct_score: Any = None,
) -> dict[str, Any]:
    rank = int(
        candidate.get(
            "reranked_rank"
            if rank_source == "reranked_candidates"
            else "rank",
            0,
        )
    )
    score = (
        candidate.get("rerank_score")
        if rank_source == "reranked_candidates"
        else candidate.get("score")
    )
    return {
        "run_dir": str(run_dir),
        "run_id": str(result.get("run_id", run_dir.name)),
        "run_version": str(result.get("run_version", "")),
        "protocol": str(result.get("protocol", "")),
        "method": str(result.get("method", "")),
        "rank": rank,
        "score": score,
        "rank_source": rank_source,
        "original_rank": (
            int(original_rank)
            if original_rank is not None
            else rank
        ),
        "direct_score": (
            direct_score
            if direct_score is not None
            else candidate.get("score")
        ),
        "rerank_score": (
            candidate.get("rerank_score")
            if rank_source == "reranked_candidates"
            else None
        ),
    }


def _unique_run_dirs(run_dirs: Iterable[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for value in run_dirs:
        path = Path(value)
        if not path.is_dir():
            raise FileNotFoundError(f"检索运行目录不存在：{path}")
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            result.append(path)
    if not result:
        raise ValueError("至少需要一个检索运行目录")
    return sorted(result, key=lambda path: (path.name, str(path)))


def _pair_metadata(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": record["paper_id"],
        "title": record.get("title", ""),
        "section": record.get("section", ""),
        "section_heading_line": record.get("section_heading_line"),
        "line_start": record["line_start"],
        "line_end": record["line_end"],
        "char_start": record["char_start"],
        "char_end": record["char_end"],
        "source_path": record.get(
            "source_path",
            f"reference/corpus/papers/text/{record['paper_id']}.txt",
        ),
        "text": record.get("text", record.get("snippet", "")),
        "text_sha256": record.get("text_sha256", ""),
    }


def build_candidate_pool(
    *,
    run_dirs: Iterable[Path],
    question_root: Path,
    output_root: Path = DEFAULT_REVIEW_ROOT,
    chunks: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """合并成功运行中的候选和题目初始正例，重复导入保持幂等。"""
    questions = _load_questions(Path(question_root))
    chunk_map = _chunk_index(
        chunks if chunks is not None else load_chunk_records()
    )
    run_paths = _unique_run_dirs(run_dirs)
    sources_by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    candidate_order: dict[str, list[str]] = defaultdict(list)
    candidate_rows: dict[str, int] = defaultdict(int)
    run_identity: list[dict[str, Any]] = []
    question_versions: dict[str, dict[str, Any]] = {}
    referenced_questions: set[str] = set()

    for run_dir in run_paths:
        question_dir = run_dir / "questions"
        if not question_dir.is_dir():
            raise FileNotFoundError(f"运行目录缺少 questions：{run_dir}")
        run_info: dict[str, Any] = {"run_dir": str(run_dir)}
        for result_path in sorted(question_dir.glob("*.json")):
            result = _read_json(result_path, "检索运行结果")
            question_id = str(result.get("question_id", "")).strip()
            if not question_id or question_id not in questions:
                raise ValueError(
                    f"运行结果引用了题库外题目：{question_id or result_path.name}"
                )
            referenced_questions.add(question_id)
            run_info.setdefault("run_id", str(result.get("run_id", run_dir.name)))
            run_info.setdefault("run_version", str(result.get("run_version", "")))
            run_info.setdefault(
                "protocol", str(result.get("protocol", ""))
            )
            run_info.setdefault("method", str(result.get("method", "")))
            status = result.get("status")
            if status not in SUCCESS_STATES:
                continue
            candidates = result.get("candidates", [])
            if not isinstance(candidates, list):
                raise ValueError(f"{question_id} 的候选不是列表")
            candidate_rows[question_id] += len(candidates)
            method = str(result.get("method", ""))
            rerank_enabled = bool(
                result.get("rerank_enabled") is True
                or method.endswith("_rerank")
            )
            direct_by_chunk_id = {
                str(candidate.get("chunk_id", "")).strip(): candidate
                for candidate in candidates
                if isinstance(candidate, dict)
            }
            if rerank_enabled:
                reranked_candidates = result.get("reranked_candidates")
                if not isinstance(reranked_candidates, list):
                    raise ValueError(
                        f"{question_id} 是重排运行但缺少 reranked_candidates"
                    )
                pool_candidates = reranked_candidates
                rank_source = "reranked_candidates"
            else:
                pool_candidates = candidates
                rank_source = "candidates"
            for candidate in pool_candidates:
                if not isinstance(candidate, dict):
                    raise ValueError(f"{question_id} 的候选不是对象")
                chunk_id = str(candidate.get("chunk_id", "")).strip()
                if chunk_id not in chunk_map:
                    raise ValueError(
                        f"{question_id} 的候选块不在当前块库：{chunk_id}"
                    )
                pair_key = (question_id, chunk_id)
                direct_candidate = direct_by_chunk_id.get(chunk_id, {})
                if rank_source == "reranked_candidates":
                    original_rank = candidate.get(
                        "original_rank",
                        direct_candidate.get("rank", candidate.get("rank")),
                    )
                    direct_score = direct_candidate.get(
                        "score", candidate.get("score")
                    )
                else:
                    original_rank = candidate.get("rank")
                    direct_score = candidate.get("score")
                source = _source_record(
                    run_dir=run_dir,
                    result=result,
                    candidate=candidate,
                    rank_source=rank_source,
                    original_rank=original_rank,
                    direct_score=direct_score,
                )
                source_key = "|".join(
                    str(source.get(field, ""))
                    for field in (
                        "run_id",
                        "run_version",
                        "protocol",
                        "method",
                        "rank_source",
                        "rank",
                        "score",
                    )
                )
                sources_by_pair[pair_key][source_key] = source
                if chunk_id not in candidate_order[question_id]:
                    candidate_order[question_id].append(chunk_id)
            question_versions[question_id] = {
                "question_version": result.get(
                    "question_version",
                    questions[question_id].get("version", 1),
                )
            }
        if "run_id" not in run_info:
            summary_path = run_dir / "summary.json"
            if summary_path.is_file():
                summary = _read_json(summary_path, "批次汇总")
                run_info["run_id"] = summary.get("run_id")
                run_info["run_version"] = summary.get("run_version")
                run_info["protocol"] = summary.get("protocol")
                run_info["method"] = summary.get("method")
        run_identity.append(run_info)

    pool_questions: dict[str, dict[str, Any]] = {}
    if not referenced_questions:
        raise ValueError("检索运行中没有可导入的题目结果")
    for question_id in sorted(referenced_questions):
        question = questions[question_id]
        initial = _initial_positives(question, chunk_map)
        candidate_ids = candidate_order.get(question_id, [])
        initial_outside = [key for key in initial if key not in candidate_ids]
        all_ids = list(candidate_ids)
        all_ids.extend(sorted(key for key in initial_outside))
        pairs: dict[str, dict[str, Any]] = {}
        for chunk_id in all_ids:
            source_map = sources_by_pair.get((question_id, chunk_id), {})
            sources = sorted(
                source_map.values(),
                key=lambda item: (
                    item.get("protocol", ""),
                    item.get("method", ""),
                    item.get("run_id", ""),
                    item.get("rank", 0),
                ),
            )
            initial_facets = sorted(initial.get(chunk_id, set()))
            pairs[chunk_id] = {
                **_pair_metadata(chunk_map[chunk_id]),
                "sources": sources,
                "initial_positive": bool(initial_facets),
                "initial_facets": initial_facets,
            }
        pool_questions[question_id] = {
            "question_id": question_id,
            "split": question.get("split"),
            "question": question.get("question", question.get("standalone_query")),
            "question_version": question_versions.get(question_id, {}).get(
                "question_version", question.get("version", 1)
            ),
            "question_snapshot": {
                "id": question_id,
                "type": question.get("type"),
                "question": question.get("question", question.get("standalone_query")),
                "facets": question.get("facets", {}),
                "paper_ids": question.get("paper_ids", []),
                "paper_hint": question.get("paper_hint"),
                "version": question.get("version", 1),
            },
            "candidate_rows": candidate_rows.get(question_id, 0),
            "deduplicated_candidates": len(candidate_ids),
            "initial_positive_count": len(initial),
            "initial_positives_outside_pool": len(initial_outside),
            "pairs": pairs,
        }

    identity_payload = {
        "schema_version": SCHEMA_VERSION,
        "source_runs": run_identity,
        "questions": pool_questions,
    }
    pool_version = _canonical_sha256(identity_payload)
    pool = {**identity_payload, "pool_version": pool_version}
    pool_dir = Path(output_root) / "pool"
    pool_path = pool_dir / "pool.json"
    manifest_path = pool_dir / "manifest.json"
    _atomic_write_json(pool_path, pool)
    _atomic_write_json(pool_dir / f"{pool_version}.json", pool)
    _atomic_write_json(
        manifest_path,
        {
            "schema_version": SCHEMA_VERSION,
            "pool_version": pool_version,
            "pool_path": str(pool_path),
            "question_count": len(pool_questions),
            "candidate_rows": sum(
                item["candidate_rows"] for item in pool_questions.values()
            ),
            "deduplicated_candidates": sum(
                item["deduplicated_candidates"]
                for item in pool_questions.values()
            ),
            "initial_positives_outside_pool": sum(
                item["initial_positives_outside_pool"]
                for item in pool_questions.values()
            ),
            "source_runs": run_identity,
        },
    )
    return {
        "pool_version": pool_version,
        "pool_path": str(pool_path),
        "manifest_path": str(manifest_path),
        "questions": pool_questions,
        "source_runs": run_identity,
    }


def _load_pool(output_root: Path) -> dict[str, Any]:
    path = Path(output_root) / "pool" / "pool.json"
    if not path.is_file():
        raise FileNotFoundError(f"候选池尚未构建：{path}")
    pool = _read_json(path, "候选池")
    if pool.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("候选池 schema_version 不受支持")
    if not isinstance(pool.get("questions"), dict):
        raise ValueError("候选池缺少 questions")
    return pool


def review_item_id(
    pool_version: str, question_id: str, chunk_id: str
) -> str:
    """生成盲审视图里的稳定别名，不暴露块 ID 或候选来源。"""
    digest = hashlib.sha256(
        f"{pool_version}\0{question_id}\0{chunk_id}".encode("utf-8")
    ).hexdigest()
    return f"rv-{digest[:16]}"


def _review_item_index(
    pool: Mapping[str, Any],
) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    for question_id, question in pool["questions"].items():
        for chunk_id in question["pairs"]:
            item_id = review_item_id(
                pool["pool_version"], question_id, chunk_id
            )
            index[(question_id, item_id)] = chunk_id
    return index


def _new_pair_state() -> dict[str, Any]:
    return {
        "review_status": "pending_ai",
        "ai": None,
        "human": None,
        "final": None,
        "sampling": None,
        "history": [],
    }


def _new_state(pool: Mapping[str, Any]) -> dict[str, Any]:
    questions: dict[str, dict[str, Any]] = {}
    for question_id, question in pool["questions"].items():
        questions[question_id] = {
            "pairs": {
                chunk_id: _new_pair_state()
                for chunk_id in question["pairs"]
            }
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "pool_version": pool["pool_version"],
        "annotation_version": 0,
        "sequence": 0,
        "questions": questions,
        "sampling": None,
    }


def find_pair_state(
    state: Mapping[str, Any], question_id: str, chunk_id: str
) -> dict[str, Any] | None:
    """集中查找题块对状态；不存在时返回 None。"""
    question = state.get("questions", {}).get(question_id)
    if not isinstance(question, Mapping):
        return None
    pairs = question.get("pairs")
    if not isinstance(pairs, Mapping):
        return None
    pair = pairs.get(chunk_id)
    return pair if isinstance(pair, dict) else None


def pair_state(
    state: Mapping[str, Any], question_id: str, chunk_id: str
) -> dict[str, Any]:
    """集中读取题块对状态，避免各入口重复穿透嵌套字典。"""
    pair = find_pair_state(state, question_id, chunk_id)
    if pair is None:
        raise ValueError(
            f"审核状态中不存在题块对：{question_id}/{chunk_id}"
        )
    return pair


def iter_pair_ids(
    pool: Mapping[str, Any],
) -> list[tuple[str, str]]:
    return [
        (question_id, chunk_id)
        for question_id, question in pool["questions"].items()
        for chunk_id in question["pairs"]
    ]


def _merge_state_with_pool(
    state: dict[str, Any], pool: Mapping[str, Any]
) -> dict[str, Any]:
    questions = state.setdefault("questions", {})
    for question_id, question in pool["questions"].items():
        target = questions.setdefault(question_id, {}).setdefault("pairs", {})
        for chunk_id in question["pairs"]:
            target.setdefault(chunk_id, _new_pair_state())
    previous_version = state.get("pool_version")
    if previous_version != pool["pool_version"]:
        state.setdefault("pool_version_history", []).append(
            {
                "from": previous_version,
                "to": pool["pool_version"],
                "sequence": state.get("sequence", 0),
            }
        )
        state["pool_version"] = pool["pool_version"]
    state.setdefault("annotation_version", 0)
    state.setdefault("sequence", 0)
    state.setdefault("sampling", None)
    return state


def _load_state(output_root: Path, pool: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(output_root) / STATE_FILENAME
    if not path.is_file():
        return _new_state(pool)
    state = _read_json(path, "审核状态")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("审核状态 schema_version 不受支持")
    return _merge_state_with_pool(state, pool)


def _save_state(output_root: Path, state: Mapping[str, Any]) -> None:
    _atomic_write_json(Path(output_root) / STATE_FILENAME, dict(state))


def _normalize_facets(
    facets: Any, question: Mapping[str, Any]
) -> list[str]:
    if not isinstance(facets, list) or any(
        not isinstance(item, str) for item in facets
    ):
        raise ValueError("审核要点必须是字符串列表")
    normalized = sorted(set(facets))
    allowed = set(question["question_snapshot"]["facets"])
    unknown = set(normalized) - allowed
    if unknown:
        raise ValueError(f"审核包含未知要点：{sorted(unknown)}")
    return normalized


def apply_ai_reviews(
    output_root: Path,
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """导入 AI 初审结果；同一内容重复导入不增加历史或审核量。"""
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    item_index = _review_item_index(pool)
    changed = 0
    seen: set[tuple[str, str]] = set()
    for decision in decisions:
        question_id = str(decision.get("question_id", "")).strip()
        item_id = str(decision.get("review_item_id", "")).strip()
        key = (question_id, item_id)
        if key in seen:
            raise ValueError(f"同一 AI 初审项重复出现：{question_id}/{item_id}")
        seen.add(key)
        if key not in item_index:
            raise ValueError(
                f"AI 初审项不在当前候选池：{question_id}/{item_id}"
            )
        question = pool["questions"][question_id]
        chunk_id = item_index[key]
        pair = pair_state(state, question_id, chunk_id)
        facets = _normalize_facets(decision.get("facets", []), question)
        ai_payload = {
            "facets": facets,
            "confidence": str(decision.get("confidence", "medium")),
            "uncertain": bool(decision.get("uncertain", False)),
            "rationale": str(decision.get("rationale", "")),
            "reviewer_id": str(decision.get("reviewer_id", "ai")),
            "model": str(decision.get("model", "")),
            "prompt_version": str(decision.get("prompt_version", "")),
        }
        for field in AI_EVIDENCE_FIELDS:
            if field in decision:
                ai_payload[field] = deepcopy(decision[field])
        if pair.get("ai") == ai_payload:
            continue
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair["ai"] = ai_payload
        pair["review_status"] = (
            STATUS_DISPUTED
            if ai_payload["uncertain"]
            else (
                STATUS_AI_REVIEWED_EMPTY
                if not facets
                else STATUS_AI_REVIEWED
            )
        )
        pair.setdefault("history", []).append(
            {
                "sequence": state["sequence"],
                "event": "ai_review",
                "facets": facets,
                "uncertain": ai_payload["uncertain"],
                "reviewer_id": ai_payload["reviewer_id"],
            }
        )
        changed += 1
    _save_state(output_root, state)
    counts = _status_counts(state, pool)
    return {
        "processed": len(decisions),
        "changed": changed,
        "ai_reviewed": len(decisions),
        "status_counts": dict(sorted(counts.items())),
        "pool_version": pool["pool_version"],
    }


def _status_counts(
    state: Mapping[str, Any], pool: Mapping[str, Any]
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for question_id, chunk_id in iter_pair_ids(pool):
        counts[pair_state(state, question_id, chunk_id)["review_status"]] += 1
    return dict(sorted(counts.items()))


def screen_ai_reviews(
    output_root: Path,
    *,
    scorer: Any | None = None,
    dense_dir: Path | None = None,
    store_options: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """用固定 BGE-M3 语义模型初筛尚未处理的题块对。

    推理只使用题目 facet 文本与候选块正文/块向量。初始证据映射不会进入
    推理输入；命中支持阈值记正例，低于空集阈值记空，灰区记争议交人工裁决。
    """
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    if scorer is None:
        scorer = BgeDenseSemanticScorer(
            dense_dir=dense_dir,
            store_options=store_options,
        )
    identity = dict(scorer.identity)
    decisions: list[dict[str, Any]] = []
    for question_id, question in pool["questions"].items():
        facet_texts = {
            str(facet_id): str(facet_text)
            for facet_id, facet_text in question["question_snapshot"][
                "facets"
            ].items()
        }
        for chunk_id, metadata in question["pairs"].items():
            pair = pair_state(state, question_id, chunk_id)
            if pair.get("ai") is not None:
                continue
            item_id = review_item_id(
                pool["pool_version"], question_id, chunk_id
            )
            decisions.append(
                semantic_review_decision(
                    question_id=question_id,
                    review_item_id=item_id,
                    facet_texts=facet_texts,
                    chunk_id=chunk_id,
                    text=str(metadata.get("text", "")),
                    scorer=scorer,
                )
            )
    if not decisions:
        return {
            "processed": 0,
            "changed": 0,
            "ai_reviewed": 0,
            "status_counts": _status_counts(state, pool),
            "pool_version": pool["pool_version"],
            "semantic_model": identity,
            "thresholds": dict(THRESHOLDS),
        }
    result = apply_ai_reviews(output_root, decisions)
    result.update(
        {
            "semantic_model": identity,
            "thresholds": dict(THRESHOLDS),
        }
    )
    return result


def _human_status(pair: Mapping[str, Any]) -> str:
    if pair.get("final") is not None:
        facets = pair["final"].get("facets", [])
        return "reviewed_empty" if not facets else "reviewed"
    status = pair.get("review_status", STATUS_PENDING_AI)
    if status in DISPUTED_STATUSES:
        return "disputed"
    if status in {
        STATUS_PENDING_AI,
        STATUS_AI_REVIEWED,
        STATUS_AI_REVIEWED_EMPTY,
    }:
        return "pending_human"
    return "pending_human"


def build_blind_view(
    output_root: Path,
    question_id: str,
    *,
    include_ai: bool = False,
) -> dict[str, Any]:
    """生成只含内容与出处的审核视图，默认隐藏 AI 意见和方法来源。"""
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    if question_id not in pool["questions"]:
        raise ValueError(f"候选池中没有题目：{question_id}")
    question = pool["questions"][question_id]
    pairs = question["pairs"]

    final_members: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for chunk_id in pairs:
        entry = pair_state(state, question_id, chunk_id)
        final = entry.get("final")
        if final is not None and final.get("facets"):
            final_members[tuple(sorted(final["facets"]))].append(chunk_id)

    order = sorted(
        pairs,
        key=lambda chunk_id: review_item_id(
            pool["pool_version"], question_id, chunk_id
        ),
    )
    items: list[dict[str, Any]] = []
    for chunk_id in order:
        metadata = pairs[chunk_id]
        entry = pair_state(state, question_id, chunk_id)
        final = entry.get("final")
        final_facets = sorted(final["facets"]) if final is not None else None
        equivalent = bool(
            final_facets
            and len(final_members[tuple(final_facets)]) > 1
        )
        item: dict[str, Any] = {
            "review_item_id": review_item_id(
                pool["pool_version"], question_id, chunk_id
            ),
            "text": metadata["text"],
            "source": {
                "paper_id": metadata["paper_id"],
                "title": metadata.get("title", ""),
                "section": metadata.get("section", ""),
                "line_start": metadata["line_start"],
                "line_end": metadata["line_end"],
                "source_path": metadata["source_path"],
            },
            "review_status": _human_status(entry),
            "final_facets": final_facets,
            "supports_multiple_facets": bool(
                final_facets and len(final_facets) > 1
            ),
            "equivalent_evidence": equivalent,
        }
        if include_ai:
            item["ai_review"] = entry.get("ai")
            item["chunk_id"] = chunk_id
        items.append(item)
    return {
        "pool_version": pool["pool_version"],
        "annotation_version": state["annotation_version"],
        "question": question["question_snapshot"],
        "items": items,
        "ai_included": include_ai,
    }


def _all_chunk_ids(pool: Mapping[str, Any]) -> list[tuple[str, str]]:
    return iter_pair_ids(pool)


def _queue_item_id(pool: Mapping[str, Any], question_id: str, chunk_id: str) -> str:
    return review_item_id(pool["pool_version"], question_id, chunk_id)


def _queue_item_pairs(
    pool: Mapping[str, Any], sampling: Mapping[str, Any]
) -> set[tuple[str, str]]:
    result = {
        (question_id, chunk_id)
        for item in sampling.get("items", [])
        for question_id, chunk_id in [
            (item["question_id"], item["chunk_id"])
        ]
    }
    return result


def _queue_item_ids(sampling: Mapping[str, Any] | None) -> set[str]:
    if not sampling:
        return set()
    return {
        str(item["review_item_id"])
        for item in sampling.get("items", [])
    }


def _seeded_order(
    pairs: Sequence[tuple[str, str]],
    *,
    seed: int,
    salt: str,
) -> list[tuple[str, str]]:
    return sorted(
        pairs,
        key=lambda pair: hashlib.sha256(
            f"{seed}\0{salt}\0{pair[0]}\0{pair[1]}".encode("utf-8")
        ).hexdigest(),
    )


def _mark_queue_items(
    state: dict[str, Any],
    pool: Mapping[str, Any],
    pairs: Sequence[tuple[str, str]],
    *,
    reason: str,
    round_number: int,
    seed: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for question_id, chunk_id in pairs:
        pair = pair_state(state, question_id, chunk_id)
        pair["sampling"] = {
            "reason": reason,
            "round": round_number,
            "seed": seed,
        }
        items.append(
            {
                "question_id": question_id,
                "chunk_id": chunk_id,
                "review_item_id": _queue_item_id(
                    pool, question_id, chunk_id
                ),
                "reason": reason,
                "round": round_number,
            }
        )
    return items


def _require_complete_ai_review(
    state: Mapping[str, Any], pool: Mapping[str, Any]
) -> None:
    missing = [
        (question_id, chunk_id)
        for question_id, chunk_id in _all_chunk_ids(pool)
        if pair_state(state, question_id, chunk_id).get("ai") is None
        and pair_state(state, question_id, chunk_id).get("final") is None
    ]
    if missing:
        raise ValueError(
            f"仍有 {len(missing)} 个候选未完成 AI 初审，不能开始人工抽样"
        )


def _sampling_stats(
    state: Mapping[str, Any], pool: Mapping[str, Any]
) -> dict[str, Any]:
    sampling = _state_sampling(state) or {}
    queue_ids = _queue_item_ids(sampling)
    sample_reviewed = 0
    sample_agreed = 0
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        meta = pair.get("sampling") or {}
        if meta.get("reason") not in {"sample", "expansion"}:
            continue
        if pair.get("human") is None:
            continue
        sample_reviewed += 1
        if sorted(pair["ai"].get("facets", [])) == sorted(
            pair["human"].get("facets", [])
        ):
            sample_agreed += 1
    actual_human = sum(
        1
        for question_id, chunk_id in _all_chunk_ids(pool)
        if pair_state(state, question_id, chunk_id).get("human") is not None
    )
    return {
        "queue_count": len(queue_ids),
        "pending_queue_count": sum(
            1
            for question_id, chunk_id in _all_chunk_ids(pool)
            if _queue_item_id(pool, question_id, chunk_id) in queue_ids
            and pair_state(state, question_id, chunk_id).get("human") is None
        ),
        "actual_human_reviewed_pairs": actual_human,
        "completed_sample_pairs": sample_reviewed,
        "sample_agreed_pairs": sample_agreed,
        "sample_agreement_rate": (
            sample_agreed / sample_reviewed if sample_reviewed else None
        ),
    }


def _state_sampling(
    state: Mapping[str, Any],
) -> dict[str, Any] | None:
    sampling = state.get("sampling")
    if not isinstance(sampling, dict):
        return None
    nested = sampling.get("sampling")
    if isinstance(nested, dict) and "items" not in sampling:
        return nested
    return sampling


def create_human_review_queue(
    output_root: Path,
    *,
    seed: int | None = None,
    fraction: float = 0.1,
    expand_fraction: float | None = None,
) -> dict[str, Any]:
    """为全部 AI 存疑项与其余题块对的 10% 创建并持久化人工队列。"""
    if not 0 <= fraction <= 1:
        raise ValueError("抽查比例必须在 0 到 1 之间")
    if expand_fraction is not None and not 0 <= expand_fraction <= 1:
        raise ValueError("扩大复核比例必须在 0 到 1 之间")
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    _require_complete_ai_review(state, pool)
    existing = _state_sampling(state)
    if existing:
        existing_sampling = existing
        state["sampling"] = existing_sampling
        if seed is not None and int(seed) != int(existing_sampling["seed"]):
            if _sampling_stats(state, pool)["actual_human_reviewed_pairs"]:
                raise ValueError("已有实际人审记录，不能更换抽样种子")
        return {
            "sampling": existing_sampling,
            "items": list(existing_sampling.get("items", [])),
            "stats": _sampling_stats(state, pool),
        }
    if seed is None:
        seed = 20261221
    if expand_fraction is None:
        expand_fraction = fraction

    dispute_pairs: list[tuple[str, str]] = []
    remaining_pairs: list[tuple[str, str]] = []
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        if pair["ai"].get("uncertain"):
            dispute_pairs.append((question_id, chunk_id))
        else:
            remaining_pairs.append((question_id, chunk_id))
    requested = math.ceil(len(remaining_pairs) * fraction)
    sample_pairs = _seeded_order(
        remaining_pairs,
        seed=int(seed),
        salt=f"{pool['pool_version']}:sample",
    )[:requested]
    items = _mark_queue_items(
        state,
        pool,
        dispute_pairs,
        reason="dispute",
        round_number=1,
        seed=int(seed),
    )
    items.extend(
        _mark_queue_items(
            state,
            pool,
            sample_pairs,
            reason="sample",
            round_number=1,
            seed=int(seed),
        )
    )
    sampling = {
        "seed": int(seed),
        "fraction": fraction,
        "expand_fraction": expand_fraction,
        "round": 1,
        "pool_version": pool["pool_version"],
        "dispute_count": len(dispute_pairs),
        "random_population_count": len(remaining_pairs),
        "requested_sample_count": requested,
        "sample_count": len(sample_pairs),
        "dispute_item_ids": [
            _queue_item_id(pool, question_id, chunk_id)
            for question_id, chunk_id in dispute_pairs
        ],
        "sample_item_ids": [
            _queue_item_id(pool, question_id, chunk_id)
            for question_id, chunk_id in sample_pairs
        ],
        "items": items,
        "expansion_rounds": [],
    }
    state["sampling"] = sampling
    _save_state(output_root, state)
    return {
        "sampling": sampling,
        "items": items,
        "stats": _sampling_stats(state, pool),
    }


def _human_decision(
    decision: Mapping[str, Any],
    question: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "facets": _normalize_facets(decision.get("facets", []), question),
        "reviewer_id": str(decision.get("reviewer_id", "")).strip(),
        "rationale": str(decision.get("rationale", "")),
    }


def apply_human_reviews(
    output_root: Path,
    decisions: Sequence[Mapping[str, Any]],
    *,
    agreement_threshold: float = 0.8,
    min_sample_reviews: int = 5,
) -> dict[str, Any]:
    """记录人工抽查或裁决；抽查不一致时按配置扩大复核范围。"""
    if not 0 <= agreement_threshold <= 1:
        raise ValueError("一致率阈值必须在 0 到 1 之间")
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    _require_complete_ai_review(state, pool)
    sampling = _state_sampling(state)
    if not sampling:
        raise ValueError("尚未创建人工审核队列")
    item_index = _review_item_index(pool)
    queue_ids = _queue_item_ids(sampling)
    seen: set[tuple[str, str]] = set()
    for decision in decisions:
        question_id = str(decision.get("question_id", "")).strip()
        item_id = str(decision.get("review_item_id", "")).strip()
        key = (question_id, item_id)
        if key in seen:
            raise ValueError(f"同一人工审核项重复出现：{question_id}/{item_id}")
        seen.add(key)
        if item_id not in queue_ids or key not in item_index:
            raise ValueError(f"审核项不在当前人工队列：{question_id}/{item_id}")
        question = pool["questions"][question_id]
        chunk_id = item_index[key]
        pair = pair_state(state, question_id, chunk_id)
        human = _human_decision(decision, question)
        if not human["reviewer_id"]:
            raise ValueError("人工审核必须填写 reviewer_id")
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair["human"] = human
        ai_facets = sorted(pair["ai"].get("facets", []))
        human_facets = human["facets"]
        sampling_meta = pair.get("sampling") or {}
        reason = sampling_meta.get("reason")

        if pair["review_status"] in DISPUTED_STATUSES:
            pair["final"] = {
                "facets": human_facets,
                "source": "human_adjudication",
                "reviewer_id": human["reviewer_id"],
                "rationale": human["rationale"],
            }
            pair["review_status"] = (
                STATUS_ADJUDICATED_EMPTY
                if not human_facets
                else STATUS_ADJUDICATED
            )
        elif reason in {"sample", "expansion"} and human_facets != ai_facets:
            pair["final"] = None
            pair["review_status"] = STATUS_DISPUTED_AFTER_REVIEW
        else:
            pair["final"] = {
                "facets": human_facets,
                "source": "human_confirmation",
                "reviewer_id": human["reviewer_id"],
                "rationale": human["rationale"],
            }
            pair["review_status"] = (
                STATUS_HUMAN_CONFIRMED_EMPTY
                if not human_facets
                else STATUS_HUMAN_CONFIRMED
            )
        pair.setdefault("history", []).append(
            {
                "sequence": state["sequence"],
                "event": "human_review",
                "facets": human_facets,
                "reviewer_id": human["reviewer_id"],
                "sampling_reason": reason,
            }
        )

    stats = _sampling_stats(state, pool)
    expanded = False
    added = 0
    if (
        decisions
        and stats["pending_queue_count"] == 0
        and stats["completed_sample_pairs"] >= min_sample_reviews
        and stats["sample_agreement_rate"] is not None
        and stats["sample_agreement_rate"] < agreement_threshold
    ):
        queued = _queue_item_pairs(pool, sampling)
        remaining = [
            pair
            for pair in _all_chunk_ids(pool)
            if pair not in queued
        ]
        requested = math.ceil(
            len(remaining) * float(sampling["expand_fraction"])
        )
        chosen = _seeded_order(
            remaining,
            seed=int(sampling["seed"]),
            salt=(
                f"{pool['pool_version']}:expand:"
                f"{len(sampling['expansion_rounds']) + 1}"
            ),
        )[:requested]
        if chosen:
            round_number = int(sampling["round"]) + 1
            added_items = _mark_queue_items(
                state,
                pool,
                chosen,
                reason="expansion",
                round_number=round_number,
                seed=int(sampling["seed"]),
            )
            sampling["items"].extend(added_items)
            sampling["round"] = round_number
            sampling["expansion_rounds"].append(
                {
                    "round": round_number,
                    "reason": "sample_agreement_below_threshold",
                    "agreement_rate": stats["sample_agreement_rate"],
                    "threshold": agreement_threshold,
                    "candidate_count": len(remaining),
                    "added_count": len(chosen),
                    "review_item_ids": [
                        item["review_item_id"] for item in added_items
                    ],
                }
            )
            expanded = True
            added = len(chosen)
    if decisions:
        _snapshot_annotation_version(
            output_root,
            state,
            pool,
            reason="人工抽查或争议裁决",
        )
    _save_state(output_root, state)
    stats = _sampling_stats(state, pool)
    return {
        **stats,
        "processed": len(decisions),
        "systematic_expansion_triggered": expanded,
        "systematic_expansion_added": added,
    }


def accept_ai_reviews(
    output_root: Path,
    *,
    reason: str = "人工完成争议与抽查后显式接受未入队 AI 初筛项",
) -> dict[str, Any]:
    """显式收口：仅把未入队且非争议的 AI 初筛项记为最终标注。

    该步骤要求已存在实际人工审核记录、人工队列没有待审项、且所有争议均已
    裁决。系统性分歧触发扩大复核后，新入队项未完成时同样拒绝收口。
    """
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    _require_complete_ai_review(state, pool)
    sampling = _state_sampling(state)
    if not sampling:
        raise ValueError("尚未创建人工审核队列，不能接受 AI 初筛结果")
    stats = _sampling_stats(state, pool)
    if stats["actual_human_reviewed_pairs"] <= 0:
        raise ValueError("尚无实际人工审核记录，不能接受 AI 初筛结果")
    if stats["pending_queue_count"] > 0:
        raise ValueError(
            f"人工队列仍有 {stats['pending_queue_count']} 项未完成，"
            "不能接受 AI 初筛结果"
        )
    queued_pairs = _queue_item_pairs(pool, sampling)
    unresolved_disputes: list[tuple[str, str]] = []
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        if pair.get("final") is not None:
            continue
        if (
            pair.get("review_status") in DISPUTED_STATUSES
            or (pair.get("ai") or {}).get("uncertain")
        ):
            unresolved_disputes.append((question_id, chunk_id))
    if unresolved_disputes:
        raise ValueError(
            f"仍有 {len(unresolved_disputes)} 个争议项未裁决，"
            "不能接受 AI 初筛结果"
        )
    accepted = 0
    accepted_positive = 0
    accepted_empty = 0
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        if pair.get("final") is not None:
            continue
        if (question_id, chunk_id) in queued_pairs:
            raise ValueError(
                f"人工队列项尚未形成最终结论：{question_id}/{chunk_id}"
            )
        ai = pair.get("ai") or {}
        facets = sorted(ai.get("facets", []))
        final: dict[str, Any] = {
            "facets": facets,
            "source": "ai_initial",
            "reviewer_id": ai.get("reviewer_id", "ai"),
            "rationale": ai.get("rationale", ""),
            "model": ai.get("model", ""),
            "prompt_version": ai.get("prompt_version", ""),
            "sampling": {
                "reason": "not_sampled",
                "status": "outside_dispute_and_random_sample",
                "seed": sampling.get("seed"),
                "fraction": sampling.get("fraction"),
                "expand_fraction": sampling.get("expand_fraction"),
                "round": sampling.get("round"),
                "pool_version": pool["pool_version"],
                "note": "非争议且未被随机抽查；人工队列完成后显式接受 AI 初筛",
            },
        }
        for field in (
            "model_identity",
            "input_format",
            "score_type",
            "thresholds",
            "facet_scores",
            "max_facet_score",
            "uncertain_facets",
            "uncertain_interval",
            "score_margin_to_support",
            "score_margin_to_empty",
            "decision_kind",
            "calibration",
        ):
            if field in ai:
                final[field] = deepcopy(ai[field])
        pair["final"] = final
        pair["review_status"] = (
            STATUS_AI_ACCEPTED_EMPTY if not facets else STATUS_AI_ACCEPTED
        )
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair.setdefault("history", []).append(
            {
                "sequence": state["sequence"],
                "event": "accept_ai_initial",
                "facets": facets,
                "sampling_reason": "not_sampled",
                "reviewer_id": ai.get("reviewer_id", "ai"),
            }
        )
        accepted += 1
        if facets:
            accepted_positive += 1
        else:
            accepted_empty += 1
    if accepted == 0:
        return {
            "accepted_pairs": 0,
            "accepted_positive_pairs": 0,
            "accepted_empty_pairs": 0,
            "annotation_version": state["annotation_version"],
            "pool_version": pool["pool_version"],
            **stats,
        }
    state["ai_acceptance"] = {
        "pool_version": pool["pool_version"],
        "sampling_seed": sampling.get("seed"),
        "sampling_fraction": sampling.get("fraction"),
        "expand_fraction": sampling.get("expand_fraction"),
        "expansion_round_count": len(sampling.get("expansion_rounds", [])),
        "actual_human_reviewed_pairs": stats["actual_human_reviewed_pairs"],
        "sample_agreement_rate": stats["sample_agreement_rate"],
        "accepted_ai_pairs": accepted,
        "accepted_ai_positive_pairs": accepted_positive,
        "accepted_ai_empty_pairs": accepted_empty,
        "rule": (
            "人工完成全部争议与抽查且无未决争议/待审队列后，显式接受"
            "未入队非争议项的 AI 初筛结果"
        ),
    }
    snapshot = _snapshot_annotation_version(
        output_root, state, pool, reason=reason
    )
    _save_state(output_root, state)
    return {
        "accepted_pairs": accepted,
        "accepted_positive_pairs": accepted_positive,
        "accepted_empty_pairs": accepted_empty,
        "annotation_version": snapshot["annotation_version"],
        "pool_version": pool["pool_version"],
        **_sampling_stats(state, pool),
    }


def accept_ai_without_human_review(
    output_root: Path,
    *,
    reviewer_id: str,
    reason: str,
    accepted_at: str | None = None,
) -> dict[str, Any]:
    """记录人工整批弃核决定，并原样接受尚未裁决的 AI 初筛结果。

    该操作不增加人工审核计数，也不改变 ``formal_selection_ready`` 的人工
    门槛。它只把真实用户的明确授权记录为独立来源，使后续报告可以在
    “用户整批接受 AI、未经逐项人工复核”的条件下重放和计分。
    """
    reviewer = str(reviewer_id).strip()
    waiver_reason = str(reason).strip()
    if not reviewer:
        raise ValueError("整批弃核接受必须填写 reviewer_id")
    if not waiver_reason:
        raise ValueError("整批弃核接受必须填写理由")

    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    _require_complete_ai_review(state, pool)
    timestamp = (
        str(accepted_at).strip()
        if accepted_at is not None and str(accepted_at).strip()
        else datetime.now(timezone.utc).isoformat()
    )

    accepted = 0
    accepted_positive = 0
    accepted_empty = 0
    uncertain_as_empty = 0
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        if pair.get("final") is not None:
            continue
        ai = pair.get("ai") or {}
        facets = sorted(ai.get("facets", []))
        uncertain = bool(ai.get("uncertain"))
        if uncertain and not facets:
            uncertain_as_empty += 1
        final: dict[str, Any] = {
            "facets": facets,
            "source": USER_WAIVED_AI_SOURCE,
            "reviewer_id": reviewer,
            "rationale": waiver_reason,
            "model": ai.get("model", ""),
            "prompt_version": ai.get("prompt_version", ""),
            "sampling": {
                "reason": "user_waived_without_item_review",
                "status": "user_authorized_bulk_acceptance",
                "pool_version": pool["pool_version"],
                "note": "用户明确放弃逐项复核，原样接受当前 AI 初筛 facets",
            },
            "waiver": {
                "decision": "accept_ai_without_item_review",
                "reviewer_id": reviewer,
                "reason": waiver_reason,
                "accepted_at": timestamp,
                "ai_decision_policy": "accept_current_ai_facets_as_is",
                "uncertain_with_empty_ai_facets": uncertain,
            },
        }
        for field in AI_EVIDENCE_FIELDS:
            if field in ai:
                final[field] = deepcopy(ai[field])
        pair["final"] = final
        pair["review_status"] = (
            STATUS_USER_WAIVED_AI_EMPTY
            if not facets
            else STATUS_USER_WAIVED_AI
        )
        state["sequence"] = int(state.get("sequence", 0)) + 1
        pair.setdefault("history", []).append(
            {
                "sequence": state["sequence"],
                "event": "user_waived_human_review",
                "facets": facets,
                "reviewer_id": reviewer,
                "reason": waiver_reason,
                "accepted_at": timestamp,
                "ai_decision_policy": "accept_current_ai_facets_as_is",
                "uncertain_with_empty_ai_facets": uncertain,
            }
        )
        accepted += 1
        if facets:
            accepted_positive += 1
        else:
            accepted_empty += 1

    if accepted == 0 and isinstance(state.get("user_ai_waiver"), Mapping):
        return {
            "accepted_pairs": 0,
            "accepted_positive_pairs": 0,
            "accepted_empty_pairs": 0,
            "uncertain_accepted_as_empty_pairs": 0,
            "annotation_version": state["annotation_version"],
            "pool_version": pool["pool_version"],
            "reviewer_id": state["user_ai_waiver"].get("reviewer_id"),
            **_sampling_stats(state, pool),
        }

    stats = _sampling_stats(state, pool)
    state["user_ai_waiver"] = {
        "pool_version": pool["pool_version"],
        "reviewer_id": reviewer,
        "reason": waiver_reason,
        "accepted_at": timestamp,
        "decision": "accept_ai_without_item_review",
        "scope": "all_pairs_without_final_annotation",
        "ai_decision_policy": "accept_current_ai_facets_as_is",
        "uncertain_with_empty_ai_facets": uncertain_as_empty,
        "accepted_ai_pairs": accepted,
        "accepted_ai_positive_pairs": accepted_positive,
        "accepted_ai_empty_pairs": accepted_empty,
        "actual_human_reviewed_pairs": stats["actual_human_reviewed_pairs"],
        "person_review_claim": False,
        "note": (
            "这是用户整批弃核决定，不是逐项人工盲审；"
            "报告必须保留未人工复核标记"
        ),
    }
    snapshot = _snapshot_annotation_version(
        output_root,
        state,
        pool,
        reason=(
            f"用户整批弃核接受 AI 初筛结果：{waiver_reason}"
        ),
    )
    _save_state(output_root, state)
    return {
        "accepted_pairs": accepted,
        "accepted_positive_pairs": accepted_positive,
        "accepted_empty_pairs": accepted_empty,
        "uncertain_accepted_as_empty_pairs": uncertain_as_empty,
        "annotation_version": snapshot["annotation_version"],
        "pool_version": pool["pool_version"],
        "reviewer_id": reviewer,
        **_sampling_stats(state, pool),
    }


def label_with_ai_agent(
    output_root: Path,
    decisions: Sequence[Mapping[str, Any]],
    *,
    reviewer_id: str,
    policy: str,
    labeled_at: str | None = None,
) -> dict[str, Any]:
    """由 AI 标注者完成统一标注，不记作人工复核。

    决策文件中的题块对表示 AI 标注者逐项复核后的最终 facets。未列入决策
    文件的题块保留高置信初筛结果，但来源单独记为初筛接受，便于后续追溯
    逐项复核量和仍需补查的范围。
    """
    reviewer = str(reviewer_id).strip()
    labeling_policy = str(policy).strip()
    if not reviewer:
        raise ValueError("AI 标注必须填写 reviewer_id")
    if not labeling_policy:
        raise ValueError("AI 标注必须填写 policy")

    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    _require_complete_ai_review(state, pool)
    timestamp = (
        str(labeled_at).strip()
        if labeled_at is not None and str(labeled_at).strip()
        else datetime.now(timezone.utc).isoformat()
    )

    reviewed: dict[tuple[str, str], dict[str, Any]] = {}
    for decision in decisions:
        question_id = str(decision.get("question_id", "")).strip()
        chunk_id = str(decision.get("chunk_id", "")).strip()
        key = (question_id, chunk_id)
        if key in reviewed:
            raise ValueError(
                f"同一 AI 标注项重复出现：{question_id}/{chunk_id}"
            )
        question = pool["questions"].get(question_id)
        if question is None or chunk_id not in question["pairs"]:
            raise ValueError(
                f"AI 标注项不在当前候选池：{question_id}/{chunk_id}"
            )
        reviewed[key] = {
            "facets": _normalize_facets(
                decision.get("facets", []), question
            ),
            "rationale": str(decision.get("rationale", "")).strip(),
        }

    changed = 0
    adjudicated = 0
    screen_accepted = 0
    positive_pairs = 0
    empty_pairs = 0
    for question_id, chunk_id in _all_chunk_ids(pool):
        pair = pair_state(state, question_id, chunk_id)
        ai = pair.get("ai") or {}
        decision = reviewed.get((question_id, chunk_id))
        is_reviewed = decision is not None
        facets = (
            decision["facets"]
            if decision is not None
            else sorted(ai.get("facets", []))
        )
        source = (
            STATUS_AI_AGENT_ADJUDICATED
            if is_reviewed
            else STATUS_AI_AGENT_SCREEN_ACCEPTED
        )
        rationale = (
            decision["rationale"]
            if decision is not None
            else "保留高置信 AI 初筛，未纳入本次逐项复核范围"
        )
        if not rationale:
            rationale = "逐项复核后维持当前 AI 初筛结论"
        final: dict[str, Any] = {
            "facets": facets,
            "source": source,
            "reviewer_id": reviewer,
            "rationale": rationale,
            "model": ai.get("model", ""),
            "prompt_version": ai.get("prompt_version", ""),
            "labeling": {
                "decision": "ai_label_without_human_review",
                "policy": labeling_policy,
                "reviewer_id": reviewer,
                "reviewed_by_agent": is_reviewed,
                "human_review_claim": False,
                "labeled_at": timestamp,
            },
        }
        for field in AI_EVIDENCE_FIELDS:
            if field in ai:
                final[field] = deepcopy(ai[field])
        if pair.get("final") != final:
            state["sequence"] = int(state.get("sequence", 0)) + 1
            pair["final"] = final
            pair["review_status"] = (
                (
                    STATUS_AI_AGENT_ADJUDICATED_EMPTY
                    if not facets
                    else STATUS_AI_AGENT_ADJUDICATED
                )
                if is_reviewed
                else (
                    STATUS_AI_AGENT_SCREEN_ACCEPTED_EMPTY
                    if not facets
                    else STATUS_AI_AGENT_SCREEN_ACCEPTED
                )
            )
            pair.setdefault("history", []).append(
                {
                    "sequence": state["sequence"],
                    "event": "ai_agent_label",
                    "facets": facets,
                    "reviewer_id": reviewer,
                    "reviewed_by_agent": is_reviewed,
                    "policy": labeling_policy,
                    "labeled_at": timestamp,
                }
            )
            changed += 1
        adjudicated += int(is_reviewed)
        screen_accepted += int(not is_reviewed)
        positive_pairs += int(bool(facets))
        empty_pairs += int(not facets)

    if (
        changed == 0
        and isinstance(state.get("ai_agent_labeling"), Mapping)
        and state["ai_agent_labeling"].get("reviewed_pairs")
        == len(reviewed)
    ):
        return {
            "changed": 0,
            "total_pairs": adjudicated + screen_accepted,
            "reviewed_pairs": adjudicated,
            "screen_accepted_pairs": screen_accepted,
            "positive_pairs": positive_pairs,
            "empty_pairs": empty_pairs,
            "annotation_version": state["annotation_version"],
            "pool_version": pool["pool_version"],
            "reviewer_id": reviewer,
        }

    state["ai_agent_labeling"] = {
        "pool_version": pool["pool_version"],
        "reviewer_id": reviewer,
        "policy": labeling_policy,
        "labeled_at": timestamp,
        "decision": "ai_label_without_human_review",
        "scope": "all_pairs_in_pool",
        "total_pairs": adjudicated + screen_accepted,
        "reviewed_pairs": adjudicated,
        "screen_accepted_pairs": screen_accepted,
        "positive_pairs": positive_pairs,
        "empty_pairs": empty_pairs,
        "human_review_claim": False,
        "note": "AI 标注取代先前整批弃核口径；逐项复核和初筛接受分开记录",
    }
    state.pop("user_ai_waiver", None)
    snapshot = _snapshot_annotation_version(
        output_root,
        state,
        pool,
        reason=f"AI 标注者完成统一标注：{labeling_policy}",
    )
    _save_state(output_root, state)
    return {
        "changed": changed,
        "total_pairs": adjudicated + screen_accepted,
        "reviewed_pairs": adjudicated,
        "screen_accepted_pairs": screen_accepted,
        "positive_pairs": positive_pairs,
        "empty_pairs": empty_pairs,
        "annotation_version": snapshot["annotation_version"],
        "pool_version": pool["pool_version"],
        "reviewer_id": reviewer,
    }


def build_review_queue_view(
    output_root: Path,
    *,
    hide_ai: bool = True,
) -> dict[str, Any]:
    """返回当前人工队列；抽查时隐藏 AI 初审意见。"""
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    state = _load_state(output_root, pool)
    sampling = _state_sampling(state)
    if not sampling:
        return {
            "pool_version": pool["pool_version"],
            "annotation_version": state["annotation_version"],
            "items": [],
            "stats": _sampling_stats(state, pool),
        }
    queue_by_id = {
        item["review_item_id"]: item for item in sampling.get("items", [])
    }
    items: list[dict[str, Any]] = []
    for question_id, question in pool["questions"].items():
        view = build_blind_view(
            output_root, question_id, include_ai=not hide_ai
        )
        for item in view["items"]:
            queued = queue_by_id.get(item["review_item_id"])
            if queued is None:
                continue
            item["question_id"] = question_id
            item["queue_reason"] = queued["reason"]
            item["queue_round"] = queued["round"]
            items.append(item)
    items.sort(key=lambda item: (item["queue_round"], item["review_item_id"]))
    return {
        "pool_version": pool["pool_version"],
        "annotation_version": state["annotation_version"],
        "seed": sampling["seed"],
        "fraction": sampling["fraction"],
        "sampling": sampling,
        "items": items,
        "stats": _sampling_stats(state, pool),
    }


def _annotation_payload(
    state: Mapping[str, Any],
    pool: Mapping[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    for question_id, question in pool["questions"].items():
        reviewed: dict[str, list[str]] = {}
        reviewed_provenance: dict[str, dict[str, Any]] = {}
        pending: list[str] = []
        disputed: list[str] = []
        for chunk_id in question["pairs"]:
            pair = pair_state(state, question_id, chunk_id)
            final = pair.get("final")
            if final is not None:
                reviewed[chunk_id] = sorted(final.get("facets", []))
                ai = pair.get("ai") or {}
                reviewed_provenance[chunk_id] = {
                    "final": deepcopy(final),
                    "final_source": final.get("source"),
                    "reviewer_id": final.get("reviewer_id"),
                    "sampling": deepcopy(
                        pair.get("sampling") or final.get("sampling")
                    ),
                    "ai_model": ai.get("model"),
                    "ai_uncertain": ai.get("uncertain"),
                    "ai_thresholds": deepcopy(ai.get("thresholds")),
                }
            elif pair.get("review_status") in {
                STATUS_DISPUTED,
                STATUS_DISPUTED_AFTER_REVIEW,
            }:
                disputed.append(chunk_id)
            else:
                pending.append(chunk_id)
        questions[question_id] = {
            "reviewed_pool": reviewed,
            "reviewed_provenance": reviewed_provenance,
            "pending": sorted(pending),
            "disputed": sorted(disputed),
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "annotation_version": state["annotation_version"],
        "pool_version": pool["pool_version"],
        "created_sequence": state["sequence"],
        "reason": reason,
        "questions": questions,
    }
    if isinstance(state.get("ai_acceptance"), Mapping):
        payload["ai_acceptance"] = deepcopy(state["ai_acceptance"])
    if isinstance(state.get("user_ai_waiver"), Mapping):
        payload["user_ai_waiver"] = deepcopy(state["user_ai_waiver"])
    if isinstance(state.get("ai_agent_labeling"), Mapping):
        payload["ai_agent_labeling"] = deepcopy(
            state["ai_agent_labeling"]
        )
    if isinstance(state.get("label_governance"), Mapping):
        payload["label_governance"] = deepcopy(
            state["label_governance"]
        )
    return payload


def _snapshot_annotation_version(
    output_root: Path,
    state: dict[str, Any],
    pool: Mapping[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    state["annotation_version"] = int(state.get("annotation_version", 0)) + 1
    payload = _annotation_payload(state, pool, reason=reason)
    directory = Path(output_root) / ANNOTATIONS_DIR
    _atomic_write_json(
        directory / f"review-v{state['annotation_version']:04d}.json",
        payload,
    )
    _atomic_write_json(
        Path(output_root) / CURRENT_ANNOTATIONS,
        payload,
    )
    return payload


def load_annotation_version(
    output_root: Path, version: int
) -> dict[str, Any]:
    path = (
        Path(output_root)
        / ANNOTATIONS_DIR
        / f"review-v{int(version):04d}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"标注版本不存在：v{version}")
    return _read_json(path, "标注版本")


def add_equivalent_evidence(
    output_root: Path,
    *,
    question_id: str,
    chunk_id: str,
    facets: Sequence[str],
    reviewer_id: str,
    rationale: str,
    chunks: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """补入等价证据，保留旧候选池与旧标注版本。"""
    output_root = Path(output_root)
    pool = _load_pool(output_root)
    if question_id not in pool["questions"]:
        raise ValueError(f"候选池中没有题目：{question_id}")
    question = pool["questions"][question_id]
    normalized = _normalize_facets(list(facets), question)
    if not str(reviewer_id).strip():
        raise ValueError("补入等价证据必须填写 reviewer_id")
    chunk_map = _chunk_index(
        chunks if chunks is not None else load_chunk_records()
    )
    if chunk_id not in chunk_map:
        raise ValueError(f"块 ID 不在当前块库：{chunk_id}")
    state = _load_state(output_root, pool)
    existing_pair = question["pairs"].get(chunk_id)
    existing_state = find_pair_state(state, question_id, chunk_id)
    if (
        existing_pair is not None
        and existing_state is not None
        and existing_state.get("final") is not None
        and sorted(existing_state["final"].get("facets", [])) == normalized
        and existing_state.get("human", {}).get("reviewer_id")
        == str(reviewer_id)
    ):
        return {
            "changed": False,
            "pool_changed": False,
            "annotation_version": state["annotation_version"],
            "pool_version": pool["pool_version"],
        }

    pool_changed = existing_pair is None
    if pool_changed:
        updated_pool = deepcopy(pool)
        updated_pool.pop("pool_version", None)
        updated_pool["questions"][question_id]["pairs"][chunk_id] = {
            **_pair_metadata(chunk_map[chunk_id]),
            "sources": [
                {
                    "run_dir": "manual",
                    "run_id": "manual-equivalent",
                    "run_version": f"annotation-{state.get('sequence', 0) + 1}",
                    "protocol": "manual",
                    "method": "review_addition",
                    "rank": None,
                    "score": None,
                }
            ],
            "initial_positive": False,
            "initial_facets": [],
        }
        updated_pool["pool_version"] = _canonical_sha256(updated_pool)
        _atomic_write_json(
            output_root / "pool" / "pool.json", updated_pool
        )
        _atomic_write_json(
            output_root
            / "pool"
            / f"{updated_pool['pool_version']}.json",
            updated_pool,
        )
        manifest_path = output_root / "pool" / "manifest.json"
        if manifest_path.is_file():
            manifest = _read_json(manifest_path, "候选池清单")
            manifest["pool_version"] = updated_pool["pool_version"]
            manifest["pool_path"] = str(
                output_root / "pool" / "pool.json"
            )
            manifest["deduplicated_candidates"] = sum(
                len(item["pairs"])
                for item in updated_pool["questions"].values()
            )
            _atomic_write_json(manifest_path, manifest)
        pool = updated_pool
        state = _merge_state_with_pool(state, pool)

    pair = pair_state(state, question_id, chunk_id)
    state["sequence"] = int(state.get("sequence", 0)) + 1
    human = {
        "facets": normalized,
        "reviewer_id": str(reviewer_id),
        "rationale": str(rationale),
    }
    pair["human"] = human
    pair["final"] = {
        "facets": normalized,
        "source": "human_equivalent_evidence",
        "reviewer_id": str(reviewer_id),
        "rationale": str(rationale),
    }
    pair["review_status"] = (
        "adjudicated_empty" if not normalized else "adjudicated"
    )
    pair.setdefault("history", []).append(
        {
            "sequence": state["sequence"],
            "event": "equivalent_evidence_added",
            "facets": normalized,
            "reviewer_id": str(reviewer_id),
            "pool_changed": pool_changed,
        }
    )
    snapshot = _snapshot_annotation_version(
        output_root,
        state,
        pool,
        reason="补入等价证据",
    )
    _save_state(output_root, state)
    return {
        "changed": True,
        "pool_changed": pool_changed,
        "annotation_version": snapshot["annotation_version"],
        "pool_version": pool["pool_version"],
    }


def export_reviewed_pool(
    output_root: Path,
    *,
    version: int | None = None,
) -> dict[str, Any]:
    """导出所有方法共用的已审池及独立待审、争议列表。"""
    output_root = Path(output_root)
    if version is not None:
        payload = load_annotation_version(output_root, version)
        annotation_version = payload["annotation_version"]
        pool_version = payload["pool_version"]
        questions = payload["questions"]
    else:
        pool = _load_pool(output_root)
        state = _load_state(output_root, pool)
        payload = _annotation_payload(
            state, pool, reason="当前审核状态"
        )
        annotation_version = state["annotation_version"]
        pool_version = pool["pool_version"]
        questions = payload["questions"]
    exported = {
        "annotation_version": annotation_version,
        "pool_version": pool_version,
        "reviewed_pool": {
            question_id: item["reviewed_pool"]
            for question_id, item in questions.items()
        },
        "reviewed_provenance": {
            question_id: item.get("reviewed_provenance", {})
            for question_id, item in questions.items()
        },
        "pending": {
            question_id: item["pending"]
            for question_id, item in questions.items()
        },
        "disputed": {
            question_id: item["disputed"]
            for question_id, item in questions.items()
        },
    }
    if isinstance(payload.get("ai_acceptance"), Mapping):
        exported["ai_acceptance"] = deepcopy(payload["ai_acceptance"])
    if isinstance(payload.get("user_ai_waiver"), Mapping):
        exported["user_ai_waiver"] = deepcopy(
            payload["user_ai_waiver"]
        )
    if isinstance(payload.get("ai_agent_labeling"), Mapping):
        exported["ai_agent_labeling"] = deepcopy(
            payload["ai_agent_labeling"]
        )
    return exported
