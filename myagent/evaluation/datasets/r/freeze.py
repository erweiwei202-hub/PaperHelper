"""D03 T09：应用复核、歧义裁决与手写题合并，冻结 R100 题库。"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from myagent.retrieval.bm25 import (
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
)
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    load_chunk_records,
    validate_chunk_records,
)
from myagent.corpus.catalog import (
    DEFAULT_METADATA_PATH,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    display_path,
)
from myagent.evaluation.datasets.r.core import (
    DEFAULT_OLD_CHUNKS_PATH,
    DEFAULT_R_CANDIDATE_PATH,
    DEFAULT_R_FREEZE_REPORT_PATH,
    DEFAULT_R_FROZEN_PATH,
    DEFAULT_R_HANDWRITTEN_PATH,
    DEFAULT_R_HUMAN_REVIEWS_PATH,
    DEFAULT_R100_QUERIES_PATH,
    DEFAULT_T09_REFERENCE_REVISIONS_PATH,
    DEFAULT_T09_SIMULATION_DIR,
    EVIDENCE_ADDED_STAGE,
    EVIDENCE_ROLE_INDEPENDENT,
    EVIDENCE_ROLE_JOINT,
    FREEZE_MAPPING_RULE,
    FREEZE_MAPPING_RULE_VERSION,
    FROZEN_DATASET_REVISION,
    KEYWORD_MAX_TOKENS,
    KEYWORD_MIN_TOKENS,
    KEYWORDS_REVIEW_STATUS,
    KEYWORDS_REVIEW_STATUS_SIM_APPROVED,
    KEYWORDS_REVIEW_STATUS_SIM_REVISED,
    MAPPING_RULE_VERSION,
    REVIEW_STATUS,
    REVIEW_STATUS_LEARNER_REVIEWED_EDITS,
    REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED,
    REVIEW_STATUS_SIM_APPROVED,
    REVIEW_STATUS_SIM_REVISION_APPLIED,
    SCHEMA_VERSION,
    SIMULATED_REVIEWER_AGENT,
    SIMULATED_WRITER_AGENT,
    _PaperTextIndex,
    _classify_evidence,
    _load_json,
    _load_old_chunks,
    _load_split,
    _overall_mapping_status,
    _quote_in_text,
    _sha256_file,
    _source_records,
    _write_json_atomic,
    _write_jsonl_atomic,
)


R_H01_KEYWORDS = (
    "Self-Refine Math Reasoning Big-Bench Hard commonsense logic "
    "self-verification"
)
EXPLICIT_DROP_BY_PAPER = {
    "selfrefine": "R-069",
    "swebench": "R-015",
    "rap": "R-079",
}
AMBIGUITY_FILE_NAME = "ambiguity-resolutions.json"
KEYWORD_REVIEW_FILE_NAME = "reference-keyword-review.json"
INDEPENDENT_EVIDENCE_FILE_NAME = "independent-evidence-additions.json"


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{label}第 {line_number} 行不是合法 JSON：{error.msg}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"{label}第 {line_number} 行必须是 JSON 对象")
        records.append(record)
    return records


def _require_simulation_artifact(
    payload: dict[str, Any],
    *,
    expected_role: str,
    label: str,
) -> None:
    role = payload.get("source_role")
    simulation = payload.get("simulation")
    if role != expected_role or simulation is not True:
        raise ValueError(
            f"模拟人类产物必须标明 source_role={expected_role} 且 "
            f"simulation=true，不能冒充真实学习者或人工：{label}"
        )


def _strip_line(record: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(record)
    cleaned.pop("_line", None)
    return cleaned


def _artifact_meta(path: Path) -> dict[str, Any]:
    return {
        "path": display_path(path),
        "sha256": _sha256_file(path),
    }


def _make_content_revision(
    *,
    field: str,
    action: str,
    before: Any,
    after: Any,
    reason: str,
    basis: dict[str, Any],
) -> dict[str, Any]:
    return {
        "field": field,
        "action": action,
        "before": before,
        "after": after,
        "reason": reason,
        "stage": "t09_freeze",
        "changed_by": "assistant",
        "simulation_basis": bool(basis.get("simulation", False)),
        "basis": {
            "role": basis.get("reviewer_role", ""),
            "simulation": bool(basis.get("simulation", False)),
            "artifact": basis.get("artifact", ""),
            "review_decision": basis.get("review_decision", ""),
        },
    }


def _validate_keywords(keywords: str, *, label: str) -> list[str]:
    tokens = keywords.split()
    if not (KEYWORD_MIN_TOKENS <= len(tokens) <= KEYWORD_MAX_TOKENS):
        raise ValueError(
            f"{label} 英文关键词应为 {KEYWORD_MIN_TOKENS}～"
            f"{KEYWORD_MAX_TOKENS} 个空白分隔词，实际为 {len(tokens)} 个："
            f"{keywords!r}"
        )
    return tokens


def _load_simulation_inputs(
    simulation_dir: Path,
) -> dict[str, Any]:
    simulation_dir = Path(simulation_dir)
    if not simulation_dir.is_dir():
        raise FileNotFoundError(f"模拟产物目录不存在：{simulation_dir}")

    ambiguity_path = simulation_dir / AMBIGUITY_FILE_NAME
    keyword_review_path = simulation_dir / KEYWORD_REVIEW_FILE_NAME
    independent_evidence_path = (
        simulation_dir / INDEPENDENT_EVIDENCE_FILE_NAME
    )
    ambiguity_payload = _load_json(ambiguity_path, "歧义裁决")
    keyword_review_payload = _load_json(keyword_review_path, "关键词复核")
    independent_evidence_payload = _load_json(
        independent_evidence_path, "独立证据补充"
    )
    _require_simulation_artifact(
        ambiguity_payload,
        expected_role=SIMULATED_REVIEWER_AGENT,
        label=ambiguity_path.name,
    )
    _require_simulation_artifact(
        keyword_review_payload,
        expected_role=SIMULATED_REVIEWER_AGENT,
        label=keyword_review_path.name,
    )
    _require_simulation_artifact(
        independent_evidence_payload,
        expected_role=SIMULATED_REVIEWER_AGENT,
        label=independent_evidence_path.name,
    )
    if independent_evidence_payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"独立证据补充的 schema_version 应为 {SCHEMA_VERSION}"
        )
    independent_additions = independent_evidence_payload.get("additions")
    if (
        not isinstance(independent_additions, list)
        or not independent_additions
    ):
        raise ValueError("独立证据补充必须提供非空 additions 列表")

    drafts: dict[str, dict[str, Any]] = {}
    reviews: dict[str, dict[str, Any]] = {}
    for draft_path in sorted(simulation_dir.glob("draft-*.json")):
        draft = _load_json(draft_path, "模拟写题草稿")
        _require_simulation_artifact(
            draft,
            expected_role=SIMULATED_WRITER_AGENT,
            label=draft_path.name,
        )
        paper_id = str(draft.get("paper_id", "")).strip()
        if not paper_id:
            raise ValueError(f"模拟写题草稿缺少 paper_id：{draft_path.name}")
        if paper_id in drafts:
            raise ValueError(f"模拟写题草稿论文重复：{paper_id}")
        drafts[paper_id] = {
            "payload": draft,
            "path": draft_path,
            "meta": _artifact_meta(draft_path),
        }

    for review_path in sorted(simulation_dir.glob("review-*.json")):
        review = _load_json(review_path, "模拟复核")
        _require_simulation_artifact(
            review,
            expected_role=SIMULATED_REVIEWER_AGENT,
            label=review_path.name,
        )
        paper_id = str(review.get("paper_id", "")).strip()
        if not paper_id:
            raise ValueError(f"模拟复核缺少 paper_id：{review_path.name}")
        if paper_id in reviews:
            raise ValueError(f"模拟复核论文重复：{paper_id}")
        reviews[paper_id] = {
            "payload": review,
            "path": review_path,
            "meta": _artifact_meta(review_path),
        }

    return {
        "simulation_dir": simulation_dir,
        "ambiguity": ambiguity_payload,
        "ambiguity_path": ambiguity_path,
        "ambiguity_meta": _artifact_meta(ambiguity_path),
        "keyword_review": keyword_review_payload,
        "keyword_review_path": keyword_review_path,
        "keyword_review_meta": _artifact_meta(keyword_review_path),
        "independent_evidence": independent_evidence_payload,
        "independent_evidence_path": independent_evidence_path,
        "independent_evidence_meta": _artifact_meta(
            independent_evidence_path
        ),
        "drafts": drafts,
        "reviews": reviews,
    }


def _validate_old_chunk_quote(
    *,
    record_id: str,
    evidence_quote: str,
    old_chunk: dict[str, Any],
    old_chunk_id: str,
) -> str:
    match_mode = _quote_in_text(
        evidence_quote, str(old_chunk.get("text", ""))
    )
    if match_mode is None:
        raise ValueError(
            f"{record_id} 的 support_quote 不在旧证据 {old_chunk_id} 的正文中"
        )
    return match_mode


def _resolve_gold_ids(
    *,
    record_id: str,
    expected_standard_ids: list[str],
    candidate_ids: list[str],
    overlap_ids: list[str],
    base_overall_status: str,
    ambiguity_decision: dict[str, Any] | None,
    revision_resolution_basis: dict[str, Any] | None,
    overall_status: str,
    ambiguity_meta: dict[str, Any],
) -> tuple[list[str], dict[str, Any] | None]:
    allowed = set(candidate_ids) | set(overlap_ids)
    if ambiguity_decision is not None and ambiguity_decision.get(
        "decision"
    ) == "keep":
        resolved = [
            str(item)
            for item in ambiguity_decision.get("ground_truth_chunk_ids", [])
        ]
        if not resolved or any(item not in allowed for item in resolved):
            raise ValueError(
                f"{record_id} 的歧义裁决块不在候选/相交块中：{resolved}"
            )
        decision_kind = "keep_joint" if len(resolved) >= 2 else "keep_single"
        resolution = {
            "decision": decision_kind,
            "base_mapping_status": base_overall_status,
            "resolved_ground_truth_chunk_ids": resolved,
            "resolver_role": SIMULATED_REVIEWER_AGENT,
            "simulation": True,
            "reason": str(ambiguity_decision.get("reason", "")).strip(),
            "source_artifact": display_path(Path(ambiguity_meta["path"])),
            "source_sha256": ambiguity_meta["sha256"],
        }
        if not resolution["reason"]:
            raise ValueError(f"{record_id} 的歧义裁决缺少 reason")
        return resolved, resolution

    if overall_status == "unique":
        if not expected_standard_ids:
            raise ValueError(f"{record_id} 唯一映射没有标准块")
        if revision_resolution_basis is not None:
            resolved = list(overlap_ids)
            if len(resolved) < 2:
                raise ValueError(
                    f"{record_id} 的扩展引句需要至少 2 个联合块"
                )
            resolution = {
                "decision": "keep_joint",
                "base_mapping_status": base_overall_status,
                "resolved_ground_truth_chunk_ids": resolved,
                "resolver_role": SIMULATED_REVIEWER_AGENT,
                "simulation": True,
                "reason": str(
                    revision_resolution_basis.get("reason", "")
                ).strip(),
                "source_artifact": str(
                    revision_resolution_basis.get(
                        "source_artifact", ""
                    )
                ),
                "source_sha256": str(
                    revision_resolution_basis.get("source_sha256", "")
                ),
            }
            return resolved, resolution
        return expected_standard_ids, None

    if revision_resolution_basis is not None:
        resolved = list(overlap_ids)
        if len(resolved) < 2:
            raise ValueError(f"{record_id} 的联合证据块不足 2 个")
        resolution = {
            "decision": "keep_joint",
            "base_mapping_status": base_overall_status,
            "resolved_ground_truth_chunk_ids": resolved,
            "resolver_role": SIMULATED_REVIEWER_AGENT,
            "simulation": True,
            "reason": str(
                revision_resolution_basis.get("reason", "")
            ).strip(),
            "source_artifact": str(
                revision_resolution_basis.get("source_artifact", "")
            ),
            "source_sha256": str(
                revision_resolution_basis.get("source_sha256", "")
            ),
        }
        return resolved, resolution

    raise ValueError(
        f"{record_id} 的映射状态为 {overall_status}，但没有歧义裁决或"
        f"联合证据说明，不能冻结"
    )


def freeze_r_dataset(
    *,
    candidate_path: Path = DEFAULT_R_CANDIDATE_PATH,
    simulation_dir: Path = DEFAULT_T09_SIMULATION_DIR,
    handwritten_path: Path = DEFAULT_R_HANDWRITTEN_PATH,
    human_reviews_path: Path = DEFAULT_R_HUMAN_REVIEWS_PATH,
    reference_revisions_path: Path = DEFAULT_T09_REFERENCE_REVISIONS_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    bm25_manifest_path: Path = DEFAULT_BM25_MANIFEST_PATH,
    bm25_index_path: Path = DEFAULT_BM25_INDEX_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    old_chunks_path: Path = DEFAULT_OLD_CHUNKS_PATH,
    output_path: Path = DEFAULT_R_FROZEN_PATH,
    queries_path: Path = DEFAULT_R100_QUERIES_PATH,
    report_path: Path = DEFAULT_R_FREEZE_REPORT_PATH,
) -> dict[str, Any]:
    candidate_path = Path(candidate_path)
    simulation_dir = Path(simulation_dir)
    handwritten_path = Path(handwritten_path)
    human_reviews_path = Path(human_reviews_path)
    reference_revisions_path = Path(reference_revisions_path)
    chunks_path = Path(chunks_path)
    chunks_manifest_path = Path(chunks_manifest_path)
    bm25_manifest_path = Path(bm25_manifest_path)
    bm25_index_path = Path(bm25_index_path)
    split_path = Path(split_path)
    metadata_path = Path(metadata_path)
    text_dir = Path(text_dir)
    old_chunks_path = Path(old_chunks_path)
    output_path = Path(output_path)
    queries_path = Path(queries_path)
    report_path = Path(report_path)

    # 1. 读取并核验输入。
    candidate_records = _source_records(candidate_path, "T08 候选 R 题库")
    if len(candidate_records) != 100:
        raise ValueError(
            f"T08 候选 R 题库应有 100 题，实际为 {len(candidate_records)} 题"
        )
    candidate_by_id = {
        str(record.get("id", "")).strip(): _strip_line(record)
        for record in candidate_records
    }
    if len(candidate_by_id) != 100 or "" in candidate_by_id:
        raise ValueError("T08 候选 R 题库题号不唯一或缺少 id")

    chunks = load_chunk_records(chunks_path)
    validate_chunk_records(chunks)
    chunks_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_paper[str(chunk["paper_id"])].append(chunk)
    chunks_by_id = {
        str(chunk["chunk_id"]): chunk for chunk in chunks
    }
    chunks_manifest = _load_json(chunks_manifest_path, "块库清单")
    chunks_sha256 = _sha256_file(chunks_path)
    manifest_store = chunks_manifest.get("store", {})
    if manifest_store.get("chunks_sha256") != chunks_sha256:
        raise ValueError("当前块库摘要与块库清单不一致，无法冻结")
    if manifest_store.get("chunk_count") != len(chunks):
        raise ValueError("当前块库块数与块库清单不一致，无法冻结")

    if not bm25_manifest_path.is_file() or not bm25_index_path.is_file():
        raise FileNotFoundError(
            f"缺少 BM25 索引或清单：{bm25_index_path} / {bm25_manifest_path}"
        )
    bm25_manifest = _load_json(bm25_manifest_path, "BM25 索引清单")
    bm25_corpus = bm25_manifest.get("corpus", {})
    if bm25_corpus.get("chunks_sha256") != chunks_sha256:
        raise ValueError("BM25 索引清单中的块摘要与当前块库不一致，索引可能过期")

    paper_to_split, split_payload = _load_split(split_path)
    dev_papers = [
        str(paper) for paper in split_payload.get("dev", [])
    ]
    val_papers = [
        str(paper) for paper in split_payload.get("val", [])
    ]
    old_chunks = _load_old_chunks(old_chunks_path)
    revisions_payload = _load_json(
        reference_revisions_path, "参考题修订记录"
    )
    revisions_entries = revisions_payload.get("revisions")
    if not isinstance(revisions_entries, list):
        raise ValueError("参考题修订记录缺少 revisions 列表")
    revision_by_id: dict[str, dict[str, Any]] = {}
    for entry in revisions_entries:
        entry_id = str(entry.get("id", "")).strip()
        if not entry_id or entry_id in revision_by_id:
            raise ValueError("参考题修订记录存在空题号或重复题号")
        revision_by_id[entry_id] = entry

    simulation_inputs = _load_simulation_inputs(simulation_dir)
    ambiguity_payload = simulation_inputs["ambiguity"]
    keyword_review_payload = simulation_inputs["keyword_review"]
    ambiguity_decisions = {
        str(decision.get("id", "")).strip(): decision
        for decision in ambiguity_payload.get("decisions", [])
    }
    keyword_decisions = keyword_review_payload.get("keyword_decisions", {})
    per_paper_review_items = keyword_review_payload.get(
        "per_paper_reviews", []
    )
    if not isinstance(per_paper_review_items, list):
        raise ValueError("参考题逐篇复核 per_paper_reviews 必须是列表")
    per_paper_reviews: dict[str, dict[str, Any]] = {}
    reviewed_papers: list[str] = []
    for review_item in per_paper_review_items:
        if not isinstance(review_item, dict):
            raise ValueError("参考题逐篇复核条目必须是 JSON 对象")
        review_r_id = str(review_item.get("r_id", "")).strip()
        review_paper_id = str(review_item.get("paper_id", "")).strip()
        if not review_r_id or review_r_id in per_paper_reviews:
            raise ValueError(
                f"参考题逐篇复核存在空题号或重复题号：{review_r_id!r}"
            )
        base_record = candidate_by_id.get(review_r_id)
        if base_record is None:
            raise ValueError(
                f"参考题逐篇复核指向不存在的题号：{review_r_id}"
            )
        expected_paper_id = str(base_record["paper_id"])
        if review_paper_id != expected_paper_id:
            raise ValueError(
                f"参考题逐篇复核 {review_r_id} 的 paper_id "
                f"{review_paper_id!r} 与候选题归属 {expected_paper_id!r} 不一致"
            )
        per_paper_reviews[review_r_id] = review_item
        reviewed_papers.append(review_paper_id)
    if set(keyword_decisions) != set(candidate_by_id):
        raise ValueError("关键词复核记录必须与 100 道参考题一一对应")
    duplicate_reviewed_papers = sorted(
        paper_id
        for paper_id, count in Counter(reviewed_papers).items()
        if count > 1
    )
    missing_reviewed_papers = sorted(
        set(dev_papers) - set(reviewed_papers)
    )
    if (
        len(reviewed_papers) != len(dev_papers)
        or duplicate_reviewed_papers
        or missing_reviewed_papers
        or set(reviewed_papers) != set(dev_papers)
    ):
        raise ValueError(
            "参考题逐篇复核必须覆盖 10 篇不同开发论文各 1 题；"
            f"缺少：{missing_reviewed_papers}，"
            f"重复：{duplicate_reviewed_papers}"
        )

    human_reviews = _read_jsonl(human_reviews_path, "真实学习者复核")
    human_reviews_by_id: dict[str, dict[str, Any]] = {}
    for review in human_reviews:
        if review.get("reviewer") != "learner":
            raise ValueError(
                "真实学习者复核文件的 reviewer 必须为 learner，"
                "不能把模拟代理写成真实人工"
            )
        question_id = str(review.get("question_id", "")).strip()
        if not question_id:
            raise ValueError("真实学习者复核缺少 question_id")
        human_reviews_by_id[question_id] = review

    # 2. 校验模拟/真实手写题输入并分配 R-H 题号。
    drafts = simulation_inputs["drafts"]
    reviews = simulation_inputs["reviews"]
    expected_simulated_papers = sorted(
        paper for paper in dev_papers if paper != "selfrefine"
    )
    if sorted(drafts) != expected_simulated_papers:
        raise ValueError(
            f"模拟写题草稿应覆盖 9 篇开发论文，实际为 {sorted(drafts)}"
        )
    if sorted(reviews) != expected_simulated_papers:
        raise ValueError(
            f"模拟复核应覆盖 9 篇开发论文，实际为 {sorted(reviews)}"
        )
    for paper_id in expected_simulated_papers:
        review_payload = reviews[paper_id]["payload"]
        if review_payload.get("decision") != "pass":
            raise ValueError(
                f"模拟复核 {paper_id} 的结论不是 pass："
                f"{review_payload.get('decision')!r}"
            )
        if review_payload.get("keywords_decision") != "pass":
            raise ValueError(
                f"模拟复核 {paper_id} 的关键词结论不是 pass"
            )
        if review_payload.get("paper_id") != paper_id:
            raise ValueError(f"模拟复核 {paper_id} 的 paper_id 不一致")

    real_handwritten_records = _read_jsonl(
        handwritten_path, "真实学习者手写题"
    )
    if len(real_handwritten_records) != 1:
        raise ValueError(
            f"真实学习者手写题应为 1 题，实际为 {len(real_handwritten_records)} 题"
        )
    real_handwritten = real_handwritten_records[0]
    if real_handwritten.get("id") != "R-H01":
        raise ValueError("真实学习者手写题题号应为 R-H01")
    if real_handwritten.get("paper_id") != "selfrefine":
        raise ValueError("R-H01 应属于 selfrefine")

    handwritten_id_map: dict[str, str] = {"selfrefine": "R-H01"}
    for offset, paper_id in enumerate(expected_simulated_papers, start=2):
        handwritten_id_map[paper_id] = f"R-H{offset:02d}"
    handwritten_by_paper: dict[str, dict[str, Any]] = {}

    # 3. 计算删题集合，并核对既定策略与歧义裁决一致。
    ref_ids_by_paper: dict[str, list[str]] = defaultdict(list)
    for record_id, record in candidate_by_id.items():
        ref_ids_by_paper[str(record["paper_id"])].append(record_id)
    computed_drop_set: set[str] = set()
    for paper_id in dev_papers:
        ids = ref_ids_by_paper.get(paper_id, [])
        if paper_id in EXPLICIT_DROP_BY_PAPER:
            explicit = EXPLICIT_DROP_BY_PAPER[paper_id]
            if explicit not in ids:
                raise ValueError(
                    f"显式删除题 {explicit} 不属于论文 {paper_id}"
                )
            computed_drop_set.add(explicit)
        else:
            if not ids:
                raise ValueError(f"开发论文 {paper_id} 没有参考题")
            highest = max(ids, key=lambda item: int(item.split("-")[1]))
            computed_drop_set.add(highest)
    declared_drop_set = {
        str(item.get("r_id", "")).strip()
        for item in keyword_review_payload.get(
            "drop_policy_evaluated", {}
        ).get("drop_set", [])
    }
    if computed_drop_set != declared_drop_set:
        raise ValueError(
            "按既定策略计算的删题集合与复核记录不一致："
            f"{sorted(computed_drop_set)} != {sorted(declared_drop_set)}"
        )
    for decision in ambiguity_decisions.values():
        decision_id = str(decision.get("id", "")).strip()
        decision_value = decision.get("decision")
        if decision_value == "drop":
            if decision_id not in computed_drop_set:
                raise ValueError(
                    f"歧义裁决要求删除 {decision_id}，但它不在删题集合中"
                )
        elif decision_value == "keep":
            if decision_id in computed_drop_set:
                raise ValueError(
                    f"歧义裁决要求保留 {decision_id}，但它被删题策略移除"
                )
            if not decision.get("ground_truth_chunk_ids"):
                raise ValueError(
                    f"歧义裁决保留 {decision_id} 但没有给出标准块"
                )
        else:
            raise ValueError(
                f"歧义裁决 {decision_id} 的 decision 未知：{decision_value!r}"
            )
    ambiguity_drop_ids = {
        str(item.get("id"))
        for item in ambiguity_decisions.values()
        if item.get("decision") == "drop"
    }
    if ambiguity_drop_ids != {"R-015", "R-069", "R-079"}:
        raise ValueError(
            f"歧义裁决删除集合异常：{sorted(ambiguity_drop_ids)}"
        )
    independent_additions_by_id: dict[str, list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for addition in simulation_inputs["independent_evidence"]["additions"]:
        if not isinstance(addition, dict):
            raise ValueError("独立证据补充条目必须是 JSON 对象")
        addition_id = str(addition.get("id", "")).strip()
        if not addition_id or addition_id not in candidate_by_id:
            raise ValueError(
                f"独立证据补充指向不存在的题号：{addition_id!r}"
            )
        base_record = candidate_by_id[addition_id]
        if str(addition.get("paper_id", "")) != str(base_record["paper_id"]):
            raise ValueError(
                f"独立证据补充 {addition_id} 的 paper_id 与题目不一致"
            )
        if str(addition.get("split", "")) != str(base_record["split"]):
            raise ValueError(
                f"独立证据补充 {addition_id} 的 split 与题目不一致"
            )
        if addition.get("evidence_role") != "independent_support":
            raise ValueError(
                f"独立证据补充 {addition_id} 的 evidence_role 必须是 "
                "independent_support"
            )
        if addition.get("pending_learner_review") is not True:
            raise ValueError(
                f"独立证据补充 {addition_id} 必须显式标记待学习者复核"
            )
        if not str(addition.get("support_quote", "")).strip():
            raise ValueError(f"独立证据补充 {addition_id} 缺少 support_quote")
        if not str(addition.get("expected_chunk_id", "")).strip():
            raise ValueError(
                f"独立证据补充 {addition_id} 缺少 expected_chunk_id"
            )
        if not str(addition.get("rationale", "")).strip():
            raise ValueError(f"独立证据补充 {addition_id} 缺少 rationale")
        if addition_id in computed_drop_set:
            raise ValueError(
                f"独立证据补充不能指向已删除题 {addition_id}"
            )
        independent_additions_by_id[addition_id].append(addition)

    # 4. 读取文本并缓存定位器。
    text_indexes: dict[str, _PaperTextIndex] = {}

    def text_index(paper_id: str) -> _PaperTextIndex:
        if paper_id not in text_indexes:
            txt_path = text_dir / f"{paper_id}.txt"
            if not txt_path.is_file():
                raise FileNotFoundError(f"缺少论文 TXT：{txt_path}")
            text_indexes[paper_id] = _PaperTextIndex(
                paper_id, txt_path.read_text(encoding="utf-8")
            )
        return text_indexes[paper_id]

    # 5. 应用参考题字段修订，并记录逐项 before/after。
    reference_content_revisions: dict[str, list[dict[str, Any]]] = defaultdict(
        list
    )
    for record_id, entry in revision_by_id.items():
        base_record = candidate_by_id.get(record_id)
        if base_record is None:
            raise ValueError(f"参考题修订指向不存在的题号：{record_id}")
        if str(entry.get("paper_id", "")) != str(base_record["paper_id"]):
            raise ValueError(f"{record_id} 的修订记录 paper_id 不一致")
        basis = entry.get("basis", {})
        keep_fields = set(entry.get("keep_learner_approved_fields", []))
        for change in entry.get("changes", []):
            field = str(change.get("field", "")).strip()
            if field not in {"query", "reference_answer", "support_quote"}:
                raise ValueError(
                    f"{record_id} 的字段修订不支持 field={field!r}"
                )
            if field in keep_fields:
                raise ValueError(
                    f"{record_id} 的 {field} 已由学习者通过，不能推翻"
                )
            before = change.get("before")
            after = change.get("after")
            if not isinstance(before, str) or not isinstance(after, str):
                raise ValueError(f"{record_id} 的 {field} 修订缺少 before/after")
            if base_record.get(field) != before:
                raise ValueError(
                    f"{record_id} 的 {field} before 与 T08 候选数据不一致"
                )
            if before == after:
                raise ValueError(f"{record_id} 的 {field} 修订 before/after 相同")
            base_record[field] = after
            reference_content_revisions[record_id].append(
                _make_content_revision(
                    field=field,
                    action=f"revise_{field}",
                    before=before,
                    after=after,
                    reason=str(change.get("reason", "")).strip(),
                    basis=basis,
                )
            )

    # 6. 应用关键词复核，重建 A/B 查询。
    reference_keyword_summary: dict[str, Any] = {}
    frozen_keyword_decisions: dict[str, dict[str, Any]] = {}
    keyword_review_meta = simulation_inputs["keyword_review_meta"]
    for record_id, base_record in candidate_by_id.items():
        decision_entry = keyword_decisions[record_id]
        decision = decision_entry.get("decision")
        queries = dict(base_record.get("queries", {}))
        original_keywords = str(queries.get("english_keywords", "")).strip()
        if decision == "pass":
            keywords = original_keywords
            review_status = KEYWORDS_REVIEW_STATUS_SIM_APPROVED
            before_keywords: str | None = original_keywords
            after_keywords = original_keywords
            reason = "静态复核通过，保留原关键词（未依据检索成绩调词）。"
        elif decision == "revise":
            keywords = str(decision_entry.get("suggested_keywords", "")).strip()
            _validate_keywords(keywords, label=f"{record_id} 关键词修订")
            review_status = KEYWORDS_REVIEW_STATUS_SIM_REVISED
            before_keywords = original_keywords
            after_keywords = keywords
            reason = str(decision_entry.get("reason", "")).strip()
            reference_content_revisions[record_id].append(
                _make_content_revision(
                    field="queries.english_keywords",
                    action="revise_keywords",
                    before=before_keywords,
                    after=after_keywords,
                    reason=reason,
                    basis={
                        "reviewer_role": SIMULATED_REVIEWER_AGENT,
                        "simulation": True,
                        "artifact": display_path(
                            simulation_inputs["keyword_review_path"]
                        ),
                        "review_decision": "revise",
                    },
                )
            )
        else:
            raise ValueError(
                f"{record_id} 的关键词复核 decision 未知：{decision!r}"
            )
        _validate_keywords(keywords, label=record_id)
        query_text = str(base_record.get("query", ""))
        queries["A_zh_original"] = query_text
        queries["english_keywords"] = keywords
        queries["B_zh_plus_en_keywords"] = f"{query_text} {keywords}"
        queries["keywords_review_status"] = review_status
        queries["keywords_human_reviewed"] = False
        queries["keywords_token_count"] = len(keywords.split())
        queries["keywords_simulation"] = True
        queries["keywords_review"] = {
            "decision": decision,
            "before": before_keywords,
            "after": after_keywords,
            "reason": reason,
            "reviewer": SIMULATED_REVIEWER_AGENT,
            "simulation": True,
            "source_artifact": display_path(
                simulation_inputs["keyword_review_path"]
            ),
            "source_sha256": keyword_review_meta["sha256"],
        }
        base_record["queries"] = queries
        frozen_keyword_decisions[record_id] = {
            "decision": decision,
            "before": before_keywords,
            "after": after_keywords,
            "reason": reason,
            "applied_to_frozen": record_id not in computed_drop_set,
            "reviewer": SIMULATED_REVIEWER_AGENT,
            "simulation": True,
        }
    reference_keyword_summary = {
        "reviewed_inputs": len(keyword_decisions),
        "decision_counts": dict(
            Counter(
                str(entry["decision"])
                for entry in frozen_keyword_decisions.values()
            )
        ),
        "dropped_reference_count": len(computed_drop_set),
        "applied_to_frozen_counts": dict(
            Counter(
                str(entry["decision"])
                for entry in frozen_keyword_decisions.values()
                if entry["applied_to_frozen"]
            )
        ),
    }

    # 7. 为保留的参考题重算块映射、应用歧义裁决并生成冻结记录。
    frozen_reference_records: dict[str, dict[str, Any]] = {}
    for record_id, base_record in candidate_by_id.items():
        if record_id in computed_drop_set:
            continue
        paper_id = str(base_record["paper_id"])
        split_name = str(base_record["split"])
        index = text_index(paper_id)
        quote = str(base_record["support_quote"])
        new_evidence: list[dict[str, Any]] = []
        base_evidence_list = base_record.get("evidence", [])
        if not isinstance(base_evidence_list, list) or not base_evidence_list:
            raise ValueError(f"{record_id} 缺少证据条目")
        for evidence_index, base_evidence in enumerate(base_evidence_list):
            evidence = copy.deepcopy(base_evidence)
            evidence_quote = (
                quote
                if evidence_index == 0
                else str(evidence.get("support_quote", quote))
            )
            old_chunk_id = str(evidence.get("old_chunk_id", ""))
            old_chunk = old_chunks.get(old_chunk_id)
            if old_chunk is None:
                raise ValueError(
                    f"{record_id} 引用了不存在的旧块 {old_chunk_id}"
                )
            _validate_old_chunk_quote(
                record_id=record_id,
                evidence_quote=evidence_quote,
                old_chunk=old_chunk,
                old_chunk_id=old_chunk_id,
            )
            located = index.locate(evidence_quote)
            classification = _classify_evidence(
                chunks_by_paper[paper_id], located
            )
            evidence.update(
                {
                    "evidence_index": evidence_index,
                    "support_quote": evidence_quote,
                    "match_mode": located["match_mode"],
                    **classification,
                }
            )
            new_evidence.append(evidence)

        record_additions = independent_additions_by_id.get(record_id, [])
        before_addition_ids: list[str] = []
        added_evidence_ids: list[str] = []
        if record_additions:
            for evidence in new_evidence:
                candidate_ids_for_evidence = evidence[
                    "candidate_new_chunk_ids"
                ]
                if (
                    evidence["mapping_status"] != "unique"
                    or len(candidate_ids_for_evidence) != 1
                ):
                    raise ValueError(
                        f"{record_id} 的原有证据不能独立定位到单一标准块，"
                        "无法标记为独立多证据题"
                    )
                chunk_id = candidate_ids_for_evidence[0]
                if chunk_id not in before_addition_ids:
                    before_addition_ids.append(chunk_id)
                evidence["evidence_role"] = EVIDENCE_ROLE_INDEPENDENT
            independent_chunk_ids = list(before_addition_ids)
            for addition in record_additions:
                addition_quote = str(addition["support_quote"]).strip()
                located = index.locate(addition_quote)
                classification = _classify_evidence(
                    chunks_by_paper[paper_id], located
                )
                expected_chunk_id = str(
                    addition["expected_chunk_id"]
                ).strip()
                if (
                    classification["mapping_status"] != "unique"
                    or classification["candidate_new_chunk_ids"]
                    != [expected_chunk_id]
                ):
                    raise ValueError(
                        f"{record_id} 的独立证据补充未能唯一映射到 "
                        f"{expected_chunk_id}："
                        f"{classification['candidate_new_chunk_ids']}"
                    )
                chunk = chunks_by_id.get(expected_chunk_id)
                if chunk is None:
                    raise ValueError(
                        f"{record_id} 的独立证据块不存在：{expected_chunk_id}"
                    )
                chunk_start = int(chunk["char_start"])
                chunk_end = int(chunk["char_end"])
                for other_chunk_id in independent_chunk_ids:
                    other_chunk = chunks_by_id[other_chunk_id]
                    other_start = int(other_chunk["char_start"])
                    other_end = int(other_chunk["char_end"])
                    overlaps = (
                        chunk_start < other_end
                        and other_start < chunk_end
                    )
                    if expected_chunk_id == other_chunk_id or overlaps:
                        raise ValueError(
                            f"{record_id} 的独立证据块必须彼此不同且不重叠："
                            f"{other_chunk_id} 与 {expected_chunk_id}"
                        )
                independent_chunk_ids.append(expected_chunk_id)
                added_evidence_ids.append(expected_chunk_id)
                new_evidence.append(
                    {
                        "evidence_index": len(new_evidence),
                        "old_chunk_id": None,
                        "old_chunk_paper_id": None,
                        "support_quote": addition_quote,
                        "match_mode": located["match_mode"],
                        **classification,
                        "evidence_role": EVIDENCE_ROLE_INDEPENDENT,
                        "added_in_stage": EVIDENCE_ADDED_STAGE,
                        "annotator": SIMULATED_REVIEWER_AGENT,
                        "simulation": True,
                        "human_reviewed": False,
                        "pending_learner_review": True,
                        "rationale": str(addition["rationale"]).strip(),
                        "review_decision": "add_independent_evidence",
                        "source_artifact": display_path(
                            simulation_inputs[
                                "independent_evidence_path"
                            ]
                        ),
                        "source_sha256": simulation_inputs[
                            "independent_evidence_meta"
                        ]["sha256"],
                    }
                )
        else:
            for evidence in new_evidence:
                if evidence["mapping_status"] == "cross_block":
                    evidence["evidence_role"] = EVIDENCE_ROLE_JOINT
                elif evidence["mapping_status"] in {"unique", "multiple"}:
                    evidence["evidence_role"] = EVIDENCE_ROLE_INDEPENDENT
                else:
                    raise ValueError(
                        f"{record_id} 的证据映射状态为 "
                        f"{evidence['mapping_status']}，无法标注证据角色"
                    )

        expected_standard_ids: list[str] = []
        candidate_ids: list[str] = []
        overlap_ids: list[str] = []
        for evidence in new_evidence:
            for chunk_id in evidence["candidate_new_chunk_ids"]:
                if chunk_id not in candidate_ids:
                    candidate_ids.append(chunk_id)
            for chunk_id in evidence["overlap_new_chunk_ids"]:
                if chunk_id not in overlap_ids:
                    overlap_ids.append(chunk_id)
            if evidence["mapping_status"] == "unique":
                for chunk_id in evidence["candidate_new_chunk_ids"]:
                    if chunk_id not in expected_standard_ids:
                        expected_standard_ids.append(chunk_id)

        # 只对第 0 个证据使用题级 support_quote；多证据题走下方通用并集。
        if len(new_evidence) > 1:
            candidate_ids = []
            overlap_ids = []
            for evidence in new_evidence:
                for chunk_id in evidence["candidate_new_chunk_ids"]:
                    if chunk_id not in candidate_ids:
                        candidate_ids.append(chunk_id)
                for chunk_id in evidence["overlap_new_chunk_ids"]:
                    if chunk_id not in overlap_ids:
                        overlap_ids.append(chunk_id)

        overall_status = _overall_mapping_status(
            [evidence["mapping_status"] for evidence in new_evidence]
        )
        base_overall_status = str(
            base_record.get("mapping", {}).get("overall_status", "unique")
        )

        revision_resolution_basis: dict[str, Any] | None = None
        if record_id == "R-008" and overall_status == "cross_block":
            r008_support_change = next(
                (
                    change
                    for change in revision_by_id.get("R-008", {}).get(
                        "changes", []
                    )
                    if change.get("field") == "support_quote"
                ),
                None,
            )
            revision_resolution_basis = {
                "reason": (
                    "按参考题复核意见扩展引句到意图标准句；引句跨相邻两块的"
                    "200 字符重叠区，联合两块作为最小完整证据。"
                ),
                "source_artifact": display_path(reference_revisions_path),
                "source_sha256": _sha256_file(reference_revisions_path),
            }
            if r008_support_change is None:
                raise ValueError("R-008 缺少扩展引句的修订记录")

        ambiguity_decision = ambiguity_decisions.get(record_id)
        ground_truth_ids, resolution = _resolve_gold_ids(
            record_id=record_id,
            expected_standard_ids=expected_standard_ids,
            candidate_ids=candidate_ids,
            overlap_ids=overlap_ids,
            base_overall_status=base_overall_status,
            ambiguity_decision=ambiguity_decision,
            revision_resolution_basis=revision_resolution_basis,
            overall_status=overall_status,
            ambiguity_meta={
                "path": str(simulation_inputs["ambiguity_path"]),
                "sha256": simulation_inputs["ambiguity_meta"]["sha256"],
            },
        )

        content_revisions = list(
            reference_content_revisions.get(record_id, [])
        )
        if record_additions:
            content_revisions.append(
                _make_content_revision(
                    field="evidence",
                    action="add_independent_evidence",
                    before=before_addition_ids,
                    after=ground_truth_ids,
                    reason="；".join(
                        str(addition["rationale"]).strip()
                        for addition in record_additions
                    ),
                    basis={
                        "reviewer_role": SIMULATED_REVIEWER_AGENT,
                        "simulation": True,
                        "artifact": display_path(
                            simulation_inputs[
                                "independent_evidence_path"
                            ]
                        ),
                        "review_decision": "add_independent_evidence",
                    },
                )
            )
        changed_fields = {
            str(revision["field"]).split(".")[-1]
            for revision in content_revisions
        }

        simulated_review = per_paper_reviews.get(record_id)
        learner_review = human_reviews_by_id.get(record_id)
        if learner_review is not None:
            applied_fields = set()
            if any(
                revision["field"] == "support_quote"
                for revision in content_revisions
            ):
                applied_fields.add("support_quote")
            if any(
                revision["field"] == "queries.english_keywords"
                for revision in content_revisions
            ):
                applied_fields.add("english_keywords")
            pending_fields = set(applied_fields) | {"english_keywords"}
            review = {
                "status": REVIEW_STATUS_LEARNER_REVIEWED_EDITS,
                "human_reviewed": True,
                "human_reviewed_scope": list(
                    learner_review.get("reviewed_scope", [])
                ),
                "reviewer": "learner",
                "reviewed_at": learner_review.get("reviewed_at"),
                "reviewed_revision": learner_review.get(
                    "dataset_revision", "t08_v1"
                ),
                "simulation": False,
                "learner_handwritten": False,
                "simulated_reviewer": (
                    SIMULATED_REVIEWER_AGENT
                    if simulated_review is not None
                    else None
                ),
                "simulated_reviewer_decision": (
                    simulated_review.get("decision")
                    if simulated_review is not None
                    else None
                ),
                "simulation_applied_to": sorted(applied_fields),
                "post_review_edits": sorted(applied_fields),
                "pending_learner_review": sorted(pending_fields),
                "notes": (
                    "真实学习者已复核题面、参考答案、引句与映射块；"
                    "T09 只按模拟复核意见扩展了 support_quote，"
                    "扩展后的引句与关键词仍待学习者复核。"
                    if applied_fields
                    else str(learner_review.get("notes", ""))
                ),
            }
        elif record_additions:
            review = {
                "status": REVIEW_STATUS_SIM_APPROVED,
                "human_reviewed": False,
                "human_reviewed_scope": None,
                "reviewer": SIMULATED_REVIEWER_AGENT,
                "reviewed_at": None,
                "reviewed_revision": None,
                "simulation": True,
                "learner_handwritten": False,
                "simulated_reviewer": SIMULATED_REVIEWER_AGENT,
                "simulated_reviewer_decision": "pass",
                "post_review_edits": ["evidence"],
                "pending_learner_review": [
                    "question",
                    "reference_answer",
                    "support_quote",
                    "mapped_chunk",
                    "english_keywords",
                    "independent_evidence",
                ],
                "independent_evidence_review": {
                    "reviewer": SIMULATED_REVIEWER_AGENT,
                    "simulation": True,
                    "human_reviewed": False,
                    "pending_learner_review": True,
                    "decision": "add_independent_evidence",
                    "added_evidence_chunk_ids": added_evidence_ids,
                    "source_artifact": display_path(
                        simulation_inputs["independent_evidence_path"]
                    ),
                    "source_sha256": simulation_inputs[
                        "independent_evidence_meta"
                    ]["sha256"],
                },
                "notes": (
                    "原单块证据与新增独立证据均由 "
                    "simulated_human_reviewer_agent 模拟复核核对，"
                    "各自能完整支持同一参考答案且块间不重叠；"
                    "不是真实人工复核，仍需真实学习者复核。"
                ),
            }
        elif simulated_review is not None:
            decision = str(simulated_review.get("decision", ""))
            if decision == "revise":
                review_status = REVIEW_STATUS_SIM_REVISION_APPLIED
                pending = sorted(changed_fields | {"english_keywords"})
                notes = (
                    "由 simulated_human_reviewer_agent 提出修订建议，"
                    "实现代理已按建议修改；不是真实人工复核，"
                    "修改后的字段仍需学习者复核。"
                )
            elif decision == "pass":
                review_status = REVIEW_STATUS_SIM_APPROVED
                pending = [
                    "question",
                    "reference_answer",
                    "support_quote",
                    "mapped_chunk",
                    "english_keywords",
                ]
                notes = (
                    "由 simulated_human_reviewer_agent 模拟复核通过；"
                    "不是真实人工复核，仍需学习者复核。"
                )
            else:
                raise ValueError(
                    f"{record_id} 的模拟复核 decision 未知：{decision!r}"
                )
            review = {
                "status": review_status,
                "human_reviewed": False,
                "human_reviewed_scope": None,
                "reviewer": SIMULATED_REVIEWER_AGENT,
                "reviewed_at": None,
                "reviewed_revision": None,
                "simulation": True,
                "learner_handwritten": False,
                "simulated_reviewer": SIMULATED_REVIEWER_AGENT,
                "simulated_reviewer_decision": decision,
                "post_review_edits": [],
                "pending_learner_review": pending,
                "notes": notes,
            }
        else:
            review = {
                "status": REVIEW_STATUS,
                "human_reviewed": False,
                "human_reviewed_scope": None,
                "reviewer": None,
                "reviewed_at": None,
                "reviewed_revision": None,
                "simulation": False,
                "learner_handwritten": False,
                "pending_learner_review": [
                    "question",
                    "reference_answer",
                    "support_quote",
                    "mapped_chunk",
                    "english_keywords",
                ],
                "notes": (
                    "参考题尚未经过真实学习者复核；关键词已由"
                    "simulated_human_reviewer_agent 静态复核，"
                    "映射歧义见 mapping.resolution。"
                ),
            }

        source = dict(base_record.get("source", {}))
        source.update(
            {
                "record_kind": "reference",
                "handwritten_origin": None,
                "simulation": False,
                "simulated_writer_agent": None,
                "simulated_reviewer_agent": (
                    SIMULATED_REVIEWER_AGENT
                    if simulated_review is not None or record_additions
                    else None
                ),
                "freeze_decision": "kept",
            }
        )
        if record_additions:
            source["independent_evidence_artifacts"] = [
                simulation_inputs["independent_evidence_meta"]
            ]
        mapping = {
            "revision": 2,
            "rule_version": FREEZE_MAPPING_RULE_VERSION,
            "base_rule_version": MAPPING_RULE_VERSION,
            "base_revision": 1,
            "base_overall_status": base_overall_status,
            "rule": FREEZE_MAPPING_RULE,
            "overall_status": overall_status,
            "requires_human_review": False,
            "resolution": resolution,
        }
        frozen_reference_records[record_id] = {
            "schema_version": SCHEMA_VERSION,
            "dataset_revision": FROZEN_DATASET_REVISION,
            "id": record_id,
            "paper_id": paper_id,
            "split": split_name,
            "query": str(base_record["query"]),
            "queries": base_record["queries"],
            "reference_answer": str(base_record["reference_answer"]),
            "support_quote": quote,
            "evidence": new_evidence,
            "ground_truth_chunk_ids": ground_truth_ids,
            "source": source,
            "mapping": mapping,
            "review": review,
            "revisions": content_revisions,
        }

    # 8. 构建 10 道手写题记录：1 道真实学习者 + 9 道模拟写题代理。
    def build_handwritten(
        *,
        record_id: str,
        paper_id: str,
        split_name: str,
        payload: dict[str, Any],
        origin: str,
        draft_meta: dict[str, Any] | None,
        review_meta: dict[str, Any] | None,
        learned_review: dict[str, Any] | None,
    ) -> dict[str, Any]:
        query_text = str(payload.get("query", "")).strip()
        answer_text = str(payload.get("reference_answer", "")).strip()
        quote_text = str(payload.get("support_quote", "")).strip()
        if not query_text or not answer_text or not quote_text:
            raise ValueError(f"{record_id} 缺少 query/reference_answer/support_quote")

        if origin == "learner":
            keywords = R_H01_KEYWORDS
            _validate_keywords(keywords, label=record_id)
            keyword_status = KEYWORDS_REVIEW_STATUS
            keyword_reviewer: str | None = None
            keyword_simulation = False
            keyword_decision = "proposed"
            keyword_before: str | None = None
            keyword_review_reason = (
                "学习者未准备 B 组关键词；按题面、参考答案与原句静态补写"
                " 8 个英文主题词，未依据检索成绩，待学习者复核。"
            )
            keyword_revision = _make_content_revision(
                field="queries.english_keywords",
                action="propose_keywords",
                before=None,
                after=keywords,
                reason=keyword_review_reason,
                basis={
                    "reviewer_role": "assistant_static_proposal",
                    "simulation": False,
                    "artifact": "assistant_static_proposal_t09",
                    "review_decision": "proposed",
                },
            )
            revisions = [keyword_revision]
        else:
            if draft_meta is None or review_meta is None:
                raise ValueError(f"{record_id} 缺少模拟草稿或复核来源")
            keywords = str(payload.get("english_keywords", "")).strip()
            _validate_keywords(keywords, label=record_id)
            keyword_status = KEYWORDS_REVIEW_STATUS_SIM_APPROVED
            keyword_reviewer = SIMULATED_REVIEWER_AGENT
            keyword_simulation = True
            keyword_decision = "pass"
            keyword_before = keywords
            keyword_review_reason = (
                "simulated_human_reviewer_agent 静态复核通过；"
                "不是真实人工复核，待学习者复核。"
            )
            revisions = []

        queries = {
            "A_zh_original": query_text,
            "B_zh_plus_en_keywords": f"{query_text} {keywords}",
            "english_keywords": keywords,
            "keywords_review_status": keyword_status,
            "keywords_human_reviewed": False,
            "keywords_token_count": len(keywords.split()),
            "keywords_simulation": keyword_simulation,
            "keywords_review": {
                "decision": keyword_decision,
                "before": keyword_before,
                "after": keywords,
                "reason": keyword_review_reason,
                "reviewer": keyword_reviewer,
                "simulation": keyword_simulation,
                "source_artifact": (
                    "assistant_static_proposal_t09"
                    if origin == "learner"
                    else display_path(Path(review_meta["path"]))
                ),
            },
        }
        if origin != "learner" and review_meta is not None:
            queries["keywords_review"]["source_sha256"] = review_meta["sha256"]

        index = text_index(paper_id)
        located = index.locate(quote_text)
        classification = _classify_evidence(
            chunks_by_paper[paper_id], located
        )
        declared_gold = [
            str(item) for item in payload.get("ground_truth_chunk_ids", [])
        ]
        allowed = set(classification["candidate_new_chunk_ids"]) | set(
            classification["overlap_new_chunk_ids"]
        )
        if not declared_gold or any(
            item not in allowed for item in declared_gold
        ):
            raise ValueError(
                f"{record_id} 声明的 ground_truth_chunk_ids 不在自动映射的"
                f"候选/相交块中：{declared_gold}"
            )
        resolution: dict[str, Any] | None = None
        if classification["mapping_status"] == "unique":
            if declared_gold != classification["candidate_new_chunk_ids"]:
                raise ValueError(
                    f"{record_id} 唯一映射块与草稿声明不一致"
                )
            ground_truth_ids = declared_gold
        elif classification["mapping_status"] == "multiple":
            if len(declared_gold) != 1:
                raise ValueError(
                    f"{record_id} 重叠块歧义应恰好指定 1 个主块"
                )
            if origin == "learner":
                resolver_role = "learner"
                simulation = False
                artifact = "data/r_handwritten.jsonl"
                artifact_sha = _sha256_file(handwritten_path)
            else:
                resolver_role = SIMULATED_REVIEWER_AGENT
                simulation = True
                artifact = display_path(Path(review_meta["path"]))
                artifact_sha = review_meta["sha256"]
            resolution = {
                "decision": "keep_single",
                "base_mapping_status": "multiple",
                "resolved_ground_truth_chunk_ids": declared_gold,
                "resolver_role": resolver_role,
                "simulation": simulation,
                "reason": (
                    "相邻重叠块均完整包含引句，按草稿与复核指定的主块"
                    "作为唯一标准块，其余重叠块保留在候选列表供追溯。"
                ),
                "source_artifact": artifact,
                "source_sha256": artifact_sha,
            }
            ground_truth_ids = declared_gold
        else:
            raise ValueError(
                f"{record_id} 的映射状态为 "
                f"{classification['mapping_status']}，无法作为手写题冻结"
            )

        evidence_entry = {
            "evidence_index": 0,
            "old_chunk_id": None,
            "old_chunk_paper_id": None,
            "support_quote": quote_text,
            "match_mode": located["match_mode"],
            **classification,
            "evidence_role": EVIDENCE_ROLE_INDEPENDENT,
        }
        if origin == "learner":
            if learned_review is None or learned_review.get("decision") != "pass":
                raise ValueError("R-H01 缺少真实学习者复核通过记录")
            source = {
                "dataset": display_path(handwritten_path),
                "source_id": record_id,
                "origin_id": record_id,
                "old_ground_truth_chunk_ids": [],
                "provenance": "learner_handwritten_t09",
                "synthetic": False,
                "annotation_status": "learner_written_and_reviewed",
                "record_kind": "handwritten",
                "handwritten_origin": "learner",
                "simulation": False,
                "simulated_writer_agent": None,
                "simulated_reviewer_agent": None,
                "source_artifacts": {
                    "handwritten": {
                        "path": display_path(handwritten_path),
                        "sha256": _sha256_file(handwritten_path),
                    },
                    "review": {
                        "path": display_path(human_reviews_path),
                        "sha256": _sha256_file(human_reviews_path),
                    },
                },
                "freeze_decision": "merged_handwritten",
            }
            review = {
                "status": REVIEW_STATUS_LEARNER_WRITTEN_REVIEWED,
                "human_reviewed": True,
                "human_reviewed_scope": list(
                    learned_review.get("reviewed_scope", [])
                ),
                "reviewer": "learner",
                "reviewed_at": learned_review.get("reviewed_at"),
                "reviewed_revision": learned_review.get(
                    "dataset_revision", "t09_handwritten"
                ),
                "simulation": False,
                "learner_handwritten": True,
                "post_review_edits": ["english_keywords_proposed"],
                "pending_learner_review": ["english_keywords"],
                "notes": (
                    "学习者独立写出原问并复核通过题面、参考答案、引句与"
                    "映射块；B 组英文关键词由实现代理静态补写，"
                    "仍待学习者复核。"
                ),
            }
        else:
            if draft_meta is None or review_meta is None:
                raise ValueError(f"{record_id} 缺少模拟产物元数据")
            source = {
                "dataset": draft_meta["path"],
                "source_id": record_id,
                "origin_id": record_id,
                "old_ground_truth_chunk_ids": [],
                "provenance": SIMULATED_WRITER_AGENT,
                "synthetic": True,
                "annotation_status": "simulated_human_reviewer_approved",
                "record_kind": "handwritten",
                "handwritten_origin": SIMULATED_WRITER_AGENT,
                "simulation": True,
                "simulated_writer_agent": SIMULATED_WRITER_AGENT,
                "simulated_reviewer_agent": SIMULATED_REVIEWER_AGENT,
                "source_artifacts": {
                    "draft": draft_meta,
                    "review": review_meta,
                },
                "simulation_reason": str(
                    payload.get("simulation_reason", "")
                ),
                "freeze_decision": "merged_handwritten",
            }
            review = {
                "status": REVIEW_STATUS_SIM_APPROVED,
                "human_reviewed": False,
                "human_reviewed_scope": None,
                "reviewer": SIMULATED_REVIEWER_AGENT,
                "reviewed_at": None,
                "reviewed_revision": None,
                "simulation": True,
                "learner_handwritten": False,
                "writer": SIMULATED_WRITER_AGENT,
                "simulated_reviewer": SIMULATED_REVIEWER_AGENT,
                "simulated_reviewer_decision": "pass",
                "pending_learner_review": [
                    "question",
                    "reference_answer",
                    "support_quote",
                    "mapped_chunk",
                    "english_keywords",
                ],
                "notes": (
                    "由 simulated_human_writer_agent 起草、"
                    "simulated_human_reviewer_agent 独立复核通过；"
                    "均为用户授权的模拟人类角色，不是真实学习者或人工复核。"
                ),
                "source_artifacts": {
                    "draft": draft_meta,
                    "review": review_meta,
                },
            }

        mapping = {
            "revision": 2,
            "rule_version": FREEZE_MAPPING_RULE_VERSION,
            "base_rule_version": MAPPING_RULE_VERSION,
            "base_revision": 1,
            "base_overall_status": None,
            "rule": FREEZE_MAPPING_RULE,
            "overall_status": classification["mapping_status"],
            "requires_human_review": False,
            "resolution": resolution,
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "dataset_revision": FROZEN_DATASET_REVISION,
            "id": record_id,
            "paper_id": paper_id,
            "split": split_name,
            "query": query_text,
            "queries": queries,
            "reference_answer": answer_text,
            "support_quote": quote_text,
            "evidence": [evidence_entry],
            "ground_truth_chunk_ids": ground_truth_ids,
            "source": source,
            "mapping": mapping,
            "review": review,
            "revisions": revisions,
        }

    handwritten_by_paper["selfrefine"] = build_handwritten(
        record_id="R-H01",
        paper_id="selfrefine",
        split_name="dev",
        payload=real_handwritten,
        origin="learner",
        draft_meta=None,
        review_meta=None,
        learned_review=human_reviews_by_id.get("R-H01"),
    )
    for paper_id in expected_simulated_papers:
        record_id = handwritten_id_map[paper_id]
        draft_info = drafts[paper_id]
        review_info = reviews[paper_id]
        handwritten_by_paper[paper_id] = build_handwritten(
            record_id=record_id,
            paper_id=paper_id,
            split_name="dev",
            payload=draft_info["payload"],
            origin=SIMULATED_WRITER_AGENT,
            draft_meta=draft_info["meta"],
            review_meta=review_info["meta"],
            learned_review=None,
        )

    # 9. 按原 R.jsonl 顺序输出，手写题替换各开发论文被删除的参考题位置。
    frozen_records: list[dict[str, Any]] = []
    emitted_handwritten: set[str] = set()
    for source_record in candidate_records:
        source_id = str(source_record.get("id", "")).strip()
        if source_id in computed_drop_set:
            paper_id = str(source_record["paper_id"])
            handwritten_record = handwritten_by_paper.get(paper_id)
            if handwritten_record is None or paper_id in emitted_handwritten:
                raise ValueError(
                    f"论文 {paper_id} 的替换手写题缺失或重复"
                )
            frozen_records.append(handwritten_record)
            emitted_handwritten.add(paper_id)
        else:
            frozen_records.append(frozen_reference_records[source_id])
    if len(frozen_records) != 100:
        raise ValueError(
            f"冻结 R100 应有 100 题，实际为 {len(frozen_records)} 题"
        )

    query_rows = [
        {
            "id": record["id"],
            "paper_id": record["paper_id"],
            "split": record["split"],
            "query_a": record["queries"]["A_zh_original"],
            "query_b": record["queries"]["B_zh_plus_en_keywords"],
            "english_keywords": record["queries"]["english_keywords"],
            "keywords_review_status": record["queries"][
                "keywords_review_status"
            ],
            "keywords_human_reviewed": record["queries"][
                "keywords_human_reviewed"
            ],
        }
        for record in frozen_records
    ]

    _write_jsonl_atomic(output_path, frozen_records)
    _write_jsonl_atomic(queries_path, query_rows)

    # 10. 汇总冻结报告。
    review_status_counts = Counter(
        str(record["review"]["status"]) for record in frozen_records
    )
    record_kind_counts = Counter(
        str(record["source"]["record_kind"]) for record in frozen_records
    )
    dev_kind_counts = Counter(
        str(record["source"]["record_kind"])
        for record in frozen_records
        if record["split"] == "dev"
    )
    val_kind_counts = Counter(
        str(record["source"]["record_kind"])
        for record in frozen_records
        if record["split"] == "val"
    )
    handwritten_origin_counts = Counter(
        str(record["source"]["handwritten_origin"])
        for record in frozen_records
        if record["source"]["record_kind"] == "handwritten"
    )
    token_histogram = Counter(
        len(record["queries"]["english_keywords"].split())
        for record in frozen_records
    )
    all_within_range = all(
        KEYWORD_MIN_TOKENS
        <= len(record["queries"]["english_keywords"].split())
        <= KEYWORD_MAX_TOKENS
        for record in frozen_records
    )

    per_paper: dict[str, dict[str, Any]] = {}
    for paper_id in sorted(paper_to_split):
        paper_records = [
            record
            for record in frozen_records
            if record["paper_id"] == paper_id
        ]
        reference_count = sum(
            1
            for record in paper_records
            if record["source"]["record_kind"] == "reference"
        )
        handwritten_records = [
            record
            for record in paper_records
            if record["source"]["record_kind"] == "handwritten"
        ]
        per_paper[paper_id] = {
            "split": paper_to_split[paper_id],
            "reference_count": reference_count,
            "handwritten_count": len(handwritten_records),
            "total": len(paper_records),
            "handwritten_id": (
                handwritten_records[0]["id"]
                if handwritten_records
                else None
            ),
            "handwritten_origin": (
                handwritten_records[0]["source"]["handwritten_origin"]
                if handwritten_records
                else None
            ),
        }

    ambiguity_decisions_applied = Counter(
        str(decision.get("decision"))
        for decision in ambiguity_decisions.values()
    )
    reference_revision_ids = sorted(
        record_id
        for record_id, entry in revision_by_id.items()
        if entry.get("basis", {}).get("review_decision") == "revise"
    )
    ambiguity_quote_adjustment_ids = sorted(
        record_id
        for record_id, entry in revision_by_id.items()
        if entry.get("basis", {}).get("review_decision") == "keep"
    )
    dropped_reference_questions = []
    for record_id in sorted(computed_drop_set):
        base_record = candidate_by_id[record_id]
        ambiguity = ambiguity_decisions.get(record_id)
        dropped_reference_questions.append(
            {
                "id": record_id,
                "paper_id": base_record["paper_id"],
                "split": base_record["split"],
                "base_mapping_status": base_record["mapping"][
                    "overall_status"
                ],
                "drop_basis": (
                    "ambiguity_resolution"
                    if ambiguity is not None
                    else "highest_question_number_policy"
                ),
                "drop_reason": (
                    ambiguity.get("reason")
                    if ambiguity is not None
                    else "按既定策略：开发集每篇以 1 道手写题替换 1 道参考题；"
                    "该篇按最高题号删除。"
                ),
                "replacement_handwritten_id": handwritten_id_map[
                    str(base_record["paper_id"])
                ],
                "keyword_decision": frozen_keyword_decisions[record_id][
                    "decision"
                ],
            }
        )

    handwritten_merges = []
    for paper_id, record_id in sorted(
        handwritten_id_map.items(), key=lambda item: item[1]
    ):
        record = handwritten_by_paper[paper_id]
        handwritten_merges.append(
            {
                "id": record_id,
                "paper_id": paper_id,
                "origin": record["source"]["handwritten_origin"],
                "simulation": record["source"]["simulation"],
                "review_status": record["review"]["status"],
                "ground_truth_chunk_ids": record["ground_truth_chunk_ids"],
                "resolution": record["mapping"]["resolution"],
                "source_artifacts": record["source"].get(
                    "source_artifacts", {}
                ),
            }
        )

    dataset_text_sha256 = _sha256_file(output_path)
    dataset_bytes = output_path.stat().st_size
    queries_sha256 = _sha256_file(queries_path)
    chunks_manifest_sha256 = _sha256_file(chunks_manifest_path)
    bm25_manifest_sha256 = _sha256_file(bm25_manifest_path)
    bm25_index_sha256 = hashlib.sha256(
        bm25_index_path.read_bytes()
    ).hexdigest()

    report = {
        "schema_version": SCHEMA_VERSION,
        "task": "D03 T09",
        "status": "frozen",
        "dataset_revision": FROZEN_DATASET_REVISION,
        "policy": {
            "description": (
                "90 参考题 + 10 手写题；开发/验证各 50、每篇 5；"
                "10 篇开发论文各以 1 道手写题替换 1 道参考题"
                "（selfrefine 去 R-069、swebench 去 R-015、rap 去 R-079，"
                "其余七篇按各自最高题号删除）；应用 7 条歧义裁决、"
                "9 条参考题复核修订与 21 条关键词静态修订，"
                "并明确区分真实学习者与模拟人类角色。"
            ),
            "explicit_drop_by_paper": EXPLICIT_DROP_BY_PAPER,
            "dropped_reference_ids": sorted(computed_drop_set),
            "keyword_token_range": [KEYWORD_MIN_TOKENS, KEYWORD_MAX_TOKENS],
        },
        "inputs": {
            "candidate_r": {
                **_artifact_meta(candidate_path),
                "record_count": len(candidate_records),
            },
            "chunks": {
                **_artifact_meta(chunks_path),
                "chunk_count": len(chunks),
            },
            "chunk_manifest": {
                **_artifact_meta(chunks_manifest_path),
            },
            "split": {
                **_artifact_meta(split_path),
                "seed": split_payload.get("seed"),
                "dev_paper_count": len(dev_papers),
                "val_paper_count": len(val_papers),
            },
            "metadata": _artifact_meta(metadata_path),
            "old_chunks": _artifact_meta(old_chunks_path),
            "handwritten": {
                **_artifact_meta(handwritten_path),
                "record_count": len(real_handwritten_records),
            },
            "human_reviews": {
                **_artifact_meta(human_reviews_path),
                "record_count": len(human_reviews),
            },
            "reference_revisions": {
                **_artifact_meta(reference_revisions_path),
                "revision_entry_count": len(revisions_entries),
            },
            "simulation": {
                "simulation_dir": display_path(simulation_dir),
                "ambiguity_resolutions": simulation_inputs[
                    "ambiguity_meta"
                ],
                "reference_keyword_review": simulation_inputs[
                    "keyword_review_meta"
                ],
                "independent_evidence_additions": {
                    **simulation_inputs["independent_evidence_meta"],
                    "addition_count": len(
                        simulation_inputs["independent_evidence"][
                            "additions"
                        ]
                    ),
                    "record_ids": sorted(independent_additions_by_id),
                },
                "draft_artifacts": {
                    paper_id: info["meta"]
                    for paper_id, info in sorted(drafts.items())
                },
                "review_artifacts": {
                    paper_id: info["meta"]
                    for paper_id, info in sorted(reviews.items())
                },
                "simulation_note": (
                    "模拟产物均为用户授权的 simulated_human_writer_agent / "
                    "simulated_human_reviewer_agent 生成，不代表真实学习者"
                    "或真实人工复核。"
                ),
            },
        },
        "index_fingerprint": {
            "chunks": {
                "path": display_path(chunks_path),
                "sha256": chunks_sha256,
                "chunk_count": len(chunks),
                "policy_id": chunks_manifest.get("policy", {}).get(
                    "policy_id"
                ),
                "corpus_fingerprint_sha256": chunks_manifest.get(
                    "corpus", {}
                ).get("fingerprint_sha256"),
            },
            "chunk_manifest": {
                "path": display_path(chunks_manifest_path),
                "sha256": chunks_manifest_sha256,
            },
            "bm25": {
                "manifest_path": display_path(bm25_manifest_path),
                "manifest_sha256": bm25_manifest_sha256,
                "index_path": display_path(bm25_index_path),
                "index_sha256": bm25_index_sha256,
                "config_sha256": bm25_manifest.get("config", {}).get(
                    "sha256"
                ),
                "corpus_fingerprint_sha256": bm25_corpus.get(
                    "corpus_fingerprint_sha256"
                ),
                "index_fingerprint_sha256": bm25_manifest.get(
                    "index", {}
                ).get("fingerprint_sha256"),
                "row_count": bm25_manifest.get("index", {}).get(
                    "row_count"
                ),
                "tokenizer": bm25_manifest.get("config", {}).get(
                    "tokenizer"
                ),
            },
            "split": {
                "path": display_path(split_path),
                "sha256": _sha256_file(split_path),
                "seed": split_payload.get("seed"),
            },
        },
        "outputs": {
            "dataset": {
                "path": display_path(output_path),
                "sha256": dataset_text_sha256,
                "bytes": dataset_bytes,
                "record_count": len(frozen_records),
            },
            "queries": {
                "path": display_path(queries_path),
                "sha256": queries_sha256,
                "record_count": len(query_rows),
            },
            "report": {"path": display_path(report_path)},
        },
        "summary": {
            "record_count": len(frozen_records),
            "reference_count": record_kind_counts.get("reference", 0),
            "handwritten_count": record_kind_counts.get("handwritten", 0),
            "paper_count": len(per_paper),
            "split_record_counts": {
                "dev": sum(
                    1 for record in frozen_records if record["split"] == "dev"
                ),
                "val": sum(
                    1 for record in frozen_records if record["split"] == "val"
                ),
            },
            "dev_record_kind_counts": {
                "reference": dev_kind_counts.get("reference", 0),
                "handwritten": dev_kind_counts.get("handwritten", 0),
            },
            "val_record_kind_counts": {
                "reference": val_kind_counts.get("reference", 0),
                "handwritten": val_kind_counts.get("handwritten", 0),
            },
            "handwritten_origin_counts": dict(handwritten_origin_counts),
            "dropped_reference_ids": sorted(computed_drop_set),
            "independent_evidence_ids": sorted(
                independent_additions_by_id
            ),
            "independent_evidence_addition_count": sum(
                len(items)
                for items in independent_additions_by_id.values()
            ),
            "human_reviewed_count": sum(
                1
                for record in frozen_records
                if record["review"]["human_reviewed"] is True
            ),
            "simulated_reviewed_count": sum(
                1
                for record in frozen_records
                if record["review"].get("reviewer")
                == SIMULATED_REVIEWER_AGENT
            ),
            "keyword_summary": {
                "reviewed_inputs": reference_keyword_summary[
                    "reviewed_inputs"
                ],
                "reference_decisions": reference_keyword_summary[
                    "decision_counts"
                ],
                "applied_pass_count": reference_keyword_summary[
                    "applied_to_frozen_counts"
                ].get("pass", 0),
                "applied_revise_count": reference_keyword_summary[
                    "applied_to_frozen_counts"
                ].get("revise", 0),
                "simulated_handwritten_pass_count": 9,
                "r_h01_proposed_count": 1,
                "all_within_5_to_10": all_within_range,
                "token_range": [KEYWORD_MIN_TOKENS, KEYWORD_MAX_TOKENS],
                "histogram_after": {
                    str(key): value
                    for key, value in sorted(token_histogram.items())
                },
            },
        },
        "handwritten_id_map": handwritten_id_map,
        "ambiguity_decisions_applied": dict(ambiguity_decisions_applied),
        "review_status_counts": dict(review_status_counts),
        "reference_revision_count": len(reference_revision_ids),
        "reference_revision_ids": reference_revision_ids,
        "ambiguity_quote_adjustment_ids": ambiguity_quote_adjustment_ids,
        "reference_revisions": revisions_entries,
        "ambiguity_resolutions": ambiguity_payload.get("decisions", []),
        "independent_evidence_additions": [
            {
                "id": str(addition["id"]).strip(),
                "paper_id": str(addition["paper_id"]).strip(),
                "split": str(addition["split"]).strip(),
                "support_quote": str(addition["support_quote"]).strip(),
                "chunk_id": str(addition["expected_chunk_id"]).strip(),
                "evidence_role": "independent_support",
                "reviewer": SIMULATED_REVIEWER_AGENT,
                "simulation": True,
                "human_reviewed": False,
                "pending_learner_review": True,
                "rationale": str(addition["rationale"]).strip(),
                "source_artifact": display_path(
                    simulation_inputs["independent_evidence_path"]
                ),
                "source_sha256": simulation_inputs[
                    "independent_evidence_meta"
                ]["sha256"],
            }
            for addition in simulation_inputs["independent_evidence"][
                "additions"
            ]
        ],
        "dropped_reference_questions": dropped_reference_questions,
        "handwritten_merges": handwritten_merges,
        "per_paper": per_paper,
        "keyword_records": frozen_keyword_decisions,
    }
    _write_json_atomic(report_path, report)
    return report
