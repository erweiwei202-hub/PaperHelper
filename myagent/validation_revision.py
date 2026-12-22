"""T13 验证题面版本化：VAL-050 纠错（v2）与 VAL-029 要点拆分（v3）。"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.corpus import PROJECT_ROOT, display_path
from myagent.review_common import (
    canonical_sha256,
    raw_file_sha256,
    read_json_object,
)
from myagent.validation_plan import verify_validation_plan


PLAN_VERSION_V2 = "validation-plan-v2"
PLAN_MANIFEST_VERSION_V2 = "validation-plan-manifest-v2"
PLAN_VERSION_V3 = "validation-plan-v3"
PLAN_MANIFEST_VERSION_V3 = "validation-plan-manifest-v3"
SOURCE_PLAN_ID = (
    "08439424c0fe1be9c781cd069c70a20f4ad70b6ca15a17e6befb2ac4af828404"
)
SOURCE_PLAN_VERSION = "validation-plan-v1"
SOURCE_PLAN_V2_ID = (
    "2f28f1a26eef2382d9e64e2001868f2d42a60914117c283fecff288fdf81e4d1"
)
SOURCE_PLAN_V2_VERSION = "validation-plan-v2"
CORRECTION_ID = "val-050-rationality-correction-v2"
CORRECTION_QUESTION_ID = "VAL-050"
CORRECTION_VERSION_FROM = 1
CORRECTION_VERSION_TO = 2
REVISION_V3_ID = "val-029-facet-split-and-val-050-preserved-v3"
REVISION_V3_QUESTION_ID = "VAL-029"
REVISION_V3_VERSION_FROM = 1
REVISION_V3_VERSION_TO = 2
EXPECTED_OLD_F1 = (
    "主观评估中最常关注的两个方面是连贯性（Coherence）和比率"
    "（Ratio，原文在此处截断）。"
)
EXPECTED_NEW_F1 = (
    "主观评估中最常关注的两个方面是连贯性（Coherence）和合理性"
    "（Rationality）。"
)
EXPECTED_VAL029_OLD_FACETS = {
    "F1": (
        "长上下文记忆会带来高计算成本与推理延迟、记忆长度超出预训练序列上限"
        "导致截断和信息丢失，以及推理中的偏差和不稳健性。"
    )
}
EXPECTED_VAL029_NEW_FACETS = {
    "F1": "长上下文记忆会带来高计算成本与推理延迟。",
    "F2": "记忆长度超出预训练序列上限会导致截断和信息丢失。",
    "F3": "长上下文记忆会导致推理中的偏差和不稳健性。",
}
EXPECTED_VAL029_OLD_EVIDENCE = [
    {
        "paper_id": "memorysurvey",
        "start_line": 1557,
        "end_line": 1559,
        "quote": (
            "the fast-growing long-context memory in practice results in high "
            "computational cost during LLM\ninference, due to the quadratic "
            "growth of the time complexity of attention computation with "
            "sequence\nlength."
        ),
        "facets": ["F1"],
        "mapped_chunk_ids": [
            "memorysurvey:5-2-1-memory-in-textual-form:l1552-1563:"
            "c51200-52200:944617843f6d"
        ],
    }
]
EXPECTED_VAL029_NEW_EVIDENCE = [
    {
        "paper_id": "memorysurvey",
        "start_line": 1557,
        "end_line": 1559,
        "quote": (
            "the fast-growing long-context memory in practice results in high "
            "computational cost during LLM\ninference, due to the quadratic "
            "growth of the time complexity of attention computation with "
            "sequence\nlength."
        ),
        "facets": ["F1"],
        "mapped_chunk_ids": [
            "memorysurvey:5-2-1-memory-in-textual-form:l1552-1563:"
            "c51200-52200:944617843f6d"
        ],
    },
    {
        "paper_id": "memorysurvey",
        "start_line": 1561,
        "end_line": 1563,
        "quote": (
            "during LLM’s pretraining, which makes a\ntruncation of memory "
            "necessary. Thus, it can lead to information loss due to the "
            "incompleteness\nof agent memory."
        ),
        "facets": ["F2"],
        "mapped_chunk_ids": [
            "memorysurvey:5-2-1-memory-in-textual-form:l1552-1563:"
            "c51200-52200:944617843f6d",
            "memorysurvey:5-2-1-memory-in-textual-form:l1561-1572:"
            "c52000-53000:60241dd54d92",
        ],
    },
    {
        "paper_id": "memorysurvey",
        "start_line": 1563,
        "end_line": 1566,
        "quote": (
            "Last but not least, it can lead to biases and unrobustness in "
            "LLM’s inference.\nSpecifically, a previous research [120] has "
            "shown that, the positions of text segments in a long\ncontext can "
            "greatly affect their utilization, so the memory in the "
            "long-context prompt can not be\ntreated equally and stably."
        ),
        "facets": ["F3"],
        "mapped_chunk_ids": [
            "memorysurvey:5-2-1-memory-in-textual-form:l1561-1572:"
            "c52000-53000:60241dd54d92"
        ],
    },
]
EXPECTED_VAL029_OLD_COVERAGE_CASES = [
    {
        "name": "initial_all_evidence",
        "evidence_indices": [0],
        "facets": ["F1"],
        "complete": True,
    }
]
EXPECTED_VAL029_NEW_COVERAGE_CASES = [
    {
        "name": "initial_all_evidence",
        "evidence_indices": [0, 1, 2],
        "facets": ["F1", "F2", "F3"],
        "complete": True,
    },
    {
        "name": "cost_and_truncation_only",
        "evidence_indices": [0, 1],
        "facets": ["F1", "F2"],
        "complete": False,
    },
]

DEFAULT_SOURCE_PLAN = PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v1.json"
DEFAULT_SOURCE_MANIFEST = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v1.manifest.json"
)
DEFAULT_PLAN_V2_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v2.json"
)
DEFAULT_MANIFEST_V2_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v2.manifest.json"
)
DEFAULT_QUESTION_ROOT_V1 = PROJECT_ROOT / "data" / "retrieval"
DEFAULT_QUESTION_ROOT_V2 = PROJECT_ROOT / "data" / "retrieval" / "val-v2"
DEFAULT_FROZEN_V2_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "retrieval"
    / "frozen"
    / "retrieval-bank-v2"
    / "val.manifest.json"
)
DEFAULT_SOURCE_PLAN_V2 = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v2.json"
)
DEFAULT_SOURCE_MANIFEST_V2 = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v2.manifest.json"
)
DEFAULT_PLAN_V3_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v3.json"
)
DEFAULT_MANIFEST_V3_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v3.manifest.json"
)
DEFAULT_QUESTION_ROOT_V3 = PROJECT_ROOT / "data" / "retrieval" / "val-v3"
DEFAULT_FROZEN_V3_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "retrieval"
    / "frozen"
    / "retrieval-bank-v3"
    / "val.manifest.json"
)
DEFAULT_FIRST_USE_PATH = PROJECT_ROOT / "runs" / "t13" / "first-use.txt"
DEFAULT_V1_RUN_ROOT = (PROJECT_ROOT / "runs" / "t13").as_posix()
DEFAULT_V2_RUN_ROOT = (PROJECT_ROOT / "runs" / "t13-v2").as_posix()
DEFAULT_V3_RUN_ROOT = (PROJECT_ROOT / "runs" / "t13-v3").as_posix()
DEFAULT_RERANK_CACHE_ROOT = (
    PROJECT_ROOT / "runs" / "t13" / "cache" / "rerank"
).as_posix()
V1_BLOCKED_FREEZE_ID = (
    "9aac4cd16d3451627785ecff9807db02891f4071e5c8618c354fc9845256f492"
)
V1_BLOCKED_AT = "2026-12-22T08:45:23.404087+00:00"


def _default_run_paths(project_root: Path) -> dict[str, Any]:
    root = Path(project_root)
    return {
        "first_use_path": root / "runs" / "t13" / "first-use.txt",
        "v1_run_root": (root / "runs" / "t13").as_posix(),
        "v2_run_root": (root / "runs" / "t13-v2").as_posix(),
        "v3_run_root": (root / "runs" / "t13-v3").as_posix(),
        "rerank_cache_root": (
            root / "runs" / "t13" / "cache" / "rerank"
        ).as_posix(),
    }


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _immutable_state(
    path: Path,
    payload: Mapping[str, Any],
    *,
    label: str = "v2",
) -> str:
    path = Path(path)
    if not path.exists():
        return "write"
    existing = read_json_object(path, f"不可变验证计划 {label} 产物")
    if canonical_sha256(existing) == canonical_sha256(payload):
        return "unchanged"
    return "conflict"


def _write_immutable_artifacts(
    artifacts: Sequence[tuple[Path, dict[str, Any]]],
    *,
    label: str = "v2",
) -> dict[str, str]:
    states: dict[str, str] = {}
    conflicts: list[str] = []
    for path, payload in artifacts:
        state = _immutable_state(path, payload, label=label)
        states[display_path(path)] = state
        if state == "conflict":
            conflicts.append(str(path))
    if conflicts:
        raise ValueError(
            f"不可变验证计划 {label} 产物已存在且内容不同："
            + "；".join(conflicts)
        )
    for path, payload in artifacts:
        if _immutable_state(path, payload, label=label) == "write":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_json_bytes(payload))
    return states


def _resolve_input(path: Path | str, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else Path(project_root) / candidate


def _artifact_path(path: Path, project_root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path(project_root).resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _load_split_question_map(
    question_root: Path,
    split: str = "val",
) -> dict[str, dict[str, Any]]:
    prefix = "VAL" if split == "val" else "DEV"
    directory = Path(question_root) / split
    if not directory.is_dir():
        raise FileNotFoundError(f"题库划分目录不存在：{directory}")
    questions: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob(f"{prefix}-*.json")):
        payload = read_json_object(path, "题目文件")
        question_id = str(payload.get("id", "")).strip()
        if question_id != path.stem:
            raise ValueError(f"题目文件与题号不一致：{path}")
        if question_id in questions:
            raise ValueError(f"题号重复：{question_id}")
        questions[question_id] = payload
    if len(questions) != 60:
        raise ValueError(f"{question_root} 的 {split} 题数不是 60：{len(questions)}")
    return questions


def _canonical_question_line(question: Mapping[str, Any]) -> str:
    return json.dumps(
        question,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def question_bank_frozen_sha256(
    questions: Mapping[str, Mapping[str, Any]],
) -> str:
    """按题库冻结快照格式计算 val.jsonl 的规范 LF SHA-256。"""
    text = "".join(
        _canonical_question_line(questions[question_id]) + "\n"
        for question_id in sorted(questions)
    )
    return _sha256_bytes(text.encode("utf-8"))


def validate_question_correction(
    v1_questions: Mapping[str, Mapping[str, Any]],
    v2_questions: Mapping[str, Mapping[str, Any]],
    *,
    question_id: str = CORRECTION_QUESTION_ID,
    expected_old_f1: str = EXPECTED_OLD_F1,
    expected_new_f1: str = EXPECTED_NEW_F1,
) -> dict[str, Any]:
    """核对 v2 相对 v1 只修正指定题目的版本和 F1，其余内容逐字不变。"""
    if set(v1_questions) != set(v2_questions):
        missing = sorted(set(v1_questions) - set(v2_questions))
        extra = sorted(set(v2_questions) - set(v1_questions))
        raise ValueError(f"v1/v2 题号集合不一致：缺少 {missing}，多出 {extra}")
    changed_ids = sorted(
        qid
        for qid in v1_questions
        if canonical_sha256(v1_questions[qid])
        != canonical_sha256(v2_questions[qid])
    )
    if changed_ids != [question_id]:
        raise ValueError(f"只允许 {question_id} 变化，实际变化：{changed_ids}")
    old = copy.deepcopy(v1_questions[question_id])
    new = copy.deepcopy(v2_questions[question_id])
    if old.get("version") != CORRECTION_VERSION_FROM or new.get("version") != CORRECTION_VERSION_TO:
        raise ValueError(
            f"{question_id} 版本必须从 {CORRECTION_VERSION_FROM} 变为 "
            f"{CORRECTION_VERSION_TO}"
        )
    old_facets = copy.deepcopy(old.get("facets"))
    new_facets = copy.deepcopy(new.get("facets"))
    if not isinstance(old_facets, dict) or not isinstance(new_facets, dict):
        raise ValueError(f"{question_id} 缺少 facets 对象")
    if old_facets.get("F1") != expected_old_f1:
        raise ValueError(f"{question_id} v1 F1 与预期纠错前文本不一致")
    if new_facets.get("F1") != expected_new_f1:
        raise ValueError(f"{question_id} v2 F1 与批准的新文本不一致")
    old_facets.pop("F1", None)
    new_facets.pop("F1", None)
    if old_facets != new_facets:
        raise ValueError(f"{question_id} 除 F1 外的其它要点发生变化")
    old.pop("version", None)
    new.pop("version", None)
    old["facets"] = old_facets
    new["facets"] = new_facets
    if old != new:
        raise ValueError(
            f"{question_id} 除 version 与 facets.F1 外还有字段变化"
        )
    return {
        "question_id": question_id,
        "only_changed_question": True,
        "fields_changed": ["version", "facets.F1"],
        "version": {
            "from": CORRECTION_VERSION_FROM,
            "to": CORRECTION_VERSION_TO,
        },
        "question_text_changed": False,
        "standalone_query_changed": False,
        "type_changed": False,
        "other_facets_changed": False,
        "evidence_and_coverage_cases_unchanged": True,
        "f1": {
            "from": expected_old_f1,
            "to": expected_new_f1,
        },
        "other_questions_identical": True,
    }


def validate_question_revision_v3(
    v2_questions: Mapping[str, Mapping[str, Any]],
    v3_questions: Mapping[str, Mapping[str, Any]],
    *,
    question_id: str = REVISION_V3_QUESTION_ID,
    expected_old_facets: Mapping[str, str] = EXPECTED_VAL029_OLD_FACETS,
    expected_new_facets: Mapping[str, str] = EXPECTED_VAL029_NEW_FACETS,
    expected_old_evidence: Sequence[Mapping[str, Any]] = (
        EXPECTED_VAL029_OLD_EVIDENCE
    ),
    expected_new_evidence: Sequence[Mapping[str, Any]] = (
        EXPECTED_VAL029_NEW_EVIDENCE
    ),
    expected_old_coverage_cases: Sequence[Mapping[str, Any]] = (
        EXPECTED_VAL029_OLD_COVERAGE_CASES
    ),
    expected_new_coverage_cases: Sequence[Mapping[str, Any]] = (
        EXPECTED_VAL029_NEW_COVERAGE_CASES
    ),
) -> dict[str, Any]:
    """核对 v3 相对 v2 只按批准方案拆分 VAL-029 的要点、证据与覆盖案例。"""
    if set(v2_questions) != set(v3_questions):
        missing = sorted(set(v2_questions) - set(v3_questions))
        extra = sorted(set(v3_questions) - set(v2_questions))
        raise ValueError(f"v2/v3 题号集合不一致：缺少 {missing}，多出 {extra}")
    changed_ids = sorted(
        qid
        for qid in v2_questions
        if canonical_sha256(v2_questions[qid])
        != canonical_sha256(v3_questions[qid])
    )
    if changed_ids != [question_id]:
        raise ValueError(f"只允许 {question_id} 变化，实际变化：{changed_ids}")
    old = copy.deepcopy(v2_questions[question_id])
    new = copy.deepcopy(v3_questions[question_id])
    if (
        old.get("version") != REVISION_V3_VERSION_FROM
        or new.get("version") != REVISION_V3_VERSION_TO
    ):
        raise ValueError(
            f"{question_id} 版本必须从 {REVISION_V3_VERSION_FROM} 变为 "
            f"{REVISION_V3_VERSION_TO}"
        )
    old_facets = old.get("facets")
    new_facets = new.get("facets")
    if not isinstance(old_facets, dict) or not isinstance(new_facets, dict):
        raise ValueError(f"{question_id} 缺少 facets 对象")
    if old_facets != dict(expected_old_facets):
        raise ValueError(f"{question_id} v2 facets 与批准的拆分前文本不一致")
    if new_facets != dict(expected_new_facets):
        raise ValueError(f"{question_id} v3 facets 与批准的三段拆分不一致")
    old_evidence = old.get("evidence")
    new_evidence = new.get("evidence")
    if old_evidence != list(expected_old_evidence):
        raise ValueError(f"{question_id} v2 evidence 与拆分前证据不一致")
    if new_evidence != list(expected_new_evidence):
        raise ValueError(f"{question_id} v3 evidence 与批准的原文映射不一致")
    old_coverage = old.get("coverage_cases")
    new_coverage = new.get("coverage_cases")
    if old_coverage != list(expected_old_coverage_cases):
        raise ValueError(
            f"{question_id} v2 coverage_cases 与拆分前覆盖案例不一致"
        )
    if new_coverage != list(expected_new_coverage_cases):
        raise ValueError(
            f"{question_id} v3 coverage_cases 与批准覆盖案例不一致"
        )

    facet_keys = set(new_facets)
    covered_by_evidence: dict[str, set[str]] = {
        facet: set() for facet in facet_keys
    }
    for index, item in enumerate(new_evidence):
        if not isinstance(item, Mapping):
            raise ValueError(f"{question_id} v3 evidence[{index}] 不是对象")
        item_facets = list(item.get("facets") or [])
        if not item_facets or any(
            facet not in facet_keys for facet in item_facets
        ):
            raise ValueError(
                f"{question_id} v3 evidence[{index}] 引用了未定义要点"
            )
        for facet in item_facets:
            covered_by_evidence[facet].add(str(index))
    for case_index, case in enumerate(new_coverage):
        if not isinstance(case, Mapping):
            raise ValueError(
                f"{question_id} v3 coverage_cases[{case_index}] 不是对象"
            )
        indices = list(case.get("evidence_indices") or [])
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= len(new_evidence)
            for index in indices
        ):
            raise ValueError(
                f"{question_id} v3 coverage_cases[{case_index}] 证据下标无效"
            )
        case_facets = list(case.get("facets") or [])
        if any(facet not in facet_keys for facet in case_facets):
            raise ValueError(
                f"{question_id} v3 coverage_cases[{case_index}] 引用了未定义要点"
            )
        covered: set[str] = set()
        for index in indices:
            covered.update(new_evidence[index].get("facets") or [])
        if bool(case.get("complete")) != (covered == facet_keys):
            raise ValueError(
                f"{question_id} v3 coverage_cases[{case_index}] 的 complete "
                "与证据覆盖不符"
            )
        if set(case_facets) != covered:
            raise ValueError(
                f"{question_id} v3 coverage_cases[{case_index}] 的 facets "
                "与证据覆盖不符"
            )

    old_rest = copy.deepcopy(old)
    new_rest = copy.deepcopy(new)
    for field in ("version", "facets", "evidence", "coverage_cases"):
        old_rest.pop(field, None)
        new_rest.pop(field, None)
    if old_rest != new_rest:
        raise ValueError(
            f"{question_id} 除 version、facets、evidence、coverage_cases "
            "外还有字段变化"
        )
    return {
        "question_id": question_id,
        "only_changed_question_vs_v2": True,
        "fields_changed_vs_v2": [
            "version",
            "facets",
            "evidence",
            "coverage_cases",
        ],
        "version": {
            "from": REVISION_V3_VERSION_FROM,
            "to": REVISION_V3_VERSION_TO,
        },
        "question_text_changed": False,
        "standalone_query_changed": False,
        "type_changed": False,
        "paper_ids_changed": False,
        "other_fields_unchanged": True,
        "facets": {
            "from": copy.deepcopy(old_facets),
            "to": copy.deepcopy(new_facets),
        },
        "evidence": {
            "old_count": len(old_evidence),
            "new_count": len(new_evidence),
            "from": copy.deepcopy(old_evidence),
            "to": copy.deepcopy(new_evidence),
        },
        "coverage_cases": {
            "from": copy.deepcopy(old_coverage),
            "to": copy.deepcopy(new_coverage),
        },
        "other_questions_identical": True,
    }


def _verify_frozen_bank(
    manifest_path: Path,
    questions: Mapping[str, Mapping[str, Any]],
    project_root: Path,
    *,
    expected_bank_version: str = "retrieval-bank-v2",
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest = read_json_object(manifest_path, "题库冻结清单")
    if manifest.get("bank_version") != expected_bank_version:
        raise ValueError(
            f"题库冻结版本名不是 {expected_bank_version}"
        )
    if manifest.get("split") != "val":
        raise ValueError("题库冻结划分不是 val")
    if int(manifest.get("question_count") or 0) != 60:
        raise ValueError("题库冻结题数不是 60")
    computed = question_bank_frozen_sha256(questions)
    if manifest.get("frozen_sha256") != computed:
        raise ValueError("题库冻结快照摘要与当前题库文件不一致")
    frozen_path = _resolve_input(
        str(manifest.get("frozen_path") or ""), project_root
    )
    if not frozen_path.is_file():
        raise FileNotFoundError(f"缺少题库冻结文件：{frozen_path}")
    actual = _sha256_bytes(frozen_path.read_bytes())
    if actual != computed:
        raise ValueError("题库冻结文件字节摘要不一致")
    expected_ids = list(manifest.get("question_ids") or [])
    if expected_ids != sorted(questions):
        raise ValueError("题库冻结清单题号与当前题库不一致")
    return {
        "manifest_path": manifest_path,
        "frozen_path": frozen_path,
        "manifest": manifest,
    }


def _rebind_commands(
    *,
    question_dir: str,
    run_root: str,
    cache_root: str,
) -> dict[str, list[str]]:
    win_root = run_root.replace("/", "\\")
    rewrite_dir = f"{run_root}/rewrites"
    retrieval_dir = f"{run_root}/retrieval"
    rerank_dir = f"{run_root}/rerank"
    return {
        "rewrite": [
            '"%PY%" -X utf8 -m myagent rewrite-batch --backend local-onnx '
            f"--questions-dir {question_dir} --split val "
            "--from-id VAL-001 --to-id VAL-060 "
            f"--output-dir {rewrite_dir} "
            "--model-dir models/opus-mt-zh-en "
            "--threads 4 --max-input-tokens 256 --max-new-tokens 64"
        ],
        "retrieval": [
            '"%PY%" -X utf8 -m myagent retrieve-batch '
            f"--questions-dir {question_dir} --split val "
            "--from-id VAL-001 --to-id VAL-060 "
            "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
            "--chunk-config configs/chunking.json "
            "--metadata reference/corpus/papers_meta.jsonl "
            "--text-dir reference/corpus/papers/text "
            "--config configs/bm25.json --index corpus/bm25.sqlite "
            "--index-manifest corpus/bm25_manifest.json --protocol P1 "
            f"--method bm25 --output-dir {retrieval_dir}/p1-b",
            '"%PY%" -X utf8 -m myagent retrieve-batch '
            f"--questions-dir {question_dir} --split val "
            "--from-id VAL-001 --to-id VAL-060 "
            "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
            "--chunk-config configs/chunking.json "
            "--metadata reference/corpus/papers_meta.jsonl "
            "--text-dir reference/corpus/papers/text "
            "--config configs/bm25.json --index corpus/bm25.sqlite "
            "--index-manifest corpus/bm25_manifest.json "
            "--dense-dir .cache/dense --model-dir models/bge-m3 "
            f"--protocol P1 --method dense --output-dir {retrieval_dir}/p1-d",
            '"%PY%" -X utf8 -m myagent retrieve-batch '
            f"--questions-dir {question_dir} --split val "
            "--from-id VAL-001 --to-id VAL-060 "
            "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
            "--chunk-config configs/chunking.json "
            "--metadata reference/corpus/papers_meta.jsonl "
            "--text-dir reference/corpus/papers/text "
            "--config configs/bm25.json --index corpus/bm25.sqlite "
            "--index-manifest corpus/bm25_manifest.json "
            "--dense-dir .cache/dense --model-dir models/bge-m3 "
            '--protocol P2 --rewrite-run-dir "%REWRITE_RUN%" '
            f"--method hybrid --output-dir {retrieval_dir}/p2-h",
        ],
        "rewrite_discovery": [
            'set "REWRITE_COUNT=0"',
            'set "REWRITE_RUN="',
            f'for /d %D in ("{win_root}\\rewrites\\p2-rewrite-*") do '
            'set /a REWRITE_COUNT+=1 >nul & set "REWRITE_RUN=%D"',
            'if not "%REWRITE_COUNT%"=="1" '
            "(echo [错误] 应有且仅有一个 P2 改写批次 & pause & exit)",
            'if not exist "%REWRITE_RUN%\\summary.json" '
            "(echo [错误] P2 改写批次缺少 summary.json & pause & exit)",
        ],
        "source_discovery": [
            'set "N=0"',
            'set "SRC_P1_D="',
            f'for /d %D in ("{win_root}\\retrieval\\p1-d\\*") do '
            'set /a N+=1 >nul & set "SRC_P1_D=%D"',
            'if not "%N%"=="1" '
            "(echo [错误] P1-D 需要且仅需要一个来源 & pause & exit)",
            'if not exist "%SRC_P1_D%\\summary.json" '
            "(echo [错误] P1-D 来源缺少 summary.json & pause & exit)",
            'set "N=0"',
            'set "SRC_P2_H="',
            f'for /d %D in ("{win_root}\\retrieval\\p2-h\\*") do '
            'set /a N+=1 >nul & set "SRC_P2_H=%D"',
            'if not "%N%"=="1" '
            "(echo [错误] P2-H 需要且仅需要一个来源 & pause & exit)",
            'if not exist "%SRC_P2_H%\\summary.json" '
            "(echo [错误] P2-H 来源缺少 summary.json & pause & exit)",
        ],
        "rerank": [
            '"%PY%" -X utf8 -m myagent rerank-batch '
            f"--cache-dir {cache_root} --cache-mode fill "
            "--model-dir models/bge-reranker-v2-m3 --precision int8 "
            "--batch-size 1 --max-length 1024 --threads 4 "
            "--chunks corpus/chunks.jsonl --from-id VAL-001 --to-id VAL-060 "
            '--run "%SRC_P1_D%" '
            f"--output-dir {rerank_dir}/p1-dr",
            '"%PY%" -X utf8 -m myagent rerank-batch '
            f"--cache-dir {cache_root} --cache-mode fill "
            "--model-dir models/bge-reranker-v2-m3 --precision int8 "
            "--batch-size 1 --max-length 1024 --threads 4 "
            "--chunks corpus/chunks.jsonl --from-id VAL-001 --to-id VAL-060 "
            '--run "%SRC_P2_H%" '
            f"--output-dir {rerank_dir}/p2-hr",
        ],
    }


def _ordered_plan_body(
    source_plan: Mapping[str, Any],
    *,
    generated_at: str,
    question_correction: Mapping[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key, value in source_plan.items():
        if key == "plan_id":
            continue
        if key == "plan_version":
            body[key] = PLAN_VERSION_V2
            continue
        if key == "generated_at":
            body[key] = generated_at
            continue
        body[key] = copy.deepcopy(value)
        if key == "status":
            body[key] = "frozen_question_correction_not_run"
            body["question_correction"] = copy.deepcopy(
                dict(question_correction)
            )
    if "question_correction" not in body:
        body["question_correction"] = copy.deepcopy(dict(question_correction))
    return body


def _correction_metadata(
    *,
    source_plan_path: Path,
    source_manifest_path: Path,
    source_plan: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
    question_root_v1: Path,
    question_root_v2: Path,
    v1_questions: Mapping[str, Mapping[str, Any]],
    v2_questions: Mapping[str, Mapping[str, Any]],
    v1_file_sha256: str,
    v2_file_sha256: str,
    v1_frozen_sha256: str,
    v2_frozen_sha256: str,
    v2_frozen_manifest_path: Path,
    v2_frozen_path: Path,
    question_diff: Mapping[str, Any],
    first_use_time: str,
    correction_time: str,
    v1_run_root: str,
    v2_run_root: str,
    rerank_cache_root: str,
    project_root: Path,
) -> dict[str, Any]:
    question_dir = _artifact_path(question_root_v2 / "val", project_root)
    commands = _rebind_commands(
        question_dir=question_dir,
        run_root=v2_run_root,
        cache_root=rerank_cache_root,
    )
    return {
        "schema_version": 1,
        "correction_id": CORRECTION_ID,
        "reason": (
            "v1 首轮标注覆盖门发现 VAL-050 冻结 F1 把原文的 Rationality 误写为 "
            "Ratio（原文在此处截断），属于冻结题面的字面事实错误；按原文字面"
            "核对后做最小版本化纠错，不基于任何配置成绩或排序调参。"
        ),
        "trigger": {
            "type": "v1_label_freeze_blocked_and_source_fact_check",
            "v1_blocked_freeze_id": V1_BLOCKED_FREEZE_ID,
            "v1_blocked_at": V1_BLOCKED_AT,
            "blocked_reason": "VAL-050 uncovered required facet F1",
            "first_val_use_at": first_use_time,
            "correction_recorded_at": correction_time,
            "score_based_tuning": False,
            "validation_scores_used_for_correction": False,
        },
        "source_plan": {
            "path": _artifact_path(source_plan_path, project_root),
            "plan_id": source_plan.get("plan_id") or SOURCE_PLAN_ID,
            "file_sha256": raw_file_sha256(source_plan_path),
            "manifest_path": _artifact_path(
                source_manifest_path, project_root
            ),
            "manifest_file_sha256": raw_file_sha256(source_manifest_path),
        },
        "question_banks": {
            "v1": {
                "root": _artifact_path(question_root_v1, project_root),
                "question_count": len(v1_questions),
                "question_set_sha256": question_bank_frozen_sha256(
                    v1_questions
                ),
                "val_050_file_sha256": v1_file_sha256,
                "frozen_val_sha256": v1_frozen_sha256,
            },
            "v2": {
                "root": _artifact_path(question_root_v2, project_root),
                "question_count": len(v2_questions),
                "question_set_sha256": v2_frozen_sha256,
                "val_050_file_sha256": v2_file_sha256,
                "frozen_val_path": _artifact_path(
                    v2_frozen_path, project_root
                ),
                "frozen_val_sha256": v2_frozen_sha256,
                "frozen_manifest_path": _artifact_path(
                    v2_frozen_manifest_path, project_root
                ),
            },
        },
        "question_change": {
            **dict(question_diff),
            "source_quote": {
                "paper_id": "memorysurvey",
                "source_path": "reference/corpus/papers/text/memorysurvey.txt",
                "start_line": 2041,
                "end_line": 2058,
                "original_term": "Rationality",
                "original_definition": (
                    "Rationality. This aspect aims to evaluate whether the "
                    "recalled memory is reasonable."
                ),
            },
        },
        "unchanged_experiment_choices": {
            "selected_configs": ["P1-B", "P1-DR", "P2-H", "P2-HR"],
            "support_runs": ["P1-D"],
            "planned_scored_combinations": 240,
            "planned_support_outputs": 60,
            "primary_metric": "Complete Evidence Hit@5",
            "primary_denominator": 60,
            "secondary_metrics_ref": "t13_experiment_card.secondary_metrics",
            "pairing_family_ref": "t13_experiment_card.pairing_family",
            "models_prompts_indexes_fusion_rerank_and_cache_settings_unchanged": True,
            "configs_metrics_budget_and_seed_unchanged": True,
            "t13_experiment_card_preserved_verbatim": True,
            "score_based_tuning": False,
        },
        "execution_rebinding": {
            "reason": (
                "VAL-050 的 question_version 和 v2 题库冻结摘要已变化；"
                "按运行身份规则重新绑定并复跑全部 60×4 计分配置与 P1-D 来源。"
            ),
            "question_root": _artifact_path(question_root_v2, project_root),
            "question_dir": question_dir,
            "v1_run_root": v1_run_root,
            "v2_run_root": v2_run_root,
            "rewrite_dir": f"{v2_run_root}/rewrites",
            "retrieval_dir": f"{v2_run_root}/retrieval",
            "rerank_dir": f"{v2_run_root}/rerank",
            "rerank_cache_dir": rerank_cache_root,
            "rerank_cache_condition": (
                "复用 v1 相同查询-候选对的冻结缓存；v2 的 60 题查询文本未变，"
                "按实际命中的 warm_hit 记录，不把缓存延迟写成冷填充。"
            ),
            "rerun_configs": ["P1-B", "P1-DR", "P2-H", "P2-HR", "P1-D"],
            "commands": {
                **commands,
            },
            "supersession_marker": (
                f"{v1_run_root}/superseded-by-validation-v2.json"
            ),
        },
    }


def _build_v2_payloads(
    *,
    source_plan_path: Path = DEFAULT_SOURCE_PLAN,
    source_manifest_path: Path | None = None,
    question_root_v1: Path = DEFAULT_QUESTION_ROOT_V1,
    question_root_v2: Path = DEFAULT_QUESTION_ROOT_V2,
    frozen_bank_v2_manifest_path: Path = DEFAULT_FROZEN_V2_MANIFEST,
    output_path: Path = DEFAULT_PLAN_V2_OUTPUT,
    manifest_path: Path | None = None,
    generated_at: str | None = None,
    correction_time: str | None = None,
    first_use_time: str | None = None,
    first_use_path: Path | None = None,
    v1_run_root: str | None = None,
    v2_run_root: str | None = None,
    rerank_cache_root: str | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    source_root = Path(source_root)
    defaults = _default_run_paths(project_root)
    first_use_path = (
        Path(first_use_path)
        if first_use_path is not None
        else Path(defaults["first_use_path"])
    )
    v1_run_root = (
        str(v1_run_root)
        if v1_run_root is not None
        else str(defaults["v1_run_root"])
    )
    v2_run_root = (
        str(v2_run_root)
        if v2_run_root is not None
        else str(defaults["v2_run_root"])
    )
    rerank_cache_root = (
        str(rerank_cache_root)
        if rerank_cache_root is not None
        else str(defaults["rerank_cache_root"])
    )
    source_plan_path = Path(source_plan_path)
    if source_manifest_path is None:
        source_manifest_path = source_plan_path.with_name(
            source_plan_path.stem + ".manifest.json"
        )
    source_manifest_path = Path(source_manifest_path)
    output_path = Path(output_path)
    if manifest_path is None:
        manifest_path = output_path.with_name(
            output_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)

    if verify_source:
        kwargs = dict(source_verify_kwargs or {})
        kwargs.setdefault("manifest_path", source_manifest_path)
        kwargs.setdefault("source_root", source_root)
        kwargs.setdefault("require_local_text", require_local_text)
        source_verification = verify_validation_plan(
            source_plan_path, **kwargs
        )
        if not source_verification.get("ok"):
            raise ValueError(
                "v1 验证冻结计划校验失败，不能生成 v2："
                + "；".join(source_verification.get("errors") or [])
            )
    else:
        source_verification = {"ok": True, "skipped": True}

    source_plan = read_json_object(source_plan_path, "v1 验证冻结计划")
    if source_plan.get("plan_version") != SOURCE_PLAN_VERSION:
        raise ValueError("源计划不是 validation-plan-v1")
    if source_plan.get("plan_id") != SOURCE_PLAN_ID:
        raise ValueError("源计划 ID 与已冻结的 T12 计划 ID 不一致")
    source_manifest = read_json_object(
        source_manifest_path, "v1 验证冻结清单"
    )
    if source_manifest.get("plan_id") != source_plan.get("plan_id"):
        raise ValueError("源计划清单与计划 ID 不一致")

    v1_questions = _load_split_question_map(question_root_v1, "val")
    v2_questions = _load_split_question_map(question_root_v2, "val")
    question_diff = validate_question_correction(
        v1_questions, v2_questions
    )

    v1_frozen_sha = question_bank_frozen_sha256(v1_questions)
    v1_plan_val_sha = (
        (source_plan.get("t13_experiment_card") or {})
        .get("val_read_guard", {})
        .get("val_frozen_sha256")
    )
    if v1_frozen_sha != v1_plan_val_sha:
        raise ValueError(
            "v1 val 题库规范冻结摘要与 validation-plan-v1 不一致"
        )

    frozen_v2 = _verify_frozen_bank(
        frozen_bank_v2_manifest_path, v2_questions, project_root
    )
    v2_frozen_sha = frozen_v2["manifest"]["frozen_sha256"]
    v2_frozen_path = frozen_v2["frozen_path"]

    resolved_generated_at = (
        generated_at
        or datetime.now(timezone.utc).isoformat()
    )
    resolved_correction_time = correction_time or resolved_generated_at
    if first_use_time is not None:
        resolved_first_use = first_use_time
    elif first_use_path.is_file():
        resolved_first_use = first_use_path.read_text(
            encoding="utf-8"
        ).strip()
    else:
        raise FileNotFoundError(
            f"缺少首次使用时间记录：{first_use_path}"
        )
    if not resolved_first_use:
        raise ValueError("首次使用时间不能为空")

    question_correction = _correction_metadata(
        source_plan_path=source_plan_path,
        source_manifest_path=source_manifest_path,
        source_plan=source_plan,
        source_manifest=source_manifest,
        question_root_v1=question_root_v1,
        question_root_v2=question_root_v2,
        v1_questions=v1_questions,
        v2_questions=v2_questions,
        v1_file_sha256=raw_file_sha256(
            question_root_v1 / "val" / f"{CORRECTION_QUESTION_ID}.json"
        ),
        v2_file_sha256=raw_file_sha256(
            question_root_v2 / "val" / f"{CORRECTION_QUESTION_ID}.json"
        ),
        v1_frozen_sha256=v1_frozen_sha,
        v2_frozen_sha256=v2_frozen_sha,
        v2_frozen_manifest_path=frozen_bank_v2_manifest_path,
        v2_frozen_path=v2_frozen_path,
        question_diff=question_diff,
        first_use_time=resolved_first_use,
        correction_time=resolved_correction_time,
        v1_run_root=v1_run_root,
        v2_run_root=v2_run_root,
        rerank_cache_root=rerank_cache_root,
        project_root=project_root,
    )

    body = _ordered_plan_body(
        source_plan,
        generated_at=resolved_generated_at,
        question_correction=question_correction,
    )
    plan_id = canonical_sha256(body)
    plan_payload: dict[str, Any] = {}
    for key, value in body.items():
        if key == "plan_version":
            plan_payload[key] = value
            plan_payload["plan_id"] = plan_id
        else:
            plan_payload[key] = value

    plan_bytes = _json_bytes(plan_payload)
    manifest_payload = {
        "schema_version": 1,
        "manifest_version": PLAN_MANIFEST_VERSION_V2,
        "plan_id": plan_id,
        "generated_at": resolved_generated_at,
        "plan": {
            "path": _artifact_path(output_path, project_root),
            "bytes": len(plan_bytes),
            "sha256": _sha256_bytes(plan_bytes),
            "canonical_sha256": canonical_sha256(plan_payload),
        },
        "selection_analysis": copy.deepcopy(
            source_manifest.get("selection_analysis") or {}
        ),
        "derived_from_plan": {
            "path": _artifact_path(source_plan_path, project_root),
            "plan_id": source_plan.get("plan_id"),
            "file_sha256": raw_file_sha256(source_plan_path),
            "manifest_path": _artifact_path(
                source_manifest_path, project_root
            ),
            "manifest_file_sha256": raw_file_sha256(source_manifest_path),
        },
        "question_correction": {
            "correction_id": CORRECTION_ID,
            "question_id": CORRECTION_QUESTION_ID,
            "v2_question_set_sha256": v2_frozen_sha,
            "v2_val_050_file_sha256": question_correction[
                "question_banks"
            ]["v2"]["val_050_file_sha256"],
        },
    }
    return {
        "source_plan": source_plan,
        "source_manifest": source_manifest,
        "plan_payload": plan_payload,
        "manifest_payload": manifest_payload,
        "plan_id": plan_id,
        "plan_bytes": plan_bytes,
        "source_verification": source_verification,
        "v2_question_set_sha256": v2_frozen_sha,
        "v2_val_050_file_sha256": question_correction[
            "question_banks"
        ]["v2"]["val_050_file_sha256"],
    }


def build_validation_plan_v2(
    *,
    source_plan_path: Path = DEFAULT_SOURCE_PLAN,
    source_manifest_path: Path | None = None,
    question_root_v1: Path = DEFAULT_QUESTION_ROOT_V1,
    question_root_v2: Path = DEFAULT_QUESTION_ROOT_V2,
    frozen_bank_v2_manifest_path: Path = DEFAULT_FROZEN_V2_MANIFEST,
    output_path: Path = DEFAULT_PLAN_V2_OUTPUT,
    manifest_path: Path | None = None,
    generated_at: str | None = None,
    correction_time: str | None = None,
    first_use_time: str | None = None,
    first_use_path: Path | None = None,
    v1_run_root: str | None = None,
    v2_run_root: str | None = None,
    rerank_cache_root: str | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_path)
    if manifest_path is None:
        manifest_path = output_path.with_name(
            output_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)
    payloads = _build_v2_payloads(
        source_plan_path=source_plan_path,
        source_manifest_path=source_manifest_path,
        question_root_v1=question_root_v1,
        question_root_v2=question_root_v2,
        frozen_bank_v2_manifest_path=frozen_bank_v2_manifest_path,
        output_path=output_path,
        manifest_path=manifest_path,
        generated_at=generated_at,
        correction_time=correction_time,
        first_use_time=first_use_time,
        first_use_path=first_use_path,
        v1_run_root=v1_run_root,
        v2_run_root=v2_run_root,
        rerank_cache_root=rerank_cache_root,
        project_root=project_root,
        source_root=source_root,
        require_local_text=require_local_text,
        verify_source=verify_source,
        source_verify_kwargs=source_verify_kwargs,
    )
    states = _write_immutable_artifacts(
        [
            (output_path, payloads["plan_payload"]),
            (manifest_path, payloads["manifest_payload"]),
        ]
    )
    return {
        "ok": True,
        "plan_id": payloads["plan_id"],
        "plan_path": str(output_path),
        "manifest_path": str(manifest_path),
        "states": states,
        "source_plan_id": payloads["source_plan"].get("plan_id"),
        "source_verification": payloads["source_verification"],
        "v2_question_set_sha256": payloads["v2_question_set_sha256"],
        "v2_val_050_file_sha256": payloads["v2_val_050_file_sha256"],
    }


def verify_validation_plan_v2(
    plan_path: Path = DEFAULT_PLAN_V2_OUTPUT,
    *,
    manifest_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    plan_path = Path(plan_path)
    project_root = Path(project_root)
    source_root = Path(source_root)
    default_paths = _default_run_paths(project_root)
    if manifest_path is None:
        manifest_path = plan_path.with_name(
            plan_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}：{detail}")

    if not plan_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结计划 v2：{plan_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结计划 v2 清单：{manifest_path}")
    manifest = read_json_object(manifest_path, "验证冻结计划 v2 清单")
    plan = read_json_object(plan_path, "验证冻结计划 v2")
    add_check(
        "plan_version",
        plan.get("plan_version") == PLAN_VERSION_V2,
        f"计划版本 {plan.get('plan_version')}",
    )
    add_check(
        "manifest_version",
        manifest.get("manifest_version") == PLAN_MANIFEST_VERSION_V2,
        f"清单版本 {manifest.get('manifest_version')}",
    )
    plan_info = manifest.get("plan") or {}
    plan_bytes = plan_path.read_bytes()
    add_check(
        "plan_bytes",
        len(plan_bytes) == plan_info.get("bytes"),
        f"清单 {plan_info.get('bytes')}，实际 {len(plan_bytes)}",
    )
    add_check(
        "plan_sha256",
        _sha256_bytes(plan_bytes) == plan_info.get("sha256"),
        "计划文件原始摘要与清单一致"
        if _sha256_bytes(plan_bytes) == plan_info.get("sha256")
        else "计划文件原始摘要与清单不一致",
    )
    computed_plan_id = canonical_sha256(
        {key: value for key, value in plan.items() if key != "plan_id"}
    )
    add_check(
        "plan_id",
        plan.get("plan_id") == computed_plan_id
        and manifest.get("plan_id") == computed_plan_id,
        f"计划 {plan.get('plan_id')}，重算 {computed_plan_id}，清单 {manifest.get('plan_id')}",
    )
    add_check(
        "plan_canonical_sha256",
        plan_info.get("canonical_sha256") == canonical_sha256(plan),
        "清单 canonical_sha256 与冻结计划规范摘要一致"
        if plan_info.get("canonical_sha256") == canonical_sha256(plan)
        else "清单 canonical_sha256 与冻结计划规范摘要不一致",
    )

    correction = plan.get("question_correction") or {}
    source_info = correction.get("source_plan") or {}
    source_path = _resolve_input(
        str(source_info.get("path") or ""), project_root
    )
    source_manifest_path = _resolve_input(
        str(source_info.get("manifest_path") or ""), project_root
    )
    add_check(
        "source_plan_exists",
        source_path.is_file() and source_manifest_path.is_file(),
        "v1 源计划与清单存在"
        if source_path.is_file() and source_manifest_path.is_file()
        else "缺少 v1 源计划或清单",
    )
    if source_path.is_file():
        add_check(
            "source_plan_sha256",
            raw_file_sha256(source_path) == source_info.get("file_sha256"),
            "v1 源计划原始摘要与 v2 引用一致"
            if raw_file_sha256(source_path) == source_info.get("file_sha256")
            else "v1 源计划原始摘要已变化",
        )
    if source_manifest_path.is_file():
        add_check(
            "source_manifest_sha256",
            raw_file_sha256(source_manifest_path)
            == source_info.get("manifest_file_sha256"),
            "v1 源清单原始摘要与 v2 引用一致"
            if raw_file_sha256(source_manifest_path)
            == source_info.get("manifest_file_sha256")
            else "v1 源清单原始摘要已变化",
        )
    banks = correction.get("question_banks") or {}
    v1_root = _resolve_input(
        str((banks.get("v1") or {}).get("root") or ""), project_root
    )
    v2_root = _resolve_input(
        str((banks.get("v2") or {}).get("root") or ""), project_root
    )
    v2_manifest = _resolve_input(
        str((banks.get("v2") or {}).get("frozen_manifest_path") or ""),
        project_root,
    )
    timeline = correction.get("trigger") or {}
    rebinding = correction.get("execution_rebinding") or {}

    if (
        source_path.is_file()
        and source_manifest_path.is_file()
        and v1_root.is_dir()
        and v2_root.is_dir()
        and v2_manifest.is_file()
    ):
        try:
            rebuilt = _build_v2_payloads(
                source_plan_path=source_path,
                source_manifest_path=source_manifest_path,
                question_root_v1=v1_root,
                question_root_v2=v2_root,
                frozen_bank_v2_manifest_path=v2_manifest,
                output_path=plan_path,
                manifest_path=manifest_path,
                generated_at=plan.get("generated_at"),
                correction_time=timeline.get("correction_recorded_at"),
                first_use_time=timeline.get("first_val_use_at"),
                first_use_path=Path(default_paths["first_use_path"]),
                v1_run_root=str(
                    rebinding.get("v1_run_root")
                    or default_paths["v1_run_root"]
                ),
                v2_run_root=str(
                    rebinding.get("v2_run_root")
                    or default_paths["v2_run_root"]
                ),
                rerank_cache_root=str(
                    rebinding.get("rerank_cache_dir")
                    or default_paths["rerank_cache_root"]
                ),
                project_root=project_root,
                source_root=source_root,
                require_local_text=require_local_text,
                verify_source=verify_source,
                source_verify_kwargs=source_verify_kwargs,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            add_check(
                "plan_rebuild",
                False,
                f"按当前输入重建失败：{error}",
            )
        else:
            rebuilt_plan = rebuilt["plan_payload"]
            rebuilt_manifest = rebuilt["manifest_payload"]
            rebuilt_plan_bytes = _json_bytes(rebuilt_plan)
            add_check(
                "plan_rebuild",
                canonical_sha256(rebuilt_plan) == canonical_sha256(plan),
                "按 v1 计划、v2 题库与批准纠错重建的 v2 计划一致"
                if canonical_sha256(rebuilt_plan) == canonical_sha256(plan)
                else "按当前输入重建的 v2 计划与冻结计划不一致",
            )
            add_check(
                "plan_bytes_rebuild",
                rebuilt_plan_bytes == plan_bytes,
                "重建计划字节与冻结计划字节一致"
                if rebuilt_plan_bytes == plan_bytes
                else "重建计划字节与冻结计划字节不一致",
            )
            add_check(
                "manifest_rebuild",
                canonical_sha256(rebuilt_manifest)
                == canonical_sha256(manifest),
                "重建清单与冻结清单一致"
                if canonical_sha256(rebuilt_manifest)
                == canonical_sha256(manifest)
                else "重建清单与冻结清单不一致",
            )
    else:
        add_check(
            "plan_rebuild",
            False,
            "缺少 v1/v2 题库或纠错输入，无法重建",
        )

    derived = manifest.get("derived_from_plan") or {}
    add_check(
        "manifest_derived_from_v1",
        derived.get("plan_id") == SOURCE_PLAN_ID
        and derived.get("file_sha256")
        == (source_info.get("file_sha256") if source_info else None),
        "清单记录从已冻结 v1 计划派生",
    )
    return {
        "ok": not errors,
        "plan_path": str(plan_path),
        "manifest_path": str(manifest_path),
        "plan_id": plan.get("plan_id"),
        "checks": checks,
        "failed_checks": [item for item in checks if not item["ok"]],
        "errors": errors,
    }


def format_build_v2_result(result: Mapping[str, Any]) -> str:
    lines = [
        "T13 验证冻结计划 v2：已生成/核对",
        f"计划 ID：{result.get('plan_id')}",
        f"源 v1 计划 ID：{result.get('source_plan_id')}",
        f"计划：{display_path(Path(str(result['plan_path'])))}",
        f"清单：{display_path(Path(str(result['manifest_path'])))}",
        f"v2 val 冻结摘要：{result.get('v2_question_set_sha256')}",
        f"v2 VAL-050 文件摘要：{result.get('v2_val_050_file_sha256')}",
        "文件状态："
        + "，".join(
            f"{path}={state}"
            for path, state in (result.get("states") or {}).items()
        ),
    ]
    return "\n".join(lines)


def format_verify_v2_result(result: Mapping[str, Any]) -> str:
    lines = [
        f"T13 验证冻结计划 v2 校验：{'通过' if result.get('ok') else '失败'}",
        f"计划：{result.get('plan_path')}",
        f"清单：{result.get('manifest_path')}",
        f"计划 ID：{result.get('plan_id')}",
    ]
    for check in result.get("checks") or []:
        mark = "通过" if check.get("ok") else "失败"
        lines.append(f"[{mark}] {check.get('name')}：{check.get('detail')}")
    return "\n".join(lines)

def _question_file_sha256(question_root: Path, question_id: str) -> str:
    return raw_file_sha256(Path(question_root) / "val" / f"{question_id}.json")


def _ordered_plan_body_v3(
    source_plan_v2: Mapping[str, Any],
    *,
    generated_at: str,
    question_revision: Mapping[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key, value in source_plan_v2.items():
        if key in {"plan_id", "question_correction"}:
            continue
        if key == "plan_version":
            body[key] = PLAN_VERSION_V3
            continue
        if key == "generated_at":
            body[key] = generated_at
            continue
        body[key] = copy.deepcopy(value)
        if key == "status":
            body[key] = "frozen_question_revision_v3_not_run"
            body["question_revision"] = copy.deepcopy(
                dict(question_revision)
            )
    if "question_revision" not in body:
        body["question_revision"] = copy.deepcopy(dict(question_revision))
    return body


def _v3_revision_metadata(
    *,
    source_plan_v2_path: Path,
    source_manifest_v2_path: Path,
    source_plan_v2: Mapping[str, Any],
    source_manifest_v2: Mapping[str, Any],
    v1_plan_path: Path,
    v1_plan: Mapping[str, Any],
    question_root_v1: Path,
    question_root_v2: Path,
    question_root_v3: Path,
    v1_questions: Mapping[str, Mapping[str, Any]],
    v2_questions: Mapping[str, Mapping[str, Any]],
    v3_questions: Mapping[str, Mapping[str, Any]],
    v1_frozen_sha256: str,
    v2_frozen_sha256: str,
    v3_frozen_sha256: str,
    v2_frozen_manifest_path: Path,
    v2_frozen_path: Path,
    v3_frozen_manifest_path: Path,
    v3_frozen_path: Path,
    question_diff: Mapping[str, Any],
    first_use_time: str,
    revision_time: str,
    v1_run_root: str,
    v2_run_root: str,
    v3_run_root: str,
    rerank_cache_root: str,
    project_root: Path,
) -> dict[str, Any]:
    question_dir = _artifact_path(question_root_v3 / "val", project_root)
    commands = _rebind_commands(
        question_dir=question_dir,
        run_root=v3_run_root,
        cache_root=rerank_cache_root,
    )
    prior = source_plan_v2.get("question_correction") or {}
    prior_source = prior.get("source_plan") or {}
    prior_change = prior.get("question_change") or {}
    unchanged_choices = copy.deepcopy(
        prior.get("unchanged_experiment_choices") or {}
    )
    v1_manifest_path = _resolve_input(
        str(prior_source.get("manifest_path") or ""), project_root
    )
    derivation_chain = [
        {
            "step": 1,
            "plan_version": SOURCE_PLAN_VERSION,
            "path": _artifact_path(v1_plan_path, project_root),
            "plan_id": v1_plan.get("plan_id"),
            "file_sha256": raw_file_sha256(v1_plan_path),
            "manifest_path": _artifact_path(
                v1_manifest_path, project_root
            ),
            "manifest_file_sha256": (
                raw_file_sha256(v1_manifest_path)
                if v1_manifest_path.is_file()
                else prior_source.get("manifest_file_sha256")
            ),
            "status": "frozen_not_run_blocked_at_label_coverage",
            "note": (
                "初始冻结；首轮覆盖门因 VAL-050 冻结 F1 的字面事实错误阻断。"
            ),
        },
        {
            "step": 2,
            "plan_version": SOURCE_PLAN_V2_VERSION,
            "path": _artifact_path(source_plan_v2_path, project_root),
            "plan_id": source_plan_v2.get("plan_id"),
            "file_sha256": raw_file_sha256(source_plan_v2_path),
            "manifest_path": _artifact_path(
                source_manifest_v2_path, project_root
            ),
            "manifest_file_sha256": raw_file_sha256(
                source_manifest_v2_path
            ),
            "correction_id": prior.get("correction_id"),
            "status": "runs_completed_but_not_final",
            "note": (
                "按原文把 VAL-050 的 Ratio 改为 Rationality，并完成 v2 重绑运行；"
                "v2 候选池未作为最终标注池，v3 全部复跑并取代。"
            ),
        },
        {
            "step": 3,
            "plan_version": PLAN_VERSION_V3,
            "status": "this_plan",
            "note": (
                "VAL-029 由单一粗粒度要点拆为 F1/F2/F3，按已批准原块与相邻块"
                "映射重绑全部 240 计分组合与 60 支持输出。"
            ),
        },
    ]
    return {
        "schema_version": 1,
        "revision_id": REVISION_V3_ID,
        "reason": (
            "v1/v2 候选池核对确认：VAL-029 原先拟补的相邻块 "
            "l1561-1572 已在候选池中且为 reviewed_no_support，旧裁决"
            "针对的是另一块；不能重开同一旧块改结论。于是保留题号、题干、"
            "独立查询与全部实验条件，把原单一粗粒度 F1 按原文三段拆为 "
            "F1 计算成本与延迟、F2 截断与信息丢失、F3 偏差与不稳健性，"
            "并按原块与相邻块可见正文分别映射；同时保留 v2 的 VAL-050 "
            "Rationality 纠错。该修订不基于任何配置成绩或排序调参。"
        ),
        "trigger": {
            "type": (
                "val_candidate_pool_source_check_and_prior_fact_correction"
            ),
            "v1_blocked_freeze_id": V1_BLOCKED_FREEZE_ID,
            "v1_blocked_at": V1_BLOCKED_AT,
            "v1_blocked_reason": "VAL-050 uncovered required facet F1",
            "v2_plan_id": source_plan_v2.get("plan_id"),
            "v2_runs_completed_but_superseded": True,
            "v2_val029_existing_candidate_check": (
                "VAL-029 相邻块 l1561-1572 已在 v1/v2 候选池，"
                "reviewed_no_support；旧裁决针对另一块 l1552-1563，"
                "本次不重开旧块改结论。"
            ),
            "first_val_use_at": first_use_time,
            "revision_recorded_at": revision_time,
            "score_based_tuning": False,
            "validation_scores_used_for_revision": False,
        },
        "source_plan": {
            "path": _artifact_path(source_plan_v2_path, project_root),
            "plan_id": source_plan_v2.get("plan_id"),
            "file_sha256": raw_file_sha256(source_plan_v2_path),
            "manifest_path": _artifact_path(
                source_manifest_v2_path, project_root
            ),
            "manifest_file_sha256": raw_file_sha256(
                source_manifest_v2_path
            ),
        },
        "derivation_chain": derivation_chain,
        "question_banks": {
            "v1": {
                "root": _artifact_path(question_root_v1, project_root),
                "question_count": len(v1_questions),
                "question_set_sha256": v1_frozen_sha256,
                "val_029_file_sha256": _question_file_sha256(
                    question_root_v1, REVISION_V3_QUESTION_ID
                ),
                "val_050_file_sha256": _question_file_sha256(
                    question_root_v1, CORRECTION_QUESTION_ID
                ),
                "frozen_val_sha256": v1_frozen_sha256,
            },
            "v2": {
                "root": _artifact_path(question_root_v2, project_root),
                "question_count": len(v2_questions),
                "question_set_sha256": v2_frozen_sha256,
                "val_029_file_sha256": _question_file_sha256(
                    question_root_v2, REVISION_V3_QUESTION_ID
                ),
                "val_050_file_sha256": _question_file_sha256(
                    question_root_v2, CORRECTION_QUESTION_ID
                ),
                "frozen_val_path": _artifact_path(
                    v2_frozen_path, project_root
                ),
                "frozen_val_sha256": v2_frozen_sha256,
                "frozen_manifest_path": _artifact_path(
                    v2_frozen_manifest_path, project_root
                ),
            },
            "v3": {
                "root": _artifact_path(question_root_v3, project_root),
                "question_count": len(v3_questions),
                "question_set_sha256": v3_frozen_sha256,
                "val_029_file_sha256": _question_file_sha256(
                    question_root_v3, REVISION_V3_QUESTION_ID
                ),
                "val_050_file_sha256": _question_file_sha256(
                    question_root_v3, CORRECTION_QUESTION_ID
                ),
                "frozen_val_path": _artifact_path(
                    v3_frozen_path, project_root
                ),
                "frozen_val_sha256": v3_frozen_sha256,
                "frozen_manifest_path": _artifact_path(
                    v3_frozen_manifest_path, project_root
                ),
            },
        },
        "question_change": {
            **dict(question_diff),
            "changed_question_ids_vs_v1": [
                REVISION_V3_QUESTION_ID,
                CORRECTION_QUESTION_ID,
            ],
            "other_questions_identical_vs_v2": True,
            "val_050_prior_correction": {
                "correction_id": prior.get("correction_id"),
                "version": copy.deepcopy(prior_change.get("version")),
                "fields_changed": copy.deepcopy(
                    prior_change.get("fields_changed")
                ),
                "preserved_in_v3": True,
                "f1": copy.deepcopy(prior_change.get("f1")),
            },
            "source_quote": {
                "paper_id": "memorysurvey",
                "source_path": (
                    "reference/corpus/papers/text/memorysurvey.txt"
                ),
                "start_line": 1555,
                "end_line": 1566,
                "note": (
                    "原文先列计算成本与推理延迟，再列记忆长度超过预训练序列"
                    "上限导致截断和信息丢失，最后列推理偏差与不稳健性。"
                ),
            },
        },
        "unchanged_experiment_choices": unchanged_choices,
        "execution_rebinding": {
            "reason": (
                "VAL-029 的 question_version、要点、证据映射和 v3 题库冻结"
                "摘要已变化；按运行身份规则重新绑定并复跑全部 60×4 "
                "计分配置与 P1-D 来源运行。"
            ),
            "question_root": _artifact_path(
                question_root_v3, project_root
            ),
            "question_dir": question_dir,
            "v1_run_root": v1_run_root,
            "v2_run_root": v2_run_root,
            "v3_run_root": v3_run_root,
            "rewrite_dir": f"{v3_run_root}/rewrites",
            "retrieval_dir": f"{v3_run_root}/retrieval",
            "rerank_dir": f"{v3_run_root}/rerank",
            "rerank_cache_dir": rerank_cache_root,
            "rerank_cache_condition": (
                "复用 v1 相同查询-候选对的冻结缓存；v3 的 60 题独立查询文本"
                "与检索/重排参数均未变，按实际命中的 warm_hit 记录，不把"
                "缓存延迟写成冷填充。"
            ),
            "rerun_configs": [
                "P1-B",
                "P1-DR",
                "P2-H",
                "P2-HR",
                "P1-D",
            ],
            "commands": {**commands},
            "retained_run_roots": [v1_run_root, v2_run_root],
            "supersession_marker": (
                f"{v2_run_root}/superseded-by-validation-v3.json"
            ),
            "previous_supersession_marker": (
                f"{v1_run_root}/superseded-by-validation-v2.json"
            ),
        },
    }


def _build_v3_payloads(
    *,
    source_plan_v2_path: Path = DEFAULT_SOURCE_PLAN_V2,
    source_manifest_v2_path: Path | None = None,
    question_root_v1: Path = DEFAULT_QUESTION_ROOT_V1,
    question_root_v2: Path = DEFAULT_QUESTION_ROOT_V2,
    question_root_v3: Path = DEFAULT_QUESTION_ROOT_V3,
    frozen_bank_v2_manifest_path: Path = DEFAULT_FROZEN_V2_MANIFEST,
    frozen_bank_v3_manifest_path: Path = DEFAULT_FROZEN_V3_MANIFEST,
    output_path: Path = DEFAULT_PLAN_V3_OUTPUT,
    manifest_path: Path | None = None,
    generated_at: str | None = None,
    revision_time: str | None = None,
    first_use_time: str | None = None,
    first_use_path: Path | None = None,
    v1_run_root: str | None = None,
    v2_run_root: str | None = None,
    v3_run_root: str | None = None,
    rerank_cache_root: str | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    source_root = Path(source_root)
    defaults = _default_run_paths(project_root)
    first_use_path = (
        Path(first_use_path)
        if first_use_path is not None
        else Path(defaults["first_use_path"])
    )
    v1_run_root = (
        str(v1_run_root)
        if v1_run_root is not None
        else str(defaults["v1_run_root"])
    )
    v2_run_root = (
        str(v2_run_root)
        if v2_run_root is not None
        else str(defaults["v2_run_root"])
    )
    v3_run_root = (
        str(v3_run_root)
        if v3_run_root is not None
        else str(defaults["v3_run_root"])
    )
    rerank_cache_root = (
        str(rerank_cache_root)
        if rerank_cache_root is not None
        else str(defaults["rerank_cache_root"])
    )
    source_plan_v2_path = Path(source_plan_v2_path)
    if source_manifest_v2_path is None:
        source_manifest_v2_path = source_plan_v2_path.with_name(
            source_plan_v2_path.stem + ".manifest.json"
        )
    source_manifest_v2_path = Path(source_manifest_v2_path)
    output_path = Path(output_path)
    if manifest_path is None:
        manifest_path = output_path.with_name(
            output_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)

    if verify_source:
        kwargs = dict(source_verify_kwargs or {})
        kwargs.setdefault("source_root", source_root)
        kwargs.setdefault("require_local_text", require_local_text)
        source_verification = verify_validation_plan_v2(
            source_plan_v2_path,
            manifest_path=source_manifest_v2_path,
            project_root=project_root,
            source_root=source_root,
            require_local_text=require_local_text,
            verify_source=True,
            source_verify_kwargs=kwargs,
        )
        if not source_verification.get("ok"):
            raise ValueError(
                "v2 验证计划校验失败，不能生成 v3："
                + "；".join(source_verification.get("errors") or [])
            )
    else:
        source_verification = {"ok": True, "skipped": True}

    source_plan_v2 = read_json_object(
        source_plan_v2_path, "v2 验证冻结计划"
    )
    if source_plan_v2.get("plan_version") != SOURCE_PLAN_V2_VERSION:
        raise ValueError("源计划不是 validation-plan-v2")
    if source_plan_v2.get("plan_id") != SOURCE_PLAN_V2_ID:
        raise ValueError("源计划 ID 与已冻结的 validation-plan-v2 不一致")
    source_manifest_v2 = read_json_object(
        source_manifest_v2_path, "v2 验证冻结清单"
    )
    if source_manifest_v2.get("plan_id") != source_plan_v2.get("plan_id"):
        raise ValueError("v2 源计划清单与计划 ID 不一致")

    v1_questions = _load_split_question_map(question_root_v1, "val")
    v2_questions = _load_split_question_map(question_root_v2, "val")
    v3_questions = _load_split_question_map(question_root_v3, "val")
    validate_question_correction(v1_questions, v2_questions)
    question_diff = validate_question_revision_v3(
        v2_questions, v3_questions
    )
    v1_to_v3_changed = sorted(
        qid
        for qid in v1_questions
        if canonical_sha256(v1_questions[qid])
        != canonical_sha256(v3_questions[qid])
    )
    if v1_to_v3_changed != [
        REVISION_V3_QUESTION_ID,
        CORRECTION_QUESTION_ID,
    ]:
        raise ValueError(
            "v1→v3 只应改变 VAL-029 与 VAL-050，实际："
            + str(v1_to_v3_changed)
        )

    prior = source_plan_v2.get("question_correction") or {}
    prior_source = prior.get("source_plan") or {}
    v1_plan_path = _resolve_input(
        str(prior_source.get("path") or ""), project_root
    )
    v1_manifest_path = _resolve_input(
        str(prior_source.get("manifest_path") or ""), project_root
    )
    if not v1_plan_path.is_file():
        raise FileNotFoundError(f"缺少 v1 源计划：{v1_plan_path}")
    if not v1_manifest_path.is_file():
        raise FileNotFoundError(f"缺少 v1 源计划清单：{v1_manifest_path}")
    if raw_file_sha256(v1_plan_path) != prior_source.get("file_sha256"):
        raise ValueError("v1 源计划文件摘要与 v2 引用不一致")
    if (
        raw_file_sha256(v1_manifest_path)
        != prior_source.get("manifest_file_sha256")
    ):
        raise ValueError("v1 源计划清单摘要与 v2 引用不一致")
    v1_plan = read_json_object(v1_plan_path, "v1 验证冻结计划")
    if v1_plan.get("plan_id") != prior_source.get("plan_id"):
        raise ValueError("v1 源计划 ID 与 v2 引用不一致")
    if v1_plan.get("t13_experiment_card") != source_plan_v2.get(
        "t13_experiment_card"
    ):
        raise ValueError("v2 未逐字保留 v1 的 T13 实验卡")

    v1_frozen_sha = question_bank_frozen_sha256(v1_questions)
    v1_plan_val_sha = (
        (v1_plan.get("t13_experiment_card") or {})
        .get("val_read_guard", {})
        .get("val_frozen_sha256")
    )
    if v1_frozen_sha != v1_plan_val_sha:
        raise ValueError(
            "v1 val 题库规范冻结摘要与 validation-plan-v1 不一致"
        )
    prior_banks = prior.get("question_banks") or {}
    prior_v1_bank = prior_banks.get("v1") or {}
    prior_v2_bank = prior_banks.get("v2") or {}
    if prior_v1_bank.get("question_set_sha256") != v1_frozen_sha:
        raise ValueError("v1 题库摘要与 v2 计划记录不一致")

    frozen_v2 = _verify_frozen_bank(
        frozen_bank_v2_manifest_path,
        v2_questions,
        project_root,
        expected_bank_version="retrieval-bank-v2",
    )
    v2_frozen_sha = frozen_v2["manifest"]["frozen_sha256"]
    if prior_v2_bank.get("question_set_sha256") != v2_frozen_sha:
        raise ValueError("v2 题库冻结摘要与 validation-plan-v2 不一致")
    prior_v2_manifest_path = _resolve_input(
        str(prior_v2_bank.get("frozen_manifest_path") or ""),
        project_root,
    )
    if (
        prior_v2_manifest_path.is_file()
        and prior_v2_manifest_path.resolve()
        != Path(frozen_bank_v2_manifest_path).resolve()
    ):
        raise ValueError("v2 题库冻结清单路径与 validation-plan-v2 不一致")

    frozen_v3 = _verify_frozen_bank(
        frozen_bank_v3_manifest_path,
        v3_questions,
        project_root,
        expected_bank_version="retrieval-bank-v3",
    )
    v3_frozen_sha = frozen_v3["manifest"]["frozen_sha256"]

    resolved_generated_at = (
        generated_at or datetime.now(timezone.utc).isoformat()
    )
    resolved_revision_time = revision_time or resolved_generated_at
    if first_use_time is not None:
        resolved_first_use = first_use_time
    elif (prior.get("trigger") or {}).get("first_val_use_at"):
        resolved_first_use = str(prior["trigger"]["first_val_use_at"])
    elif Path(first_use_path).is_file():
        resolved_first_use = Path(first_use_path).read_text(
            encoding="utf-8"
        ).strip()
    else:
        raise FileNotFoundError(
            f"缺少首次使用时间记录：{first_use_path}"
        )
    if not resolved_first_use:
        raise ValueError("首次使用时间不能为空")

    question_revision = _v3_revision_metadata(
        source_plan_v2_path=source_plan_v2_path,
        source_manifest_v2_path=source_manifest_v2_path,
        source_plan_v2=source_plan_v2,
        source_manifest_v2=source_manifest_v2,
        v1_plan_path=v1_plan_path,
        v1_plan=v1_plan,
        question_root_v1=question_root_v1,
        question_root_v2=question_root_v2,
        question_root_v3=question_root_v3,
        v1_questions=v1_questions,
        v2_questions=v2_questions,
        v3_questions=v3_questions,
        v1_frozen_sha256=v1_frozen_sha,
        v2_frozen_sha256=v2_frozen_sha,
        v3_frozen_sha256=v3_frozen_sha,
        v2_frozen_manifest_path=frozen_bank_v2_manifest_path,
        v2_frozen_path=frozen_v2["frozen_path"],
        v3_frozen_manifest_path=frozen_bank_v3_manifest_path,
        v3_frozen_path=frozen_v3["frozen_path"],
        question_diff=question_diff,
        first_use_time=resolved_first_use,
        revision_time=resolved_revision_time,
        v1_run_root=v1_run_root,
        v2_run_root=v2_run_root,
        v3_run_root=v3_run_root,
        rerank_cache_root=rerank_cache_root,
        project_root=project_root,
    )

    body = _ordered_plan_body_v3(
        source_plan_v2,
        generated_at=resolved_generated_at,
        question_revision=question_revision,
    )
    plan_id = canonical_sha256(body)
    plan_payload: dict[str, Any] = {}
    for key, value in body.items():
        if key == "plan_version":
            plan_payload[key] = value
            plan_payload["plan_id"] = plan_id
        else:
            plan_payload[key] = value

    plan_bytes = _json_bytes(plan_payload)
    manifest_payload = {
        "schema_version": 1,
        "manifest_version": PLAN_MANIFEST_VERSION_V3,
        "plan_id": plan_id,
        "generated_at": resolved_generated_at,
        "plan": {
            "path": _artifact_path(output_path, project_root),
            "bytes": len(plan_bytes),
            "sha256": _sha256_bytes(plan_bytes),
            "canonical_sha256": canonical_sha256(plan_payload),
        },
        "selection_analysis": copy.deepcopy(
            source_manifest_v2.get("selection_analysis") or {}
        ),
        "derived_from_plan": {
            "path": _artifact_path(source_plan_v2_path, project_root),
            "plan_id": source_plan_v2.get("plan_id"),
            "file_sha256": raw_file_sha256(source_plan_v2_path),
            "manifest_path": _artifact_path(
                source_manifest_v2_path, project_root
            ),
            "manifest_file_sha256": raw_file_sha256(
                source_manifest_v2_path
            ),
        },
        "derivation_chain": copy.deepcopy(question_revision["derivation_chain"]),
        "question_revision": {
            "revision_id": REVISION_V3_ID,
            "question_id": REVISION_V3_QUESTION_ID,
            "v2_question_set_sha256": v2_frozen_sha,
            "v3_question_set_sha256": v3_frozen_sha,
            "v3_val_029_file_sha256": question_revision[
                "question_banks"
            ]["v3"]["val_029_file_sha256"],
            "v3_val_050_file_sha256": question_revision[
                "question_banks"
            ]["v3"]["val_050_file_sha256"],
        },
    }
    return {
        "source_plan": source_plan_v2,
        "source_manifest": source_manifest_v2,
        "plan_payload": plan_payload,
        "manifest_payload": manifest_payload,
        "plan_id": plan_id,
        "plan_bytes": plan_bytes,
        "source_verification": source_verification,
        "v2_question_set_sha256": v2_frozen_sha,
        "v3_question_set_sha256": v3_frozen_sha,
        "v3_val_029_file_sha256": question_revision["question_banks"][
            "v3"
        ]["val_029_file_sha256"],
        "v3_val_050_file_sha256": question_revision["question_banks"][
            "v3"
        ]["val_050_file_sha256"],
    }


def build_validation_plan_v3(
    *,
    source_plan_path: Path = DEFAULT_SOURCE_PLAN_V2,
    source_manifest_path: Path | None = None,
    question_root_v1: Path = DEFAULT_QUESTION_ROOT_V1,
    question_root_v2: Path = DEFAULT_QUESTION_ROOT_V2,
    question_root_v3: Path = DEFAULT_QUESTION_ROOT_V3,
    frozen_bank_v2_manifest_path: Path = DEFAULT_FROZEN_V2_MANIFEST,
    frozen_bank_v3_manifest_path: Path = DEFAULT_FROZEN_V3_MANIFEST,
    output_path: Path = DEFAULT_PLAN_V3_OUTPUT,
    manifest_path: Path | None = None,
    generated_at: str | None = None,
    revision_time: str | None = None,
    first_use_time: str | None = None,
    first_use_path: Path | None = None,
    v1_run_root: str | None = None,
    v2_run_root: str | None = None,
    v3_run_root: str | None = None,
    rerank_cache_root: str | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_path)
    if manifest_path is None:
        manifest_path = output_path.with_name(
            output_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)
    payloads = _build_v3_payloads(
        source_plan_v2_path=source_plan_path,
        source_manifest_v2_path=source_manifest_path,
        question_root_v1=question_root_v1,
        question_root_v2=question_root_v2,
        question_root_v3=question_root_v3,
        frozen_bank_v2_manifest_path=frozen_bank_v2_manifest_path,
        frozen_bank_v3_manifest_path=frozen_bank_v3_manifest_path,
        output_path=output_path,
        manifest_path=manifest_path,
        generated_at=generated_at,
        revision_time=revision_time,
        first_use_time=first_use_time,
        first_use_path=first_use_path,
        v1_run_root=v1_run_root,
        v2_run_root=v2_run_root,
        v3_run_root=v3_run_root,
        rerank_cache_root=rerank_cache_root,
        project_root=project_root,
        source_root=source_root,
        require_local_text=require_local_text,
        verify_source=verify_source,
        source_verify_kwargs=source_verify_kwargs,
    )
    states = _write_immutable_artifacts(
        [
            (output_path, payloads["plan_payload"]),
            (manifest_path, payloads["manifest_payload"]),
        ],
        label="v3",
    )
    return {
        "ok": True,
        "plan_id": payloads["plan_id"],
        "plan_path": str(output_path),
        "manifest_path": str(manifest_path),
        "states": states,
        "source_plan_id": payloads["source_plan"].get("plan_id"),
        "source_verification": payloads["source_verification"],
        "v2_question_set_sha256": payloads["v2_question_set_sha256"],
        "v3_question_set_sha256": payloads["v3_question_set_sha256"],
        "v3_val_029_file_sha256": payloads[
            "v3_val_029_file_sha256"
        ],
        "v3_val_050_file_sha256": payloads[
            "v3_val_050_file_sha256"
        ],
    }


def verify_validation_plan_v3(
    plan_path: Path = DEFAULT_PLAN_V3_OUTPUT,
    *,
    manifest_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
    verify_source: bool = True,
    source_verify_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    plan_path = Path(plan_path)
    project_root = Path(project_root)
    source_root = Path(source_root)
    default_paths = _default_run_paths(project_root)
    if manifest_path is None:
        manifest_path = plan_path.with_name(
            plan_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}：{detail}")

    if not plan_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结计划 v3：{plan_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结计划 v3 清单：{manifest_path}")
    manifest = read_json_object(manifest_path, "验证冻结计划 v3 清单")
    plan = read_json_object(plan_path, "验证冻结计划 v3")
    add_check(
        "plan_version",
        plan.get("plan_version") == PLAN_VERSION_V3,
        f"计划版本 {plan.get('plan_version')}",
    )
    add_check(
        "manifest_version",
        manifest.get("manifest_version") == PLAN_MANIFEST_VERSION_V3,
        f"清单版本 {manifest.get('manifest_version')}",
    )
    plan_info = manifest.get("plan") or {}
    plan_bytes = plan_path.read_bytes()
    add_check(
        "plan_bytes",
        len(plan_bytes) == plan_info.get("bytes"),
        f"清单 {plan_info.get('bytes')}，实际 {len(plan_bytes)}",
    )
    add_check(
        "plan_sha256",
        _sha256_bytes(plan_bytes) == plan_info.get("sha256"),
        "计划文件原始摘要与清单一致"
        if _sha256_bytes(plan_bytes) == plan_info.get("sha256")
        else "计划文件原始摘要与清单不一致",
    )
    computed_plan_id = canonical_sha256(
        {key: value for key, value in plan.items() if key != "plan_id"}
    )
    add_check(
        "plan_id",
        plan.get("plan_id") == computed_plan_id
        and manifest.get("plan_id") == computed_plan_id,
        f"计划 {plan.get('plan_id')}，重算 {computed_plan_id}，清单 {manifest.get('plan_id')}",
    )
    add_check(
        "plan_canonical_sha256",
        plan_info.get("canonical_sha256") == canonical_sha256(plan),
        "清单 canonical_sha256 与冻结计划规范摘要一致"
        if plan_info.get("canonical_sha256") == canonical_sha256(plan)
        else "清单 canonical_sha256 与冻结计划规范摘要不一致",
    )

    revision = plan.get("question_revision") or {}
    source_info = revision.get("source_plan") or {}
    source_path = _resolve_input(
        str(source_info.get("path") or ""), project_root
    )
    source_manifest_path = _resolve_input(
        str(source_info.get("manifest_path") or ""), project_root
    )
    add_check(
        "source_plan_exists",
        source_path.is_file() and source_manifest_path.is_file(),
        "v2 源计划与清单存在"
        if source_path.is_file() and source_manifest_path.is_file()
        else "缺少 v2 源计划或清单",
    )
    if source_path.is_file():
        add_check(
            "source_plan_sha256",
            raw_file_sha256(source_path) == source_info.get("file_sha256"),
            "v2 源计划原始摘要与 v3 引用一致"
            if raw_file_sha256(source_path) == source_info.get("file_sha256")
            else "v2 源计划原始摘要已变化",
        )
    if source_manifest_path.is_file():
        add_check(
            "source_manifest_sha256",
            raw_file_sha256(source_manifest_path)
            == source_info.get("manifest_file_sha256"),
            "v2 源清单原始摘要与 v3 引用一致"
            if raw_file_sha256(source_manifest_path)
            == source_info.get("manifest_file_sha256")
            else "v2 源清单原始摘要已变化",
        )
    banks = revision.get("question_banks") or {}
    v1_root = _resolve_input(
        str((banks.get("v1") or {}).get("root") or ""), project_root
    )
    v2_root = _resolve_input(
        str((banks.get("v2") or {}).get("root") or ""), project_root
    )
    v3_root = _resolve_input(
        str((banks.get("v3") or {}).get("root") or ""), project_root
    )
    v2_manifest = _resolve_input(
        str((banks.get("v2") or {}).get("frozen_manifest_path") or ""),
        project_root,
    )
    v3_manifest = _resolve_input(
        str((banks.get("v3") or {}).get("frozen_manifest_path") or ""),
        project_root,
    )
    timeline = revision.get("trigger") or {}
    rebinding = revision.get("execution_rebinding") or {}

    if (
        source_path.is_file()
        and source_manifest_path.is_file()
        and v1_root.is_dir()
        and v2_root.is_dir()
        and v3_root.is_dir()
        and v2_manifest.is_file()
        and v3_manifest.is_file()
    ):
        try:
            rebuilt = _build_v3_payloads(
                source_plan_v2_path=source_path,
                source_manifest_v2_path=source_manifest_path,
                question_root_v1=v1_root,
                question_root_v2=v2_root,
                question_root_v3=v3_root,
                frozen_bank_v2_manifest_path=v2_manifest,
                frozen_bank_v3_manifest_path=v3_manifest,
                output_path=plan_path,
                manifest_path=manifest_path,
                generated_at=plan.get("generated_at"),
                revision_time=timeline.get("revision_recorded_at"),
                first_use_time=timeline.get("first_val_use_at"),
                first_use_path=Path(default_paths["first_use_path"]),
                v1_run_root=str(
                    rebinding.get("v1_run_root")
                    or default_paths["v1_run_root"]
                ),
                v2_run_root=str(
                    rebinding.get("v2_run_root")
                    or default_paths["v2_run_root"]
                ),
                v3_run_root=str(
                    rebinding.get("v3_run_root")
                    or default_paths["v3_run_root"]
                ),
                rerank_cache_root=str(
                    rebinding.get("rerank_cache_dir")
                    or default_paths["rerank_cache_root"]
                ),
                project_root=project_root,
                source_root=source_root,
                require_local_text=require_local_text,
                verify_source=verify_source,
                source_verify_kwargs=source_verify_kwargs,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            add_check(
                "plan_rebuild",
                False,
                f"按当前输入重建失败：{error}",
            )
        else:
            rebuilt_plan = rebuilt["plan_payload"]
            rebuilt_manifest = rebuilt["manifest_payload"]
            rebuilt_plan_bytes = _json_bytes(rebuilt_plan)
            add_check(
                "plan_rebuild",
                canonical_sha256(rebuilt_plan) == canonical_sha256(plan),
                "按 v2 计划、v3 题库与批准拆分重建的 v3 计划一致"
                if canonical_sha256(rebuilt_plan)
                == canonical_sha256(plan)
                else "按当前输入重建的 v3 计划与冻结计划不一致",
            )
            add_check(
                "plan_bytes_rebuild",
                rebuilt_plan_bytes == plan_bytes,
                "重建计划字节与冻结计划字节一致"
                if rebuilt_plan_bytes == plan_bytes
                else "重建计划字节与冻结计划字节不一致",
            )
            add_check(
                "manifest_rebuild",
                canonical_sha256(rebuilt_manifest)
                == canonical_sha256(manifest),
                "重建清单与冻结清单一致"
                if canonical_sha256(rebuilt_manifest)
                == canonical_sha256(manifest)
                else "重建清单与冻结清单不一致",
            )
    else:
        add_check(
            "plan_rebuild",
            False,
            "缺少 v1/v2/v3 题库、冻结清单或 v2 源计划，无法重建",
        )

    derived = manifest.get("derived_from_plan") or {}
    add_check(
        "manifest_derived_from_v2",
        derived.get("plan_id") == SOURCE_PLAN_V2_ID
        and derived.get("file_sha256")
        == (source_info.get("file_sha256") if source_info else None),
        "清单记录从已冻结 v2 计划派生",
    )
    chain = revision.get("derivation_chain") or []
    add_check(
        "derivation_chain",
        len(chain) == 3
        and chain[0].get("plan_id") == SOURCE_PLAN_ID
        and chain[1].get("plan_id") == SOURCE_PLAN_V2_ID,
        "派生链记录 v1 阻断、v2 VAL-050 纠错与 v3 本次修订",
    )
    return {
        "ok": not errors,
        "plan_path": str(plan_path),
        "manifest_path": str(manifest_path),
        "plan_id": plan.get("plan_id"),
        "checks": checks,
        "failed_checks": [item for item in checks if not item["ok"]],
        "errors": errors,
    }


def format_build_v3_result(result: Mapping[str, Any]) -> str:
    lines = [
        "T13 验证冻结计划 v3：已生成/核对",
        f"计划 ID：{result.get('plan_id')}",
        f"源 v2 计划 ID：{result.get('source_plan_id')}",
        f"计划：{display_path(Path(str(result['plan_path'])))}",
        f"清单：{display_path(Path(str(result['manifest_path'])))}",
        f"v2 val 冻结摘要：{result.get('v2_question_set_sha256')}",
        f"v3 val 冻结摘要：{result.get('v3_question_set_sha256')}",
        f"v3 VAL-029 文件摘要：{result.get('v3_val_029_file_sha256')}",
        f"v3 VAL-050 文件摘要：{result.get('v3_val_050_file_sha256')}",
        "文件状态："
        + "，".join(
            f"{path}={state}"
            for path, state in (result.get("states") or {}).items()
        ),
    ]
    return "\n".join(lines)


def format_verify_v3_result(result: Mapping[str, Any]) -> str:
    lines = [
        f"T13 验证冻结计划 v3 校验：{'通过' if result.get('ok') else '失败'}",
        f"计划：{result.get('plan_path')}",
        f"清单：{result.get('manifest_path')}",
        f"计划 ID：{result.get('plan_id')}",
    ]
    for check in result.get("checks") or []:
        mark = "通过" if check.get("ok") else "失败"
        lines.append(f"[{mark}] {check.get('name')}：{check.get('detail')}")
    return "\n".join(lines)
