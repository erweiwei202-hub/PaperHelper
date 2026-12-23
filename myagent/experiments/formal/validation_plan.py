"""T12 检索选型分析与 T13 独立验证冻结计划。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.corpus import PROJECT_ROOT, display_path
from myagent.formal_analysis import build_formal_analysis, first_complete_rank
from myagent.formal_evidence import load_formal_manifest, verify_formal_evidence
from myagent.review_common import (
    canonical_sha256,
    normalized_file_bytes,
    normalized_file_sha256,
    raw_file_sha256,
    read_json_object,
    read_jsonl_objects,
)


SCHEMA_VERSION = 1
PLAN_VERSION = "validation-plan-v1"
PLAN_MANIFEST_VERSION = "validation-plan-manifest-v1"
SELECTION_ANALYSIS_VERSION = "t12-selection-analysis-v1"

EXPECTED_REPORT_ID = (
    "bdc8768dc6657e57f5dc6f511abf006"
    "bdba0311f8c27831cb7b933d3a61f8bd2"
)
EXPECTED_FREEZE_ID = (
    "943b7fe189b79d4d7ca47b86992a29c9"
    "df6673c0982727a624fe7bde0f72b810"
)
EXPECTED_BANK_VERSION = "retrieval-bank-v1"
EXPECTED_CONFIG_LABELS = (
    "P1-B",
    "P1-BR",
    "P1-D",
    "P1-DR",
    "P1-H",
    "P1-HR",
    "P2-B",
    "P2-BR",
    "P2-D",
    "P2-DR",
    "P2-H",
    "P2-HR",
)
SELECTED_CONFIGS = (
    {
        "label": "P1-B",
        "role": "baseline",
        "description": "P1 原问 + BM25 前 20 直接截取前 5；最简可解释基线。",
    },
    {
        "label": "P1-DR",
        "role": "low_rewrite_strong_alternative",
        "description": (
            "P1 原问 + Dense 前 20 + 固定重排取前 5；"
            "不使用自动改写，作为强备选；需 P1-D 直接检索作为来源运行。"
        ),
    },
    {
        "label": "P2-H",
        "role": "default_direct_control",
        "description": (
            "P2 自动改写 + BM25/Dense 等权 RRF 前 20 直接截取前 5；"
            "同时是 P2-HR 的同候选对照。"
        ),
    },
    {
        "label": "P2-HR",
        "role": "default_candidate",
        "description": (
            "P2 自动改写 + BM25/Dense 等权 RRF 前 20 + 固定重排取前 5；"
            "开发集 Complete Evidence Hit@5 最高，作为默认候选。"
        ),
    },
)

EXPECTED_FROZEN = {
    "bm25": {
        "index_backend": "sqlite_fts5",
        "fts5_tokenizer": "unicode61",
        "remove_diacritics": 1,
        "k1": 1.2,
        "b": 0.75,
        "idf_floor": 1e-6,
        "query_operator": "OR",
        "query_deduplicate": True,
        "tie_breaking": ["score desc", "chunk_id asc"],
    },
    "dense": {
        "model": "Xenova/bge-m3",
        "revision": "4de13258303883538bd53b696b452bf8099f0858",
        "model_int8_sha256": (
            "a206e10e995aa2a833924bcd725ba5dd"
            "6c3425cd34bac3cf2b5677cd2a1c51d6"
        ),
        "pooling": "CLS",
        "dimension": 1024,
        "max_length": 8192,
        "index_type": "FAISS IndexFlatIP",
        "index_file_sha256": (
            "e537be6c96f24916ec05d9b4e4e1933f"
            "0ef3a3cf846697cd01f643479fd7fbf2"
        ),
        "dense_index_manifest_sha256": (
            "19c125c9dfe1dc7d2c7f9819c281daf3"
            "33a3f8b773c9e1b751cf604d8812a75a"
        ),
        "dense_index_vector_sha256": (
            "44f34b687da6b2f1620c20acb6a9dcac"
            "844e4da52f3c13ce258270d0646e32eb"
        ),
        "version_sha256": (
            "af3e2e02eb830e9acae0394b480abec4"
            "fde8a712e2aa4dd9ab23d1f613fa4579"
        ),
    },
    "hybrid": {
        "rrf_k": 60,
        "candidate_depth": 20,
        "final_depth": 5,
        "tie_breaking": (
            "fusion_score desc; best channel rank asc; chunk_id asc"
        ),
    },
    "rerank": {
        "model": "BAAI/bge-reranker-v2-m3",
        "conversion_repository": "onnx-community/bge-reranker-v2-m3-ONNX",
        "revision": "cb859a7bfce86974a7e15899e2f993b4c9aa108c",
        "precision": "int8",
        "model_file_sha256": (
            "912fc1215c2dbff6499700534bd8d312"
            "53af01573861abbfc43afd1fab6cce5d"
        ),
        "batch_size": 1,
        "max_length": 1024,
        "threads": 4,
        "input_format": "xlm-roberta-query-sep-sep-document-v1",
        "truncation": "document-tail-first-then-query-tail-v1",
        "onnxruntime": "1.32.0",
        "tokenizers": "1.0.0",
    },
    "rewrite": {
        "model": "Xenova/opus-mt-zh-en",
        "revision": "39d480d52a9ea3065a1f117adfe4dbc55de10e6f",
        "precision": "QInt8 quantized ONNX weights",
        "prompt_version": "p2-local-visible-v1",
        "prompt_sha256": (
            "ec84c4fac9626b8c1b854c8e81a696c4"
            "42c6efefcb2a1d688f18b22b40f91c98"
        ),
        "provider_name": "CPUExecutionProvider",
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 1,
        "max_input_tokens": 256,
        "max_new_tokens": 64,
        "decoder_strategy": "greedy",
        "truncation": "right-drop-source-pieces",
    },
    "cache": {"mode": "fill"},
}

REWRITE_DEGENERATION_CASES = {
    "DEV-006": (
        "多轮智能体被改写为 multi-wheel smart body；"
        "P2-B/P2-D/P2-H 未命中，P2-BR/P2-DR/P2-HR 命中。"
    ),
    "DEV-019": (
        "RAP 被改写丢失：What is the core contribution of this paper?；"
        "P1-DR 命中，P2 六组均未命中。"
    ),
    "DEV-029": (
        "状态转移次数被改写为 state transfer rate；"
        "P2-D/P2-DR 未命中，P2-B/P2-H/P2-HR 命中。"
    ),
    "DEV-031": (
        "设成多少/检索阈值/段级束宽被改写为 reset ... to what extent ... "
        "band beam width；P2-D/P2-DR/P2-H 未命中。"
    ),
    "DEV-041": (
        "Reflexion 被改写丢失：How's the experiment on AlfWorld?；"
        "P1-B/P1-DR/P1-H/P1-HR 命中，P2 六组均未命中。"
    ),
    "DEV-053": (
        "智能体评测对象被误写为 intellectuals；"
        "P1-DR/P1-HR 命中，P2 六组均未命中。"
    ),
    "DEV-060": (
        "环境复现/智能体被改写为 environmental re-emergence/"
        "intelligentness；12 组均未完整命中，P2 六组尤明显。"
    ),
}

REPRESENTATIVE_CASES = (
    (
        "DEV-016",
        "排序口径与同候选重排救回",
        (
            "P1-D/P1-H 的前 20 候选含支持块且原排第 14，未进前 5；"
            "P1-DR/P1-HR 重排后升到第 1，Complete Hit@5 0→1。"
        ),
    ),
    (
        "DEV-022",
        "Hybrid 与重排把第 8 名救回",
        (
            "P1-D 直接命中；P1-H 候选第 8 但直接截取未命中，"
            "P1-HR 重排后命中。"
        ),
    ),
    (
        "DEV-029",
        "P1 融合截断，P2 可命中",
        (
            "P1 的 BM25∪Dense 并集覆盖全部要点，但 P1-H 融合前 20 丢要点；"
            "P1-D 原排第 17、P1-DR 命中；P2-H/P2-HR 命中，P2-D/P2-DR 缺失。"
        ),
    ),
    (
        "DEV-019",
        "P2 改写丢失 RAP 论文名",
        (
            "P1-DR 命中；P2 把问题改写为 What is the core contribution of "
            "this paper?，丢失 RAP 线索，P2 六组均未命中。"
        ),
    ),
    (
        "DEV-041",
        "P2 改写丢失 Reflexion",
        (
            "P1-B/P1-DR/P1-H/P1-HR 命中；P2 改写为 How's the experiment on "
            "AlfWorld?，P2 六组均未命中。"
        ),
    ),
    (
        "DEV-053",
        "跨论文与 intellectuals 误译",
        (
            "P1-DR/P1-HR 命中；P2 把智能体评测对象误写为 intellectuals，"
            "且 AgentBoard/WebArena 两条要点跨论文，P2 六组均未命中。"
        ),
    ),
    (
        "DEV-025",
        "块截断与 v2 标注补漏",
        (
            "原块在 ρ0 等关键要素处截断，只支持 F1；v2 加入相邻重叠块支持 F2，"
            "但 12 个配置均未召回新增块。"
        ),
    ),
    (
        "DEV-010",
        "前 20 候选上限外遗漏",
        (
            "F4 理想块 reflexion:4-3-programming:l778-814:c27200-28200:"
            "120ff651f16a 不在任何配置的候选；P2-B/P2-DR/P2-HR 虽达 "
            "Facet Recall@5=0.75，仍缺 F4。"
        ),
    ),
    (
        "DEV-050",
        "单块遗漏",
        (
            "F1 理想块 selfrefine:unknown:l361-378:c14400-15400:39aac8bf8fa6 "
            "不在任何配置的候选。"
        ),
    ),
)

PRIMARY_CAUSE_LABELS = {
    "empty_result": "查询未命中或成功空结果（无候选）",
    "initial_recall_gap": "非空结果的前 20 候选未覆盖全部必需要点",
    "fusion_truncation": "BM25∪Dense 并集覆盖全部，但 Hybrid 融合前 20 丢要点",
    "ranking_error": "前 20 候选覆盖全部，但前 5 排序未覆盖全部要点",
}
PRIMARY_CAUSE_CATEGORY = {
    "empty_result": "recall",
    "initial_recall_gap": "recall",
    "fusion_truncation": "fusion",
    "ranking_error": "ranking",
}
SECONDARY_CAUSE_LABELS = {
    "evidence_redundancy": "前 5 内出现支持要点集合完全相同的重复块",
    "chunk_truncation": "原始块在关键要素处截断或相邻重叠块未被召回",
    "query_rewrite_degeneration": "P2 改写丢失论文名/术语或明显误译",
}
SECONDARY_CAUSE_CATEGORY = {
    "evidence_redundancy": "redundancy",
    "chunk_truncation": "chunk",
    "query_rewrite_degeneration": "query",
}

FAILURE_CAUSE_POLICY = {
    "primary_cause_rule": (
        "只按可观察阶段自动登记一个主因：scored_empty 或无候选→empty_result；"
        "否则先看 covered_facets_at_20 是否覆盖全部要点；"
        "Hybrid 且属于该协议 fusion_truncated 题→fusion_truncation；"
        "其余候选未覆盖→initial_recall_gap；候选已覆盖但前 5 未覆盖→ranking_error。"
    ),
    "secondary_cause_rule": (
        "次因仅在存在原文、排名或复核证据时登记，不把相关异常写成已证因果；"
        "evidence_redundancy 只在候选已覆盖但排序失败且前 5 有重复要点集合时登记；"
        "chunk_truncation 仅对已核实题号 DEV-025 的失败组合登记；"
        "query_rewrite_degeneration 仅对已核实改写快照失败组合登记。"
    ),
    "not_auto_inferred": (
        "查询错误、分块错误、标注错误与生成错误不能仅凭阶段数组自动判定；"
        "需要原题、原文位置、排名与复核证据逐例登记；生成错误只在完整问答中判定。"
    ),
    "empty_result_warning": (
        "scored_empty 的 missing_facets_at_5/20 可能为空数组 []，"
        "不能用该空数组判断已覆盖；计划同时记录 covered 与 uncovered_required_facets。"
    ),
    "categories": {
        "query": "证据支持的 query_rewrite_degeneration（次因；空结果不自动归因于查询错误）",
        "chunk": "证据支持的 chunk_truncation（按已核实题号登记）",
        "recall": "initial_recall_gap",
        "fusion": "fusion_truncation",
        "ranking": "ranking_error",
        "redundancy": "证据支持的 evidence_redundancy（次因）",
        "annotation": "需原文与复核证据逐例登记，不从阶段自动推断",
        "generation": "本轮不评价完整问答生成",
    },
}

DEFAULT_FORMAL_PACKAGE = PROJECT_ROOT / "data" / "retrieval" / "formal-dev-v1"
DEFAULT_T11_ANALYSIS = (
    PROJECT_ROOT
    / "data"
    / "retrieval"
    / "reports"
    / "t11-formal-card-analysis-bdc8768dc6657e57.json"
)
DEFAULT_LABEL_FREEZE_ROOT = (
    PROJECT_ROOT / "data" / "retrieval" / "label-freeze-formal-dev-v2"
)
DEFAULT_BANK_MANIFEST = PROJECT_ROOT / "data" / "retrieval" / "bank_manifest.json"
DEFAULT_PLAN_OUTPUT = PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v1.json"
DEFAULT_MANIFEST_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "validation-plan-v1.manifest.json"
)
DEFAULT_SELECTION_OUTPUT = (
    PROJECT_ROOT / "data" / "retrieval" / "reports" / "t12-selection-analysis-v1.json"
)


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _resolve(root: Path, value: Path | str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_frozen_text_tree(
    frozen: Mapping[str, Any],
    *,
    manifest_lf_tree: str,
    t11_text_tree: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(frozen, Mapping):
        raise ValueError("冻结 text_tree 必须是对象")
    if frozen.get("path") != "reference/corpus/papers/text":
        raise ValueError("冻结 text_tree 路径不是 reference/corpus/papers/text")
    if frozen.get("paper_count") != 20:
        raise ValueError("冻结 text_tree 论文数不是 20")
    if frozen.get("manifest_normalized_lf_tree_sha256") != manifest_lf_tree:
        raise ValueError("冻结 text_tree 的块库清单摘要与当前块库清单不一致")
    observed = frozen.get("t11_observed_raw_sha256")
    if not isinstance(observed, list) or not observed:
        raise ValueError("冻结 text_tree 缺少 T11 观测摘要")
    observed_set = {str(item) for item in observed}
    expected_observed = {str(item) for item in t11_text_tree}
    if observed_set != expected_observed:
        raise ValueError("冻结 text_tree 的 T11 观测摘要与当前 T11 摘要不一致")
    lf_tree = frozen.get("lf_tree_sha256")
    raw_tree = frozen.get("raw_tree_sha256")
    crlf_tree = frozen.get("crlf_tree_sha256")
    if lf_tree != manifest_lf_tree:
        raise ValueError("冻结 text_tree 的 LF 树摘要与块库清单不一致")
    local_status = frozen.get("local_status")
    if local_status == "verified":
        if not all(
            _is_sha256_hex(value)
            for value in (raw_tree, crlf_tree, lf_tree)
        ):
            raise ValueError("冻结 text_tree 的 verified 状态缺少有效摘要")
        if frozen.get("matches_t11") is not True:
            raise ValueError("冻结 text_tree 的 matches_t11 必须为 true")
        if not (observed_set & {raw_tree, crlf_tree, lf_tree}):
            raise ValueError("冻结 text_tree 不匹配任何 T11 观测摘要")
    elif local_status == "not_present":
        if raw_tree is not None or crlf_tree is not None:
            raise ValueError("冻结 text_tree 的 not_present 状态不应含本地摘要")
        if frozen.get("matches_t11") is not None:
            raise ValueError("冻结 text_tree 的 not_present 状态 matches_t11 应为 null")
    else:
        raise ValueError(f"冻结 text_tree 的 local_status 无效：{local_status!r}")
    return copy.deepcopy(dict(frozen))


def _reconcile_local_text_tree(
    frozen: Mapping[str, Any],
    *,
    manifest_lf_tree: str,
    t11_text_tree: Sequence[str],
    raw_tree: str,
    crlf_tree: str,
    lf_tree: str,
) -> dict[str, Any]:
    frozen_tree = _validate_frozen_text_tree(
        frozen,
        manifest_lf_tree=manifest_lf_tree,
        t11_text_tree=t11_text_tree,
    )
    if frozen_tree.get("local_status") == "verified":
        local_variants = {raw_tree, crlf_tree, lf_tree}
        frozen_variants = {
            frozen_tree.get("raw_tree_sha256"),
            frozen_tree.get("crlf_tree_sha256"),
            frozen_tree.get("lf_tree_sha256"),
        }
        if not frozen_variants <= local_variants:
            raise ValueError("冻结 text_tree 与本机正文行尾变体不一致")
    return frozen_tree


def _extract_frozen_text_tree(
    plan: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    candidates: list[Mapping[str, Any]] = []
    for section_name in ("inputs", "frozen_conditions"):
        section = plan.get(section_name)
        if not isinstance(section, Mapping):
            continue
        corpus = section.get("corpus")
        if not isinstance(corpus, Mapping):
            continue
        text_tree = corpus.get("text_tree")
        if isinstance(text_tree, Mapping):
            candidates.append(text_tree)
    if not candidates:
        return None
    first = candidates[0]
    for other in candidates[1:]:
        if canonical_sha256(first) != canonical_sha256(other):
            raise ValueError(
                "计划 inputs 与 frozen_conditions 的 text_tree 不一致"
            )
    return first


def _resolve_selection_analysis_path(
    value: str,
    *,
    plan_path: Path,
    manifest_path: Path,
    source_root: Path,
) -> Path:
    relative = Path(value)
    if relative.is_absolute():
        return relative
    for start in (plan_path.parent, manifest_path.parent):
        for ancestor in (start, *start.parents):
            candidate = ancestor / relative
            if candidate.is_file():
                return candidate
    root = source_root.resolve()
    try:
        plan_path.resolve().relative_to(root)
    except ValueError:
        return Path(value)
    candidate = root / relative
    return candidate if candidate.is_file() else Path(value)


LEGACY_RUN_COMMAND_TEMPLATE = {
    "cd /d E:\\Myagent": "cd /d .",
    'set "PY=E:\\Myagent\\.venv\\Scripts\\python.exe"': (
        'set "PY=.venv\\Scripts\\python.exe"'
    ),
}


def _normalize_run_command_template(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(payload))
    normalized.pop("plan_id", None)
    card = normalized.get("t13_experiment_card")
    if not isinstance(card, dict):
        return normalized
    commands = card.get("run_commands")
    if not isinstance(commands, dict):
        return normalized
    prechecks = commands.get("prechecks")
    if not isinstance(prechecks, list):
        return normalized
    commands["prechecks"] = [
        LEGACY_RUN_COMMAND_TEMPLATE.get(item, item)
        if isinstance(item, str)
        else item
        for item in prechecks
    ]
    return normalized


def _artifact_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _file_hash_variants(path: Path) -> dict[str, Any]:
    path = Path(path)
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    if b"\r\n" in raw:
        line_ending = "crlf"
    elif b"\n" in raw:
        line_ending = "lf"
    else:
        line_ending = "none"
    return {
        "bytes": len(raw),
        "lf_bytes": len(lf),
        "crlf_bytes": len(crlf),
        "raw_sha256": _sha256_bytes(raw),
        "lf_sha256": _sha256_bytes(lf),
        "crlf_sha256": _sha256_bytes(crlf),
        "line_ending": line_ending,
    }


def _read_json(path: Path, description: str) -> dict[str, Any]:
    return read_json_object(Path(path), description)


def _immutable_state(path: Path, payload: Mapping[str, Any]) -> str:
    path = Path(path)
    if not path.exists():
        return "write"
    existing = _read_json(path, "不可变计划产物")
    if canonical_sha256(existing) == canonical_sha256(payload):
        return "unchanged"
    return "conflict"


def _check_and_write(
    artifacts: Sequence[tuple[Path, dict[str, Any]]],
) -> dict[str, str]:
    states: dict[str, str] = {}
    conflicts: list[str] = []
    for path, payload in artifacts:
        state = _immutable_state(path, payload)
        states[_artifact_path(path)] = state
        if state == "conflict":
            conflicts.append(str(path))
    if conflicts:
        raise ValueError(
            "不可变计划产物已存在且内容不同：" + "；".join(conflicts)
        )
    for path, payload in artifacts:
        if states[_artifact_path(path)] == "write":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_json_bytes(payload))
    return states


def _config_label(config: Mapping[str, Any]) -> str:
    protocol = str(config.get("protocol") or "").strip().upper()
    method = str(config.get("method") or "").strip().lower()
    rerank = method.endswith("_rerank") or config.get("rerank_enabled") is True
    base_method = method.removesuffix("_rerank")
    code = {"bm25": "B", "dense": "D", "hybrid": "H"}.get(base_method)
    if protocol not in {"P1", "P2"} or code is None:
        raise ValueError(f"无法识别配置：{protocol}-{method}")
    return f"{protocol}-{code}{'R' if rerank else ''}"


def _load_formal_bundle(
    formal_package: Path,
    t11_analysis_path: Path | None,
) -> dict[str, Any]:
    formal_package = Path(formal_package)
    verification = verify_formal_evidence(formal_package)
    if not verification.get("ok"):
        raise ValueError(
            "T11 正式证据包校验失败："
            + "；".join(verification.get("errors") or [])
        )
    manifest = load_formal_manifest(formal_package)
    if (
        manifest.get("question_count") != 60
        or manifest.get("run_count") != 12
        or manifest.get("expected_report_id") != EXPECTED_REPORT_ID
    ):
        raise ValueError("T11 证据包题目数、配置数或报告 ID 不符合冻结输入")
    report_rel = (manifest.get("report") or {}).get("report")
    if not report_rel:
        raise ValueError("T11 证据包缺少报告路径")
    report_path = formal_package / str(report_rel)
    report = _read_json(report_path, "T11 正式评分报告")
    if report.get("report_id") != EXPECTED_REPORT_ID:
        raise ValueError("T11 报告 ID 与冻结输入不一致")

    expected_question_ids = [f"DEV-{number:03d}" for number in range(1, 61)]
    if sorted(manifest.get("question_ids") or []) != expected_question_ids:
        raise ValueError("T11 清单未覆盖 DEV-001～DEV-060")
    configs = report.get("configs") or []
    labels = [_config_label(config) for config in configs]
    if len(configs) != 12 or set(labels) != set(EXPECTED_CONFIG_LABELS):
        raise ValueError("T11 报告未精确覆盖十二个配置")
    for config in configs:
        label = _config_label(config)
        if int(config.get("planned") or 0) != 60:
            raise ValueError(f"T11 {label} 计划题数不是 60")
        if int(config.get("valid_count") or 0) != 60:
            raise ValueError(f"T11 {label} 有效题数不是 60")
        statuses = config.get("scoring_status_counts") or {}
        if sum(int(value or 0) for value in statuses.values()) != 60:
            raise ValueError(f"T11 {label} 评分状态总数不是 60")

    records = report.get("question_results") or []
    if len(records) != 720:
        raise ValueError(f"T11 逐题评分记录应为 720，实际 {len(records)}")
    records_by_label: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        label = _config_label(record.get("config") or {})
        records_by_label[label].append(record)
    for label in EXPECTED_CONFIG_LABELS:
        question_ids = sorted(
            str(record.get("question_id")) for record in records_by_label[label]
        )
        if question_ids != expected_question_ids:
            raise ValueError(f"T11 {label} 未精确覆盖 DEV-001～DEV-060")

    pairs = report.get("pair_comparisons") or []
    if len(pairs) != 66:
        raise ValueError(f"T11 配对比较应为 66 对，实际 {len(pairs)}")
    if any(int(pair.get("common_valid_count") or 0) != 60 for pair in pairs):
        raise ValueError("T11 存在共同有效题数不是 60 的配对")

    analysis_path = (
        Path(t11_analysis_path) if t11_analysis_path is not None else None
    )
    rebuilt_analysis = build_formal_analysis(formal_package)
    if analysis_path is not None and analysis_path.is_file():
        stored_analysis = _read_json(analysis_path, "T11 四卡分析")
        if canonical_sha256(stored_analysis) != canonical_sha256(
            rebuilt_analysis
        ):
            raise ValueError("T11 四卡分析与当前证据包重建结果不一致")
        analysis_record = {
            "path": _artifact_path(analysis_path),
            "exists": True,
            "file_sha256": raw_file_sha256(analysis_path),
            "canonical_sha256": canonical_sha256(stored_analysis),
            "matches_rebuild": True,
        }
    else:
        analysis_record = {
            "path": _artifact_path(analysis_path) if analysis_path else None,
            "exists": False,
            "file_sha256": None,
            "canonical_sha256": canonical_sha256(rebuilt_analysis),
            "matches_rebuild": True,
        }

    annotation_rel = (manifest.get("review") or {}).get("annotation")
    if not annotation_rel:
        raise ValueError("T11 证据包缺少冻结标注路径")
    annotation_path = formal_package / str(annotation_rel)
    annotation = _read_json(annotation_path, "T11 冻结标注")
    return {
        "package_dir": formal_package,
        "manifest": manifest,
        "manifest_path": formal_package / "manifest.json",
        "manifest_sha256": raw_file_sha256(formal_package / "manifest.json"),
        "manifest_bytes": (formal_package / "manifest.json").stat().st_size,
        "verification": verification,
        "report": report,
        "report_path": report_path,
        "report_sha256": raw_file_sha256(report_path),
        "report_bytes": report_path.stat().st_size,
        "analysis": rebuilt_analysis,
        "analysis_record": analysis_record,
        "annotation": annotation,
        "annotation_path": annotation_path,
        "annotation_file_sha256": raw_file_sha256(annotation_path),
        "records_by_label": {
            label: list(records_by_label[label])
            for label in EXPECTED_CONFIG_LABELS
        },
        "configs_by_label": {
            _config_label(config): config for config in configs
        },
        "run_id_to_label": {
            str(config.get("run_id")): _config_label(config)
            for config in configs
        },
        "label_to_run_id": {
            _config_label(config): str(config.get("run_id"))
            for config in configs
        },
    }


def _load_label_freeze(
    freeze_root: Path,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    freeze_root = Path(freeze_root)
    manifest_path = freeze_root / "manifest.json"
    quality_path = freeze_root / "quality-report.json"
    manifest = _read_json(manifest_path, "开发集标注冻结清单")
    quality = _read_json(quality_path, "开发集标注质量报告")
    if (
        manifest.get("freeze_id") != EXPECTED_FREEZE_ID
        or quality.get("freeze_id") != EXPECTED_FREEZE_ID
    ):
        raise ValueError("开发集标注冻结 ID 与 T12 输入不一致")
    if manifest.get("annotation_version") != 2:
        raise ValueError("开发集标注冻结版本不是 v2")
    if manifest.get("source_profile") != "formal":
        raise ValueError("开发集标注冻结来源不是 formal")
    summary = quality.get("summary") or {}
    acceptance = quality.get("acceptance") or {}
    expected_summary = {
        "question_count": 60,
        "total_pairs": 2761,
        "unique_pairs": 2761,
        "positive_pairs": 264,
        "empty_pairs": 2497,
        "ai_item_reviewed_pairs": 2761,
        "ai_changed_from_v2_pairs": 183,
        "independent_human_blind_review_pairs": 0,
        "human_spot_check_pairs": 0,
        "pending_pairs": 0,
        "stale_pairs": 0,
        "unresolved_pairs": 0,
        "missing_questions": 0,
        "missing_ideal_positive_questions": 0,
        "uncovered_required_facets_questions": 0,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"开发集标注质量字段 {key} 不符："
                f"期望 {expected}，实际 {summary.get(key)}"
            )
    if summary.get("completed_review_coverage") != 1.0:
        raise ValueError("开发集标注逐项复核覆盖率不是 1.0")
    if quality.get("status") != "frozen" or quality.get("ok") is not True:
        raise ValueError("开发集标注冻结状态不是 frozen")
    if acceptance.get("formal_annotation_freeze_accepted") is not True:
        raise ValueError("开发集正式标注冻结未通过验收")
    if acceptance.get("formal_selection_ready") is not False:
        raise ValueError("开发集标注不应直接声明正式选型已完成")

    expected_roles = {
        "annotations/review-v0002.json": "annotation",
        "quality-report.json": "quality_report",
        "quality-report.md": "quality_markdown",
    }
    file_entries: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("files") or []:
        if not isinstance(entry, Mapping):
            raise ValueError("标注冻结清单 files 含非对象")
        relative = str(entry.get("path") or "")
        if relative not in expected_roles:
            raise ValueError(f"标注冻结清单含未知路径：{relative}")
        path = freeze_root / relative
        data = normalized_file_bytes(path)
        if len(data) != entry.get("bytes"):
            raise ValueError(f"标注冻结文件字节数不一致：{relative}")
        if _sha256_bytes(data) != entry.get("sha256"):
            raise ValueError(f"标注冻结文件摘要不一致：{relative}")
        if entry.get("role") != expected_roles[relative]:
            raise ValueError(f"标注冻结文件角色不一致：{relative}")
        file_entries[relative] = {
            "role": entry.get("role"),
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
            "verification_mode": "normalized_lf",
        }
    if set(file_entries) != set(expected_roles):
        raise ValueError("标注冻结清单未覆盖全部三个产物")

    annotation_file = file_entries["annotations/review-v0002.json"]
    annotation_meta = report.get("annotation") or {}
    if annotation_meta.get("version") != 2:
        raise ValueError("T11 报告标注版本不是 v2")
    if annotation_meta.get("pool_version") != manifest.get("pool_version"):
        raise ValueError("T11 报告与标注冻结的候选池版本不一致")
    if annotation_meta.get("source_sha256") != annotation_file["sha256"]:
        raise ValueError("T11 报告标注源摘要与冻结标注文件不一致")
    if annotation_meta.get("ai_evidence_review_pairs") != 2761:
        raise ValueError("T11 报告 AI 逐项复核数不是 2761")
    if annotation_meta.get("actual_human_reviewed_pairs") != 0:
        raise ValueError("T11 报告实际人工复核数不是 0")
    return {
        "root": freeze_root,
        "manifest_path": manifest_path,
        "manifest_sha256": raw_file_sha256(manifest_path),
        "manifest_bytes": manifest_path.stat().st_size,
        "quality_path": quality_path,
        "quality_sha256": raw_file_sha256(quality_path),
        "quality_bytes": quality_path.stat().st_size,
        "manifest": manifest,
        "quality_report": quality,
        "files": file_entries,
        "summary": dict(summary),
        "acceptance": dict(acceptance),
        "limitations": {
            "ai_item_reviewed_pairs": summary.get("ai_item_reviewed_pairs"),
            "user_confirmed_case_pairs": summary.get(
                "user_confirmed_case_pairs"
            ),
            "independent_human_blind_review_pairs": summary.get(
                "independent_human_blind_review_pairs"
            ),
            "human_spot_check_pairs": summary.get("human_spot_check_pairs"),
            "human_ai_agreement": summary.get("human_ai_agreement"),
            "human_ai_agreement_status": summary.get(
                "human_ai_agreement_status"
            ),
        },
    }


def _load_bank_manifest(
    bank_path: Path,
    source_root: Path,
    corpus_paper_ids: Sequence[str],
) -> dict[str, Any]:
    bank_path = Path(bank_path)
    bank = _read_json(bank_path, "检索题库清单")
    if bank.get("bank_version") != EXPECTED_BANK_VERSION:
        raise ValueError("题库清单版本不是 retrieval-bank-v1")
    if bank.get("status") != "frozen" or bank.get("total_question_count") != 120:
        raise ValueError("题库清单未冻结或总题数不是 120")
    if bank.get("chunk_count") != 2858:
        raise ValueError("题库清单块数不是 2858")
    splits = bank.get("splits") or {}
    dev = splits.get("dev") or {}
    val = splits.get("val") or {}
    for name, split in (("dev", dev), ("val", val)):
        if int(split.get("question_count") or 0) != 60:
            raise ValueError(f"题库 {name} 划分题数不是 60")
        for key in ("frozen_path", "frozen_sha256", "manifest_path"):
            if not split.get(key):
                raise ValueError(f"题库 {name} 划分缺少 {key}")
    dev_papers = set((dev.get("paper_counts") or {}).keys())
    val_papers = set((val.get("paper_counts") or {}).keys())
    if len(dev_papers) != 10 or len(val_papers) != 10:
        raise ValueError("题库 dev/val 论文集合应各含 10 篇")
    if dev_papers & val_papers:
        raise ValueError(
            "题库 dev 与 val 论文集合不互斥："
            + ", ".join(sorted(dev_papers & val_papers))
        )
    corpus_papers = set(corpus_paper_ids)
    if not (dev_papers | val_papers) <= corpus_papers:
        raise ValueError("题库划分包含 20 篇检索语料之外的论文")
    if len(corpus_papers) != 20 or (dev_papers | val_papers) != corpus_papers:
        raise ValueError("题库 dev+val 论文集合未精确覆盖 20 篇检索语料")

    dev_path = _resolve(source_root, dev["frozen_path"])
    if not dev_path.is_file():
        raise FileNotFoundError(f"缺少开发集冻结题目文件：{dev_path}")
    dev_info = _file_hash_variants(dev_path)
    if dev["frozen_sha256"] not in {
        dev_info["raw_sha256"],
        dev_info["lf_sha256"],
    }:
        raise ValueError("开发集冻结题目文件摘要与题库清单不一致")

    # 冻结阶段只读取题库清单元数据；不打开 val.jsonl 或任何 VAL 排名/标注。
    return {
        "manifest_path": bank_path,
        "manifest_sha256": raw_file_sha256(bank_path),
        "bank": bank,
        "bank_version": bank.get("bank_version"),
        "corpus_fingerprint": bank.get("corpus_fingerprint"),
        "dev": {
            "question_count": 60,
            "frozen_path": dev["frozen_path"],
            "frozen_sha256": dev["frozen_sha256"],
            "question_file_opened": True,
            "question_file_sha256_verified": True,
            "paper_ids": sorted(dev_papers),
            "type_counts": dev.get("type_counts"),
            "hint_counts": dev.get("hint_counts"),
        },
        "val": {
            "question_count": 60,
            "frozen_path": val["frozen_path"],
            "frozen_sha256": val["frozen_sha256"],
            "manifest_path": val["manifest_path"],
            "question_file_opened": False,
            "question_file_sha256_verified": False,
            "paper_ids": sorted(val_papers),
            "type_counts": val.get("type_counts"),
            "hint_counts": val.get("hint_counts"),
        },
        "dev_val_paper_sets_disjoint": True,
        "val_target_papers_subset_of_corpus": val_papers <= corpus_papers,
    }


def _collect_observed_hashes(
    formal_package: Path,
    manifest: Mapping[str, Any],
) -> dict[str, list[str]]:
    formal_package = Path(formal_package)
    observed: dict[str, set[str]] = defaultdict(set)
    for run in manifest.get("runs") or []:
        summary_rel = str(run.get("summary") or "")
        if not summary_rel:
            continue
        summary = _read_json(
            formal_package / summary_rel, "T11 运行摘要"
        )
        for section in ("corpus_version", "index_version"):
            version = summary.get(section)
            if not isinstance(version, Mapping):
                continue
            for key, value in version.items():
                if "sha256" in str(key) and isinstance(value, str) and value:
                    observed[str(key)].add(value)
    return {
        key: sorted(values) for key, values in sorted(observed.items())
    }


def _collect_corpus_snapshot(
    source_root: Path,
    bank: Mapping[str, Any],
    observed_hashes: Mapping[str, Sequence[str]],
    corpus_manifest: Mapping[str, Any] | None = None,
    *,
    frozen_text_tree: Mapping[str, Any] | None = None,
    require_local_text: bool = False,
) -> dict[str, Any]:
    source_root = Path(source_root)
    warnings: list[str] = []
    source_specs = (
        (
            "chunking_config",
            "configs/chunking.json",
            ("chunk_config_sha256", "chunking_config_sha256"),
        ),
        ("bm25_config", "configs/bm25.json", ("config_sha256",)),
        (
            "corpus_manifest",
            "corpus/manifest.json",
            ("chunks_manifest_sha256", "store_manifest_sha256"),
        ),
        ("chunks_jsonl", "corpus/chunks.jsonl", ("chunks_sha256",)),
        (
            "bm25_manifest",
            "corpus/bm25_manifest.json",
            ("bm25_manifest_sha256",),
        ),
        (
            "papers_metadata",
            "reference/corpus/papers_meta.jsonl",
            ("metadata_sha256",),
        ),
    )
    file_records: list[dict[str, Any]] = []
    variants: dict[str, dict[str, Any]] = {}
    for role, relative, observed_keys in source_specs:
        path = source_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"缺少 T12 冻结源文件：{path}")
        info = _file_hash_variants(path)
        variants[role] = info
        observed_values = sorted(
            {
                value
                for key in observed_keys
                for value in observed_hashes.get(key, ())
            }
        )
        matches = [
            kind
            for kind, value in (
                ("raw", info["raw_sha256"]),
                ("lf", info["lf_sha256"]),
                ("crlf", info["crlf_sha256"]),
            )
            if value in observed_values
        ]
        if not observed_values:
            raise ValueError(f"T11 摘要未记录 {role} 的来源摘要")
        if not matches:
            raise ValueError(
                f"源文件 {relative} 与 T11 摘要不一致："
                f"当前 raw={info['raw_sha256']}，"
                f"lf={info['lf_sha256']}，crlf={info['crlf_sha256']}；"
                f"T11 记录={observed_values}"
            )
        file_records.append(
            {
                "role": role,
                "path": relative,
                "bytes": info["bytes"],
                "raw_sha256": info["raw_sha256"],
                "canonical_lf_sha256": info["lf_sha256"],
                "crlf_sha256": info["crlf_sha256"],
                "line_ending_at_checkout": info["line_ending"],
                "t11_observed_sha256": observed_values,
                "matched_variants": matches,
                "status": "verified",
            }
        )

    chunk_config = _read_json(
        source_root / "configs/chunking.json", "分块配置"
    )
    bm25_config = _read_json(source_root / "configs/bm25.json", "BM25 配置")
    if corpus_manifest is None:
        corpus_manifest = _read_json(
            source_root / "corpus/manifest.json", "块库清单"
        )
    bm25_manifest = _read_json(
        source_root / "corpus/bm25_manifest.json", "BM25 索引清单"
    )
    chunks = read_jsonl_objects(
        source_root / "corpus/chunks.jsonl", "块库 JSONL"
    )
    if len(chunks) != 2858:
        raise ValueError(f"块库应为 2858 块，实际 {len(chunks)}")
    chunk_ids = [str(row.get("chunk_id") or "") for row in chunks]
    if len(set(chunk_ids)) != 2858 or "" in chunk_ids:
        raise ValueError("块库 chunk_id 存在空值或重复")
    chunk_paper_ids = sorted({str(row.get("paper_id") or "") for row in chunks})
    papers = (corpus_manifest.get("corpus") or {}).get("papers") or []
    paper_ids = sorted(str(paper.get("paper_id") or "") for paper in papers)
    if len(papers) != 20 or chunk_paper_ids != paper_ids:
        raise ValueError("块库论文集合与语义块清单不一致")

    chunking_lf = variants["chunking_config"]["lf_sha256"]
    bm25_lf = variants["bm25_config"]["lf_sha256"]
    corpus_lf = variants["corpus_manifest"]["lf_sha256"]
    chunks_lf = variants["chunks_jsonl"]["lf_sha256"]
    metadata_lf = variants["papers_metadata"]["lf_sha256"]
    policy = corpus_manifest.get("policy") or {}
    corpus_meta = corpus_manifest.get("corpus") or {}
    if policy.get("config_sha256") != chunking_lf:
        raise ValueError("块库清单的配置摘要与 configs/chunking.json 不一致")
    if corpus_meta.get("metadata_sha256") != metadata_lf:
        raise ValueError("块库清单的元数据摘要与 papers_meta.jsonl 不一致")
    if corpus_meta.get("fingerprint_sha256") != bank.get("corpus_fingerprint"):
        raise ValueError("块库清单语料指纹与题库清单不一致")
    if corpus_meta.get("paper_count") != 20:
        raise ValueError("块库清单论文数不是 20")
    if policy.get("window_size") != 1000 or policy.get("overlap") != 200:
        raise ValueError("块库窗口参数不是 1000/200")
    if chunk_config.get("window_size") != 1000 or chunk_config.get("overlap") != 200:
        raise ValueError("分块配置不是 1000/200")
    if (
        bm25_manifest.get("config", {}).get("sha256") != bm25_lf
        or bm25_manifest.get("corpus", {}).get("chunks_sha256") != chunks_lf
        or bm25_manifest.get("corpus", {}).get("chunking_config_sha256")
        != chunking_lf
        or bm25_manifest.get("corpus", {}).get("store_manifest_sha256")
        != corpus_lf
        or bm25_manifest.get("corpus", {}).get("corpus_fingerprint_sha256")
        != bank.get("corpus_fingerprint")
    ):
        raise ValueError("BM25 索引清单的语料/配置摘要不一致")
    bm25_cfg = bm25_config.get("bm25") or {}
    if (
        bm25_cfg.get("k1") != 1.2
        or bm25_cfg.get("b") != 0.75
        or bm25_cfg.get("idf_floor") != 1e-6
        or bm25_config.get("tokenizer", {}).get("fts5") != "unicode61"
    ):
        raise ValueError("BM25 配置参数与冻结值不一致")

    manifest_pairs = sorted(
        (f"{paper['paper_id']}.txt", str(paper.get("text_sha256") or ""))
        for paper in papers
    )
    manifest_lf_tree = canonical_sha256(manifest_pairs)
    t11_text_tree = list(observed_hashes.get("text_tree_sha256") or [])
    if not t11_text_tree:
        raise ValueError("T11 摘要未记录 text_tree_sha256")
    text_dir = source_root / "reference/corpus/papers/text"
    if require_local_text and not text_dir.is_dir():
        raise FileNotFoundError(
            f"缺少本机论文正文目录：{text_dir}（--require-local-text 要求完整核对）"
        )
    text_tree: dict[str, Any] = {
        "path": "reference/corpus/papers/text",
        "paper_count": 20,
        "t11_observed_raw_sha256": t11_text_tree,
        "manifest_normalized_lf_tree_sha256": manifest_lf_tree,
    }
    if text_dir.is_dir():
        text_files = sorted(
            path for path in text_dir.rglob("*.txt") if path.is_file()
        )
        if len(text_files) != 20:
            raise ValueError(
                f"论文正文目录应有 20 个 txt，实际 {len(text_files)}"
            )
        normalized_files: list[tuple[str, str]] = []
        raw_files: list[tuple[str, str]] = []
        crlf_files: list[tuple[str, str]] = []
        expected_hashes = {
            paper_id: str(paper.get("text_sha256") or "")
            for paper_id, paper in (
                (str(paper.get("paper_id")), paper) for paper in papers
            )
        }
        for path in text_files:
            paper_id = path.stem
            raw = path.read_bytes()
            lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            crlf = lf.replace(b"\n", b"\r\n")
            lf_sha = _sha256_bytes(lf)
            if expected_hashes.get(paper_id) != lf_sha:
                raise ValueError(
                    f"论文正文 {paper_id}.txt 规范化摘要与块库清单不一致"
                )
            normalized_files.append((path.name, lf_sha))
            raw_files.append((path.name, _sha256_bytes(raw)))
            crlf_files.append((path.name, _sha256_bytes(crlf)))
        normalized_files.sort()
        raw_files.sort()
        crlf_files.sort()
        raw_tree = canonical_sha256(raw_files)
        lf_tree = canonical_sha256(normalized_files)
        crlf_tree = canonical_sha256(crlf_files)
        if lf_tree != manifest_lf_tree:
            raise ValueError("论文正文 LF 树摘要与块库清单不一致")
        if not (set(t11_text_tree) & {raw_tree, crlf_tree, lf_tree}):
            raise ValueError("论文正文目录树摘要与 T11 记录不一致")
        if frozen_text_tree is not None:
            text_tree = _reconcile_local_text_tree(
                frozen_text_tree,
                manifest_lf_tree=manifest_lf_tree,
                t11_text_tree=t11_text_tree,
                raw_tree=raw_tree,
                crlf_tree=crlf_tree,
                lf_tree=lf_tree,
            )
            if text_tree.get("local_status") == "not_present":
                warnings.append(
                    "本机正文已补齐并通过一致性核对；沿用冻结计划中的 "
                    "text_tree（local_status=not_present）以保持计划可重建。"
                )
        else:
            text_tree.update(
                {
                    "local_status": "verified",
                    "raw_tree_sha256": raw_tree,
                    "crlf_tree_sha256": crlf_tree,
                    "lf_tree_sha256": lf_tree,
                    "matches_t11": True,
                }
            )
    elif frozen_text_tree is not None:
        text_tree = _validate_frozen_text_tree(
            frozen_text_tree,
            manifest_lf_tree=manifest_lf_tree,
            t11_text_tree=t11_text_tree,
        )
        warnings.append(
            "未找到 reference/corpus/papers/text（被忽略的本机正文）；"
            "本次按冻结计划内的 text_tree 做内部一致性离线校验，"
            "未重新读取本机正文。"
        )
    else:
        warnings.append(
            "未找到 reference/corpus/papers/text（被忽略的本机正文）；"
            "计划仍按 T11 摘要与块库清单冻结，运行 T13 前建议补齐正文用于复核。"
        )
        text_tree.update(
            {
                "local_status": "not_present",
                "raw_tree_sha256": None,
                "crlf_tree_sha256": None,
                "lf_tree_sha256": manifest_lf_tree,
                "matches_t11": None,
            }
        )

    return {
        "source_root": _artifact_path(source_root),
        "fingerprint_sha256": corpus_meta.get("fingerprint_sha256"),
        "paper_count": 20,
        "chunk_count": 2858,
        "chunk_policy": {
            "policy_id": policy.get("policy_id"),
            "method": policy.get("method"),
            "window_size": policy.get("window_size"),
            "overlap": policy.get("overlap"),
            "step": policy.get("step"),
            "config_path": policy.get("config_path"),
        },
        "source_files": file_records,
        "text_tree": text_tree,
        "line_ending_note": (
            "T11 在 Windows 主仓库 c4fd3b0 运行时部分摘要记录了 CRLF 原字节哈希，"
            "部分索引路径记录了规范 LF 哈希；当前 worktree 按 .gitattributes "
            "为 LF checkout。计划同时核对 raw/LF/CRLF 变体并冻结规范 LF 摘要，"
            "不改写 T11；这是行尾表示差异，不是内容变化。"
        ),
        "internal_checks": {
            "chunking_config": True,
            "bm25_config": True,
            "corpus_manifest": True,
            "bm25_manifest": True,
            "chunks_jsonl": True,
            "papers_metadata": True,
        },
        "warnings": warnings,
    }


def _extract_pair_summary(
    report: Mapping[str, Any],
    left_label: str,
    right_label: str,
) -> dict[str, Any]:
    label_to_run = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    left_run = label_to_run[left_label]
    right_run = label_to_run[right_label]
    pair = next(
        (
            item
            for item in report.get("pair_comparisons") or []
            if item.get("left_run_id") == left_run
            and item.get("right_run_id") == right_run
        ),
        None,
    )
    if pair is None:
        raise ValueError(f"T11 报告缺少配对：{left_label} → {right_label}")
    per_question = pair.get("per_question") or []
    metrics = (
        "complete_evidence_hit_at_5",
        "facet_recall_at_5",
        "facet_recall_at_20",
        "ndcg_at_5",
    )
    mean_delta = {
        metric: (
            sum(float(row["deltas"][metric]) for row in per_question)
            / len(per_question)
            if per_question
            else None
        )
        for metric in metrics
    }
    directions = pair.get("metric_directions") or {}
    r20 = directions.get("facet_recall_at_20") or {}
    return {
        "left": left_label,
        "right": right_label,
        "left_run_id": left_run,
        "right_run_id": right_run,
        "planned_count": pair.get("planned_count"),
        "common_valid_count": pair.get("common_valid_count"),
        "unpaired_reasons": pair.get("unpaired_reasons") or {},
        "gained_count": pair.get("improved"),
        "tied_count": pair.get("tied"),
        "lost_count": pair.get("regressed"),
        "gained_question_ids": list(pair.get("complete_hits_gained") or []),
        "lost_question_ids": list(pair.get("complete_hits_lost") or []),
        "mean_delta": mean_delta,
        "facet_recall_at_20_improved_count": r20.get("improved"),
        "facet_recall_at_20_regressed_count": r20.get("regressed"),
        "facet_recall_at_20_unchanged": (
            r20.get("improved") == 0 and r20.get("regressed") == 0
        ),
    }


def classify_failures(
    report: Mapping[str, Any],
    annotation: Mapping[str, Any],
    union_diagnostic: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """按可观察阶段登记每个失败配置-题的主因与证据次因。"""
    configs = report.get("configs") or []
    label_to_id = {
        _config_label(config): str(config["run_id"]) for config in configs
    }
    by_run: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for record in report.get("question_results") or []:
        run_id = str((record.get("config") or {}).get("run_id") or "")
        by_run[run_id][str(record.get("question_id"))] = record
    fusion_truncated = {
        protocol: set(
            ((union_diagnostic.get(protocol) or {}).get("questions") or {})
            .get("fusion_truncated", [])
        )
        for protocol in ("P1", "P2")
    }
    questions = annotation.get("questions") or {}
    registry: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    secondary_totals: Counter[str] = Counter()
    primary_totals: Counter[str] = Counter()
    for label in EXPECTED_CONFIG_LABELS:
        config = next(
            item for item in configs if _config_label(item) == label
        )
        base_method = str(config.get("method") or "").removesuffix("_rerank")
        protocol = str(config.get("protocol") or "")
        records = by_run[label_to_id[label]]
        label_primary: Counter[str] = Counter()
        label_secondary: Counter[str] = Counter()
        hit_count = 0
        for question_id in sorted(records):
            record = records[question_id]
            hit = float(record.get("complete_evidence_hit_at_5") or 0.0)
            if hit >= 1.0:
                hit_count += 1
                continue
            required = set(map(str, record.get("required_facets") or []))
            covered20 = set(map(str, record.get("covered_facets_at_20") or []))
            covered5 = set(map(str, record.get("covered_facets_at_5") or []))
            candidate_ids = list(record.get("candidate_ids") or [])
            final_ids = list(record.get("final_ids") or [])
            if record.get("scoring_status") == "scored_empty" or not candidate_ids:
                primary = "empty_result"
            elif not required.issubset(covered20):
                if (
                    base_method == "hybrid"
                    and question_id in fusion_truncated.get(protocol, set())
                ):
                    primary = "fusion_truncation"
                else:
                    primary = "initial_recall_gap"
            else:
                primary = "ranking_error"

            secondary: list[str] = []
            evidence_notes: list[str] = []
            reviewed_pool = (
                (questions.get(question_id) or {}).get("reviewed_pool") or {}
            )
            if primary == "ranking_error":
                support_sets = [
                    tuple(sorted(map(str, reviewed_pool.get(chunk_id, []))))
                    for chunk_id in final_ids
                ]
                repeated = sorted(
                    {
                        support_set
                        for support_set, count in Counter(
                            support_set
                            for support_set in support_sets
                            if support_set
                        ).items()
                        if count > 1
                    }
                )
                if repeated:
                    secondary.append("evidence_redundancy")
                    evidence_notes.append(
                        "前5重复支持集合："
                        + "；".join(
                            ",".join(item) for item in repeated
                        )
                    )
            if (
                question_id == "DEV-025"
                and primary != "empty_result"
            ):
                secondary.append("chunk_truncation")
                evidence_notes.append(
                    "原块 osworld:unknown:l249-266:c8800-9800:512458cec6da "
                    "在关键要素处截断；v2 新增块 "
                    "osworld:2-1-task-definition:l264-275:c9600-10600:"
                    "ddbebbccd25d 未被任何配置召回。"
                    "这是已核实 DEV-025 证据的固定登记，不自动推广到其他分块异常。"
                )
            if label.startswith("P2") and question_id in REWRITE_DEGENERATION_CASES:
                secondary.append("query_rewrite_degeneration")
                evidence_notes.append(
                    REWRITE_DEGENERATION_CASES[question_id]
                    + "按已核实 P2 改写快照与失败题号登记。"
                )
            if primary == "fusion_truncation":
                evidence_notes.append(
                    "BM25∪Dense 并集覆盖全部必需要点，但 Hybrid 融合前20未覆盖。"
                )
            if primary == "empty_result":
                evidence_notes.append(
                    "成功空结果或零候选；按约定计零分，不把空结果当执行失败。"
                )

            uncovered20 = sorted(required - covered20)
            uncovered5 = sorted(required - covered5)
            ideal_by_facet = {
                facet: sorted(
                    chunk_id
                    for chunk_id, facets in reviewed_pool.items()
                    if facet in set(map(str, facets))
                )
                for facet in uncovered20
            }
            registry.append(
                {
                    "label": label,
                    "run_id": label_to_id[label],
                    "question_id": question_id,
                    "scoring_status": record.get("scoring_status"),
                    "primary_cause": primary,
                    "primary_cause_label": PRIMARY_CAUSE_LABELS[primary],
                    "primary_category": PRIMARY_CAUSE_CATEGORY[primary],
                    "secondary_causes": secondary,
                    "secondary_cause_labels": [
                        SECONDARY_CAUSE_LABELS[item] for item in secondary
                    ],
                    "secondary_categories": [
                        SECONDARY_CAUSE_CATEGORY[item] for item in secondary
                    ],
                    "candidate_count": len(candidate_ids),
                    "final_count": len(final_ids),
                    "required_facets": sorted(required),
                    "covered_facets_at_20": sorted(covered20),
                    "covered_facets_at_5": sorted(covered5),
                    "uncovered_required_facets_at_20": uncovered20,
                    "uncovered_required_facets_at_5": uncovered5,
                    "raw_missing_facets_at_20": list(
                        record.get("missing_facets_at_20") or []
                    ),
                    "raw_missing_facets_at_5": list(
                        record.get("missing_facets_at_5") or []
                    ),
                    "uncovered_facet_ideal_chunks": ideal_by_facet,
                    "first_complete_rank": record.get(
                        "first_complete_rank"
                    ),
                    "facet_recall_at_5": record.get("facet_recall_at_5"),
                    "facet_recall_at_20": record.get("facet_recall_at_20"),
                    "ndcg_at_5": record.get("ndcg_at_5"),
                    "final_ids": final_ids,
                    "evidence_notes": evidence_notes,
                }
            )
            label_primary[primary] += 1
            primary_totals[primary] += 1
            for item in secondary:
                label_secondary[item] += 1
                secondary_totals[item] += 1

        failure_count = 60 - hit_count
        if sum(label_primary.values()) != failure_count:
            raise ValueError(f"{label} 失败主因计数与失败题数不一致")
        summary[label] = {
            "total_records": 60,
            "hit_count": hit_count,
            "failure_count": failure_count,
            "primary_causes": {
                cause: label_primary.get(cause, 0)
                for cause in PRIMARY_CAUSE_LABELS
            },
            "secondary_causes": {
                cause: label_secondary.get(cause, 0)
                for cause in SECONDARY_CAUSE_LABELS
            },
        }
    totals = {
        "total_records": 720,
        "failure_count": len(registry),
        "primary_causes": {
            cause: primary_totals.get(cause, 0)
            for cause in PRIMARY_CAUSE_LABELS
        },
        "secondary_causes": {
            cause: secondary_totals.get(cause, 0)
            for cause in SECONDARY_CAUSE_LABELS
        },
    }
    if sum(totals["primary_causes"].values()) != totals["failure_count"]:
        raise ValueError("失败主因合计与失败总数不一致")
    return registry, summary, totals


def _load_question_ranking(
    formal_package: Path,
    run_id: str,
    question_id: str,
) -> dict[str, Any]:
    path = (
        formal_package
        / "runs"
        / "retrieval"
        / run_id
        / "questions"
        / f"{question_id}.json"
    )
    payload = _read_json(path, "T11 逐题运行结果")
    candidates = [
        str(item.get("chunk_id"))
        for item in payload.get("candidates") or []
        if isinstance(item, Mapping)
    ]
    if payload.get("reranked_candidates"):
        order = [
            str(item.get("chunk_id"))
            for item in payload.get("reranked_candidates") or []
            if isinstance(item, Mapping)
        ]
    else:
        order = list(candidates)
    final_top5 = [
        str(item.get("chunk_id"))
        for item in (
            payload.get("final_top5") or payload.get("direct_top5") or []
        )
        if isinstance(item, Mapping)
    ]
    if not final_top5:
        final_top5 = order[:5]
    return {
        "candidate_ids": candidates,
        "ranking_order_ids": order,
        "final_top5_ids": final_top5,
    }


def _build_representative_cases(
    formal_package: Path,
    report: Mapping[str, Any],
    annotation: Mapping[str, Any],
    records_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    label_to_run = {
        _config_label(config): str(config["run_id"])
        for config in report.get("configs") or []
    }
    rewrite_summary_rel = ((manifest.get("rewrites") or [{}])[0]).get(
        "summary"
    )
    rewrite_question_dir = None
    if rewrite_summary_rel:
        rewrite_question_dir = (
            Path(formal_package) / Path(rewrite_summary_rel).parent / "questions"
        )
    questions = annotation.get("questions") or {}
    cases: list[dict[str, Any]] = []
    for question_id, title, note in REPRESENTATIVE_CASES:
        record = next(
            rec
            for rec in report.get("question_results") or []
            if rec.get("question_id") == question_id
        )
        reviewed_pool = (
            (questions.get(question_id) or {}).get("reviewed_pool") or {}
        )
        ideal_by_facet: dict[str, list[str]] = {}
        for chunk_id, facets in reviewed_pool.items():
            for facet in facets:
                ideal_by_facet.setdefault(str(facet), []).append(str(chunk_id))
        ideal_by_facet = {
            facet: sorted(chunks)
            for facet, chunks in sorted(ideal_by_facet.items())
        }
        ideal_ids = sorted(
            {chunk_id for chunks in ideal_by_facet.values() for chunk_id in chunks}
        )
        required_facets = list(record.get("required_facets") or [])
        config_ranks: dict[str, Any] = {}
        for label in EXPECTED_CONFIG_LABELS:
            run_id = label_to_run[label]
            ranking = _load_question_ranking(
                formal_package, run_id, question_id
            )
            candidate_rank = {
                chunk_id: (
                    ranking["candidate_ids"].index(chunk_id) + 1
                    if chunk_id in ranking["candidate_ids"]
                    else None
                )
                for chunk_id in ideal_ids
            }
            order_rank = {
                chunk_id: (
                    ranking["ranking_order_ids"].index(chunk_id) + 1
                    if chunk_id in ranking["ranking_order_ids"]
                    else None
                )
                for chunk_id in ideal_ids
            }
            ranked_record = next(
                rec
                for rec in records_by_label[label]
                if str(rec.get("question_id")) == question_id
            )
            complete_rank = first_complete_rank(
                ranking["ranking_order_ids"],
                reviewed_pool,
                required_facets,
            )
            config_ranks[label] = {
                "run_id": run_id,
                "scoring_status": ranked_record.get("scoring_status"),
                "complete_evidence_hit_at_5": ranked_record.get(
                    "complete_evidence_hit_at_5"
                ),
                "facet_recall_at_5": ranked_record.get("facet_recall_at_5"),
                "facet_recall_at_20": ranked_record.get("facet_recall_at_20"),
                "ndcg_at_5": ranked_record.get("ndcg_at_5"),
                "complete_hit_rank_ranking_order": complete_rank,
                "candidate_rank_by_chunk": candidate_rank,
                "ranking_order_rank_by_chunk": order_rank,
                "final_top5_ids": ranking["final_top5_ids"],
            }
        rewrite_info: dict[str, Any] | None = None
        if rewrite_question_dir is not None:
            rewrite_path = rewrite_question_dir / f"{question_id}.json"
            if rewrite_path.is_file():
                rewrite = _read_json(rewrite_path, "T11 P2 改写快照")
                rewrite_info = {
                    "visible_question": (
                        rewrite.get("visible_input") or {}
                    ).get("question"),
                    "rewritten_query": rewrite.get("query"),
                    "prompt_version": rewrite.get("prompt_version"),
                    "prompt_sha256": rewrite.get("prompt_sha256"),
                    "model": rewrite.get("model"),
                    "note": REWRITE_DEGENERATION_CASES.get(question_id),
                }
        cases.append(
            {
                "question_id": question_id,
                "title": title,
                "note": note,
                "question": record.get("question"),
                "required_facets": required_facets,
                "ideal_chunks_by_facet": ideal_by_facet,
                "seed_facet_evidence": copy.deepcopy(
                    record.get("facet_evidence") or {}
                ),
                "rewrite": rewrite_info,
                "config_ranks": config_ranks,
            }
        )
    return cases


def _build_selection_analysis(
    formal_bundle: Mapping[str, Any],
    label_info: Mapping[str, Any],
    bank_info: Mapping[str, Any],
    corpus_snapshot: Mapping[str, Any],
    observed_hashes: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    report = formal_bundle["report"]
    analysis = formal_bundle["analysis"]
    annotation = formal_bundle["annotation"]
    configs = analysis.get("configs") or []
    config_by_label = {config["label"]: config for config in configs}

    failure_registry, failure_summary, failure_totals = classify_failures(
        report,
        annotation,
        analysis.get("card_2_union_diagnostic") or {},
    )

    config_rows: list[dict[str, Any]] = []
    for config in configs:
        label = str(config["label"])
        metrics = config.get("metrics") or {}
        hit_rate = metrics.get("complete_evidence_hit_at_5")
        hit_count = (
            round(float(hit_rate) * 60) if hit_rate is not None else None
        )
        cache_info = (analysis.get("card_3_cache") or {}).get(label) or {}
        config_rows.append(
            {
                "label": label,
                "run_id": config.get("run_id"),
                "run_version": config.get("run_version"),
                "protocol": config.get("protocol"),
                "method": config.get("method"),
                "rerank_enabled": config.get("rerank_enabled"),
                "planned": config.get("planned"),
                "valid_count": config.get("valid_count"),
                "completed": config.get("completed"),
                "completed_empty": config.get("completed_empty"),
                "failed": config.get("failed"),
                "scoring_status_counts": config.get(
                    "scoring_status_counts"
                ),
                "complete_evidence_hit_at_5_count": hit_count,
                "complete_evidence_hit_at_5_denominator": 60,
                "metrics": metrics,
                "latency_ms": config.get("latency_ms"),
                "stage_timings_ms": config.get("stage_timings_ms"),
                "cost_usd": config.get("cost_usd"),
                "resources": {
                    "peak_memory_mb": (config.get("resources") or {}).get(
                        "peak_memory_mb"
                    ),
                    "index_size_bytes": (config.get("resources") or {}).get(
                        "index_size_bytes"
                    ),
                    "build_elapsed_ms": (config.get("resources") or {}).get(
                        "build_elapsed_ms"
                    ),
                },
                "rerank": config.get("rerank"),
                "rerank_model": config.get("rerank_model"),
                "cache": cache_info,
                "failure_counts": failure_summary[label],
            }
        )

    pair_specs = [
        ("rewrite", left, right)
        for left, right in (
            ("P1-B", "P2-B"),
            ("P1-D", "P2-D"),
            ("P1-H", "P2-H"),
            ("P1-BR", "P2-BR"),
            ("P1-DR", "P2-DR"),
            ("P1-HR", "P2-HR"),
        )
    ]
    pair_specs.extend(
        ("recall_method", left, right)
        for protocol in ("P1", "P2")
        for left, right in (
            (f"{protocol}-B", f"{protocol}-D"),
            (f"{protocol}-D", f"{protocol}-H"),
            (f"{protocol}-B", f"{protocol}-H"),
            (f"{protocol}-BR", f"{protocol}-DR"),
            (f"{protocol}-DR", f"{protocol}-HR"),
            (f"{protocol}-BR", f"{protocol}-HR"),
        )
    )
    pair_specs.extend(
        ("rerank_same_candidates", base, base + "R")
        for base in ("P1-B", "P1-D", "P1-H", "P2-B", "P2-D", "P2-H")
    )
    pair_specs.extend(
        ("selected_frozen", left, right)
        for left, right in (
            ("P1-B", "P1-DR"),
            ("P1-B", "P2-H"),
            ("P1-B", "P2-HR"),
            ("P1-DR", "P2-H"),
            ("P1-DR", "P2-HR"),
            ("P2-H", "P2-HR"),
            ("P1-DR", "P1-HR"),
            ("P2-DR", "P2-HR"),
        )
    )
    seen_pairs: set[tuple[str, str]] = set()
    key_pairs: list[dict[str, Any]] = []
    for category, left, right in pair_specs:
        if (left, right) in seen_pairs:
            continue
        seen_pairs.add((left, right))
        pair = _extract_pair_summary(report, left, right)
        pair["category"] = category
        key_pairs.append(pair)

    union = analysis.get("card_2_union_diagnostic") or {}
    recall_fusion = {
        protocol: {
            "counts": (union.get(protocol) or {}).get("counts"),
            "questions": (union.get(protocol) or {}).get("questions"),
            "union_size": (union.get(protocol) or {}).get("union_size"),
        }
        for protocol in ("P1", "P2")
    }

    representative = _build_representative_cases(
        formal_bundle["package_dir"],
        report,
        annotation,
        formal_bundle["records_by_label"],
        formal_bundle["manifest"],
    )

    cache_summary = analysis.get("card_3_cache") or {}
    pair_lookup = {(item["left"], item["right"]): item for item in key_pairs}
    hit_counts = {
        row["label"]: row["complete_evidence_hit_at_5_count"]
        for row in config_rows
    }
    alt_vs_default = pair_lookup[("P1-DR", "P2-HR")]
    default_vs_direct = pair_lookup[("P2-H", "P2-HR")]
    rerank_pairs = [
        item
        for item in key_pairs
        if item["category"] == "rerank_same_candidates"
    ]
    selected = copy.deepcopy(list(SELECTED_CONFIGS))
    selection_decision = {
        "default_candidate": "P2-HR",
        "baseline": "P1-B",
        "low_rewrite_alternative": "P1-DR",
        "direct_control": "P2-H",
        "selected_configs": selected,
        "primary_metric": "complete_evidence_hit_at_5",
        "secondary_metrics": [
            "facet_recall_at_5",
            "facet_recall_at_20",
            "ndcg_at_5",
            "first_complete_rank_ranking_order",
            "latency_ms",
            "peak_memory_mb",
            "index_size_bytes",
            "cache_condition",
            "failure_cause",
        ],
        "selection_reason": [
            (
                f"主指标 Complete Evidence Hit@5：P2-HR 为 "
                f"{hit_counts['P2-HR']}/60，P1-DR 为 "
                f"{hit_counts['P1-DR']}/60，P2-H 为 "
                f"{hit_counts['P2-H']}/60，P1-B 为 "
                f"{hit_counts['P1-B']}/60；P2-HR 为开发集最高。"
            ),
            (
                "六组同候选重排配对均无丢失题（新增 6～11 题），"
                "Facet Recall@20 差均为 0；重排只改排序，不补回缺失候选。"
            ),
            (
                f"P1-DR→P2-HR 新增 {alt_vs_default['gained_count']}、"
                f"持平 {alt_vs_default['tied_count']}、丢失 "
                f"{alt_vs_default['lost_count']} 题；"
                f"R@5 差 {alt_vs_default['mean_delta']['facet_recall_at_5']:+.4f}，"
                f"R@20 差 {alt_vs_default['mean_delta']['facet_recall_at_20']:+.4f}，"
                f"nDCG@5 差 {alt_vs_default['mean_delta']['ndcg_at_5']:+.4f}。"
                "P2-HR 并非在所有指标上支配 P1-DR，因此保留 P1-DR 作低改写备选，"
                "等待 T13 独立验证。"
            ),
            (
                f"P2-H→P2-HR 同候选新增 {default_vs_direct['gained_count']}、"
                f"丢失 {default_vs_direct['lost_count']} 题，"
                "是独立验证中的重排对照。"
            ),
            (
                "P1-B 是最简 BM25 基线；P1-DR 不使用改写；"
                "P2-H 与 P2-HR 共用同一 P2 快照与同一 Hybrid 前 20 候选，"
                "用于检查改写协议与重排的联合效果及重排单独配对效果。"
            ),
            (
                "所有配置 cost_usd.total=null（本地离线 CPU，无 API 单价记录），"
                "build_elapsed_ms 缺失；重排缓存条件不同，不能直接横比其他组延迟。"
            ),
            (
                "重排组的缓存复用与实际推理耗时按 warm_hit、cold_fill、"
                "partial_fill 分列在 cache_summary；T11 六组共用 fill 缓存，"
                "不能直接用端到端 P50/P95 横比冷/热条件。"
            ),
        ],
        "rerank_decision": {
            "enabled_for_t13": True,
            "frozen_rerank_configs": ["P1-DR", "P2-HR"],
            "same_candidate_gain_range": [
                min(item["gained_count"] for item in rerank_pairs),
                max(item["gained_count"] for item in rerank_pairs),
            ],
            "same_candidate_lost_total": sum(
                item["lost_count"] for item in rerank_pairs
            ),
            "same_candidate_pairs": [
                {
                    "left": item["left"],
                    "right": item["right"],
                    "gained_count": item["gained_count"],
                    "tied_count": item["tied_count"],
                    "lost_count": item["lost_count"],
                    "facet_recall_at_20_delta": item["mean_delta"][
                        "facet_recall_at_20"
                    ],
                }
                for item in rerank_pairs
            ],
            "rationale": (
                "同候选重排配对全部净增且丢失 0；接受更高的冷填充成本，"
                "但必须按缓存条件分别报告延迟。"
            ),
        },
        "not_frozen_to_t13": {
            "labels": [
                label
                for label in EXPECTED_CONFIG_LABELS
                if label not in {item["label"] for item in selected}
            ],
            "reason": (
                "其余开发集配置保留为消融参照；只为 T13 冻结四个计分配置，"
                "避免扩大验证预算与多重比较；P1-D 仅作为 P1-DR 的来源运行。"
            ),
        },
        "acceptable_extra_latency": {
            "warm_hit_online_p95_target_ms": 2000,
            "warm_hit_reference": (
                "T11 P2-HR 暖缓存在线 P95 1,134.15 ms，P1-HR 1,179.28 ms；"
                "目标 ≤ 2,000 ms。"
            ),
            "cold_fill_target_ms": 16000,
            "cold_fill_reference": (
                "T11 未直接测得 Hybrid 冷缓存；P2-BR（BM25+重排）冷填充 "
                "在线 P95 15,614.32 ms。T13 的冷填充目标 ≤ 16,000 ms，"
                "超出时如实记录，不事后调参掩盖。"
            ),
            "local_offline_cost_usd": None,
            "cost_note": (
                "全为本地 CPU 离线推理，无 API 账单；cost_usd.total=null，"
                "不能把缺失写成 0 成本。"
            ),
        },
    }

    analysis_body = {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": SELECTION_ANALYSIS_VERSION,
        "stage": "dev",
        "report_id": report.get("report_id"),
        "report_version": report.get("report_version"),
        "annotation": report.get("annotation"),
        "inputs": {
            "formal_evidence": {
                "manifest_path": _artifact_path(
                    formal_bundle["manifest_path"]
                ),
                "manifest_sha256": formal_bundle["manifest_sha256"],
                "manifest_bytes": formal_bundle["manifest_bytes"],
                "report_path": _artifact_path(
                    formal_bundle["report_path"]
                ),
                "report_sha256": formal_bundle["report_sha256"],
                "report_bytes": formal_bundle["report_bytes"],
                "package_version": formal_bundle["manifest"].get(
                    "package_version"
                ),
                "file_count": formal_bundle["verification"].get(
                    "file_count"
                ),
                "total_bytes": formal_bundle["verification"].get(
                    "total_bytes"
                ),
                "question_count": 60,
                "run_count": 12,
                "record_count": 720,
                "pair_comparison_count": 66,
                "expected_report_id": EXPECTED_REPORT_ID,
                "replayed_report_id": formal_bundle["verification"].get(
                    "actual_report_id"
                ),
                "t11_card_analysis": formal_bundle["analysis_record"],
            },
            "label_freeze": {
                "root": _artifact_path(label_info["root"]),
                "manifest_sha256": label_info["manifest_sha256"],
                "quality_report_sha256": label_info["quality_sha256"],
                "freeze_id": EXPECTED_FREEZE_ID,
                "annotation_version": 2,
                "pool_version": label_info["manifest"].get(
                    "pool_version"
                ),
                "review_rule_version": (
                    label_info["manifest"].get("source_versions") or {}
                ).get("review_rule_version"),
                "summary": label_info["summary"],
                "acceptance": label_info["acceptance"],
                "limitations": label_info["limitations"],
            },
            "question_bank": {
                "manifest_sha256": bank_info["manifest_sha256"],
                "bank_version": bank_info["bank_version"],
                "dev": bank_info["dev"],
                "val": bank_info["val"],
                "dev_val_paper_sets_disjoint": bank_info[
                    "dev_val_paper_sets_disjoint"
                ],
                "val_target_papers_subset_of_corpus": bank_info[
                    "val_target_papers_subset_of_corpus"
                ],
            },
            "corpus": {
                "fingerprint_sha256": corpus_snapshot[
                    "fingerprint_sha256"
                ],
                "paper_count": corpus_snapshot["paper_count"],
                "chunk_count": corpus_snapshot["chunk_count"],
                "chunk_policy": corpus_snapshot["chunk_policy"],
                "source_files": corpus_snapshot["source_files"],
                "text_tree": corpus_snapshot["text_tree"],
                "line_ending_note": corpus_snapshot["line_ending_note"],
            },
        },
        "configs": config_rows,
        "key_pairs": key_pairs,
        "recall_and_fusion": recall_fusion,
        "failure_taxonomy": FAILURE_CAUSE_POLICY,
        "failure_summary": failure_summary,
        "failure_totals": failure_totals,
        "failure_registry": failure_registry,
        "representative_cases": representative,
        "cache_summary": cache_summary,
        "selection_decision": selection_decision,
        "limitations": [
            "开发集包含 12 道既有探索题，不是全新未见样本。",
            (
                "冻结标注由 AI 逐项复核 2,761/2,761 与 AI 裁决完成；"
                "独立人工盲审 0、人工抽查 0，人机一致率无样本，"
                "不是人工真值。"
            ),
            (
                "T11 原始运行在主仓库 CRLF 工作区执行，部分摘要记录 CRLF "
                "原字节哈希；worktree 按 .gitattributes 为 LF。"
                "计划已核对 raw/LF/CRLF 等价并冻结规范 LF 摘要。"
            ),
            (
                "六组重排共用 fill 缓存，缓存条件不同，不能直接横比端到端延迟；"
                "T11 未直接测得 Hybrid 冷缓存。"
            ),
            (
                "所有配置 cost_usd.total=null、build_elapsed_ms 缺失；"
                "P1-B/P1-BR 有 10 条成功空结果。"
            ),
            (
                "开发集结果不能宣称统计显著或推广到未用题目；"
                "T13 必须使用 VAL-001～VAL-060 独立建池、复核、冻结并运行。"
            ),
        ],
        "validation_results_used": False,
        "val_rankings_or_labels_read": False,
    }
    analysis_id = canonical_sha256(analysis_body)
    payload = {
        **analysis_body,
        "analysis_id": analysis_id,
    }
    # 保持 analysis_id 在顶部字段后更易读，不改摘要口径。
    ordered = {
        "schema_version": payload["schema_version"],
        "analysis_version": payload["analysis_version"],
        "analysis_id": payload["analysis_id"],
        **{
            key: value
            for key, value in payload.items()
            if key not in {"schema_version", "analysis_version", "analysis_id"}
        },
    }
    return ordered


def _summaries_by_label(
    formal_package: Path,
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for run in manifest.get("runs") or []:
        label = str(run.get("config_label") or "")
        summary_rel = str(run.get("summary") or "")
        if label and summary_rel:
            result[label] = _read_json(
                formal_package / summary_rel, "T11 运行摘要"
            )
    return result


def _build_frozen_conditions(
    formal_package: Path,
    manifest: Mapping[str, Any],
    corpus_snapshot: Mapping[str, Any],
    config_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    summaries = _summaries_by_label(formal_package, manifest)
    for label in EXPECTED_CONFIG_LABELS:
        if label not in summaries:
            raise ValueError(f"T11 证据包缺少 {label} 的运行摘要")

    dense_summary = summaries["P1-D"]
    dense_model = dense_summary.get("model") or {}
    dense_index_version = dense_summary.get("index_version") or {}
    dense_file_sha = (dense_model.get("files") or {}).get(
        "model_int8.onnx"
    )
    dense_identity = {
        "model": dense_model.get("model"),
        "revision": dense_model.get("revision"),
        "model_int8_sha256": dense_file_sha,
        "pooling": dense_model.get("pooling"),
        "pooling_rule": dense_model.get("pooling_rule"),
        "dimension": dense_model.get("dimension"),
        "max_length": dense_model.get("max_length"),
        "truncation": dense_model.get("truncation"),
        "batch_size": dense_model.get("batch_size"),
        "index_type": "FAISS IndexFlatIP",
        "index_version": dense_index_version,
    }
    if dense_identity["model"] != EXPECTED_FROZEN["dense"]["model"]:
        raise ValueError("Dense 模型与冻结值不一致")
    if dense_identity["revision"] != EXPECTED_FROZEN["dense"]["revision"]:
        raise ValueError("Dense 模型修订与冻结值不一致")
    if dense_identity["model_int8_sha256"] != EXPECTED_FROZEN["dense"][
        "model_int8_sha256"
    ]:
        raise ValueError("Dense 模型权重摘要与冻结值不一致")
    if dense_identity["pooling"] != "CLS" or dense_identity["dimension"] != 1024:
        raise ValueError("Dense 池化或维度与冻结值不一致")
    if dense_identity["max_length"] != 8192:
        raise ValueError("Dense 最大长度与冻结值不一致")
    for key in (
        "version_sha256",
        "index_file_sha256",
        "dense_index_manifest_sha256",
        "dense_index_vector_sha256",
    ):
        if dense_index_version.get(key) != EXPECTED_FROZEN["dense"][key]:
            raise ValueError(f"Dense 索引 {key} 与冻结值不一致")

    hybrid_summary = summaries["P1-H"]
    hybrid_identity = {
        "rrf_k": hybrid_summary.get("rrf_k"),
        "candidate_depth": hybrid_summary.get("candidate_depth"),
        "final_depth": hybrid_summary.get("final_depth"),
        "tie_breaking": hybrid_summary.get("tie_breaking"),
    }
    for key, expected in EXPECTED_FROZEN["hybrid"].items():
        if hybrid_identity.get(key) != expected:
            raise ValueError(f"Hybrid 参数 {key} 与冻结值不一致")

    reranker_summaries = [
        summaries[label]
        for label in ("P1-DR", "P1-HR", "P2-DR", "P2-HR")
    ]
    rerank_identities = [
        copy.deepcopy(summary.get("reranker") or {})
        for summary in reranker_summaries
    ]
    if not rerank_identities[0] or any(
        canonical_sha256(item) != canonical_sha256(rerank_identities[0])
        for item in rerank_identities[1:]
    ):
        raise ValueError("T11 重排组模型身份不一致")
    reranker = rerank_identities[0]
    model_file = (reranker.get("files") or {}).get("onnx/model_int8.onnx") or {}
    rerank_identity = {
        "model": reranker.get("model"),
        "conversion_repository": reranker.get("conversion_repository"),
        "revision": reranker.get("revision"),
        "precision": reranker.get("precision"),
        "model_file": {
            "path": "onnx/model_int8.onnx",
            "size": model_file.get("size"),
            "sha256": model_file.get("sha256"),
        },
        "batch_size": reranker.get("batch_size"),
        "max_length": reranker.get("max_length"),
        "threads": reranker.get("threads"),
        "input_format": reranker.get("input_format"),
        "truncation": reranker.get("truncation"),
        "onnxruntime": reranker.get("onnxruntime"),
        "tokenizers": reranker.get("tokenizers"),
        "inputs": reranker.get("inputs"),
        "outputs": reranker.get("outputs"),
        "score_semantics": reranker.get("score_semantics"),
        "ranking_rule": (
            "仅重排已有前20候选；原始分数降序；同分保持原候选顺序；取前5；"
            "不做 MMR 或语义去重。"
        ),
    }
    for key, expected in (
        ("model", EXPECTED_FROZEN["rerank"]["model"]),
        (
            "conversion_repository",
            EXPECTED_FROZEN["rerank"]["conversion_repository"],
        ),
        ("revision", EXPECTED_FROZEN["rerank"]["revision"]),
        ("precision", EXPECTED_FROZEN["rerank"]["precision"]),
        ("batch_size", EXPECTED_FROZEN["rerank"]["batch_size"]),
        ("max_length", EXPECTED_FROZEN["rerank"]["max_length"]),
        ("threads", EXPECTED_FROZEN["rerank"]["threads"]),
        ("input_format", EXPECTED_FROZEN["rerank"]["input_format"]),
        ("truncation", EXPECTED_FROZEN["rerank"]["truncation"]),
        ("onnxruntime", EXPECTED_FROZEN["rerank"]["onnxruntime"]),
        ("tokenizers", EXPECTED_FROZEN["rerank"]["tokenizers"]),
    ):
        if rerank_identity.get(key) != expected:
            raise ValueError(f"重排参数 {key} 与冻结值不一致")
    if model_file.get("sha256") != EXPECTED_FROZEN["rerank"][
        "model_file_sha256"
    ]:
        raise ValueError("重排模型权重摘要与冻结值不一致")

    rewrite_entries = manifest.get("rewrites") or []
    rewrite_summary_rel = (
        rewrite_entries[0].get("summary") if rewrite_entries else None
    )
    if not rewrite_summary_rel:
        raise ValueError("T11 证据包缺少 P2 改写摘要路径")
    rewrite_summary = _read_json(
        Path(formal_package) / str(rewrite_summary_rel),
        "T11 P2 改写摘要",
    )
    rewrite_model = rewrite_summary.get("model") or {}
    rewrite_identity = {
        "model": rewrite_model.get("model") or rewrite_summary.get("model"),
        "revision": rewrite_model.get("revision"),
        "precision": rewrite_model.get("precision"),
        "prompt_version": rewrite_model.get("prompt_version"),
        "prompt_sha256": rewrite_model.get("prompt_sha256"),
        "provider_name": rewrite_model.get("provider_name"),
        "intra_op_num_threads": rewrite_model.get("intra_op_num_threads"),
        "inter_op_num_threads": rewrite_model.get("inter_op_num_threads"),
        "max_input_tokens": rewrite_model.get("max_input_tokens"),
        "max_new_tokens": rewrite_model.get("max_new_tokens"),
        "decoder_strategy": rewrite_model.get("decoder_strategy"),
        "truncation": rewrite_model.get("truncation"),
        "prompt_visibility": (
            "只允许用户当前问题与 history；排除 standalone_query、paper_ids、"
            "facets、evidence、annotation 与 ranking；保留误写。"
        ),
        "snapshot_sharing": (
            "每题只生成一次 P2 快照，P2-H 与 P2-HR 共用同一快照。"
        ),
    }
    for key, expected in EXPECTED_FROZEN["rewrite"].items():
        actual_key = "model" if key == "model" else key
        if rewrite_identity.get(actual_key) != expected:
            raise ValueError(f"改写参数 {key} 与冻结值不一致")
    if rewrite_summary.get("run_id") != (
        manifest.get("rewrite_run_ids") or [None]
    )[0]:
        raise ValueError("改写摘要 run_id 与证据包清单不一致")

    cache_values = {
        label: copy.deepcopy(summaries[label].get("cache") or {})
        for label in ("P1-DR", "P1-HR", "P2-DR", "P2-HR")
    }
    if any(
        item.get("mode") != "fill" for item in cache_values.values()
    ):
        raise ValueError("T11 重排缓存模式不是 fill")

    index_sizes: dict[str, set[int]] = defaultdict(set)
    for row in config_rows:
        method = str(row.get("method") or "").removesuffix("_rerank")
        size = (row.get("resources") or {}).get("index_size_bytes")
        if size is not None:
            index_sizes[method].add(int(size))
    if any(len(values) != 1 for values in index_sizes.values()):
        raise ValueError("同一检索方法的索引大小不一致")
    index_size_map = {
        method: next(iter(values))
        for method, values in index_sizes.items()
    }

    runtime = summaries["P1-B"].get("runtime") or {}
    source_files_by_role = {
        str(item["role"]): item for item in corpus_snapshot["source_files"]
    }
    bm25_manifest_record = source_files_by_role["bm25_manifest"]
    return {
        "corpus": {
            "paper_count": corpus_snapshot["paper_count"],
            "chunk_count": corpus_snapshot["chunk_count"],
            "chunk_policy": corpus_snapshot["chunk_policy"],
            "fingerprint_sha256": corpus_snapshot["fingerprint_sha256"],
            "source_files": corpus_snapshot["source_files"],
            "text_tree": corpus_snapshot["text_tree"],
            "line_ending_note": corpus_snapshot["line_ending_note"],
        },
        "query_protocols": {
            "P1": {
                "query_source": "standalone_query",
                "rewrite": None,
                "note": "直接使用冻结题目独立查询，不自动改写。",
            },
            "P2": rewrite_identity,
        },
        "bm25": {
            "config": "configs/bm25.json",
            "index_backend": "sqlite_fts5",
            "tokenizer": "unicode61",
            "remove_diacritics": 1,
            "k1": 1.2,
            "b": 0.75,
            "idf_floor": 1e-6,
            "query_composition": {
                "operator": "OR",
                "quote_tokens": True,
                "deduplicate": True,
                "deduplicate_order": "first occurrence preserved",
            },
            "ranking_rule": "score desc; chunk_id asc",
            "index_size_bytes": index_size_map.get("bm25"),
            "index_manifest_sha256": bm25_manifest_record[
                "canonical_lf_sha256"
            ],
            "index_manifest_t11_observed_sha256": bm25_manifest_record[
                "t11_observed_sha256"
            ],
            "index_manifest_matched_variants": bm25_manifest_record[
                "matched_variants"
            ],
        },
        "dense": {
            **dense_identity,
            "index_size_bytes": index_size_map.get("dense"),
            "score_semantics": "FAISS IndexFlatIP 内积分数，越高越相似",
        },
        "hybrid": {
            **hybrid_identity,
            "channels": ["bm25_top20", "dense_top20"],
            "weights": "等权",
            "candidate_rule": (
                "两路各取前20；每路每块只记首次名次；"
                "RRF 分数 = Σ 1/(60 + rank)；按 tie_breaking 排序后保留前20。"
            ),
            "index_size_bytes": index_size_map.get("hybrid"),
            "note": (
                "Hybrid 多出的收益是 BM25+Dense+RRF 组合与当前固定协议的结果，"
                "不能单独归因于 RRF 或关键词。"
            ),
        },
        "rerank": {
            **rerank_identity,
            "cache": {
                "t11_mode": "fill",
                "t11_shared_by": ["P1-BR", "P1-DR", "P1-HR", "P2-BR", "P2-DR", "P2-HR"],
                "t13_plan_mode": "fill",
                "t13_plan_cache_dir": "runs/t13/cache/rerank",
                "t13_cache_isolation": (
                    "T13 使用独立缓存目录，不复用 T11 缓存；"
                    "按题记录 cold_fill / partial_fill / warm_hit / not_applicable。"
                ),
                "latency_rule": (
                    "端到端延迟只在相同缓存条件下比较；"
                    "不得拿 T11 共享缓存延迟横比冷/热配置。"
                ),
            },
        },
        "environment": {
            "python": "3.11.15",
            "hardware": runtime.get("hardware"),
            "onnxruntime": "1.32.0",
            "tokenizers": "1.0.0",
            "dependencies_note": (
                "沿用项目 .venv 与 requirements-dev.txt，不新增全局环境。"
            ),
        },
        "cost_and_budget": {
            "t11_cost_usd": None,
            "t11_build_elapsed_ms": None,
            "t13_api_cost": "local offline; cost_usd.total=null",
            "t13_planned_scored_combinations": 240,
            "t13_planned_execution_outputs_if_counting_support": 300,
            "t13_support_run_note": (
                "P1-D 是 P1-DR 的 Dense 直接检索来源，计划 60 条支持运行，"
                "不计入 T13 的四个计分配置；若把支持运行计入逐题执行输出，"
                "总计 240+60=300 条，但计分组合仍为 240。"
            ),
            "t13_support_runs": [
                {
                    "label": "P1-D",
                    "question_count": 60,
                    "role": "P1-DR 的 Dense 直接检索来源，不计入四个计分配置",
                }
            ],
            "t13_max_requested_rerank_pairs": 2400,
            "t13_max_requested_rerank_pairs_note": (
                "2 个重排配置（P1-DR、P2-HR）× 60 题 × 每题最多 20 个候选"
                "= 2,400 个请求重排题块对；实际计费题块对取决于缓存与空结果。"
            ),
        },
    }


def _build_t13_card(
    bank_info: Mapping[str, Any],
) -> dict[str, Any]:
    selected_labels = [item["label"] for item in SELECTED_CONFIGS]
    return {
        "card_id": "T13-2026-12-22-v1",
        "card_version": "T13-2026-12-22-v1",
        "status": "frozen_not_run",
        "question_split": "val",
        "question_range": "VAL-001～VAL-060",
        "question_count": 60,
        "config_count": 4,
        "planned_scored_combinations": 240,
        "planned_support_runs": 60,
        "planned_execution_outputs_if_counting_support": 300,
        "planned_execution_outputs_note": (
            "四个计分配置为 60×4=240 个计分组合；P1-D 另作 P1-DR 的 "
            "Dense 直接检索来源运行 60 题，不计分。若把支持运行计入逐题输出，"
            "总执行输出为 300 条，但 T13 计分组合仍为 240。"
        ),
        "selected_configs": copy.deepcopy(list(SELECTED_CONFIGS)),
        "support_runs": [
            {
                "label": "P1-D",
                "role": "P1-DR 的 Dense 直接检索来源；不计分",
                "question_count": 60,
            }
        ],
        "frozen_configurations": {
            "P1-B": {
                "protocol": "P1",
                "retrieval": "bm25",
                "rerank": False,
                "source_run": None,
            },
            "P1-DR": {
                "protocol": "P1",
                "retrieval": "dense",
                "rerank": True,
                "source_run": "P1-D",
            },
            "P2-H": {
                "protocol": "P2",
                "retrieval": "hybrid",
                "rerank": False,
                "source_run": None,
            },
            "P2-HR": {
                "protocol": "P2",
                "retrieval": "hybrid",
                "rerank": True,
                "source_run": "P2-H",
            },
        },
        "problem": (
            "在未使用的 60 道 VAL 题（VAL-001～VAL-060）上，"
            "检验冻结的 P1-B 基线、P1-DR 低改写备选、P2-H 直接对照与 P2-HR "
            "默认候选，在独立 VAL 候选池与 AI 标注冻结口径下是否保持开发集结论。"
        ),
        "control_and_treatment": (
            "P2-H 与 P2-HR 使用同一 P2 改写快照和同一 Hybrid 前 20 候选，"
            "只改变是否启用固定重排；P1-B 为 BM25 基线；"
            "P1-DR 与 P2-HR 比较的是改写+Hybrid+重排组合与无改写+Dense+重排。"
        ),
        "single_changed_choice": (
            "唯一预先声明为纯开关配对的是 P2-H→P2-HR：只改重排开/关；"
            "其余配对同时改变协议/检索/融合/重排中的多个成分，不能归因为单一组件。"
        ),
        "fixed_conditions_ref": "frozen_conditions",
        "common_valid_rule": (
            "计划每配置 60 题；completed 或 completed_empty 且评分状态为 "
            "scored/scored_empty 计入有效；失败与待补不删题、不冒充有效；"
            "配对仅用共同有效题，并报告未配对原因。"
        ),
        "primary_metric": "Complete Evidence Hit@5",
        "primary_denominator": 60,
        "secondary_metrics": [
            "Facet Recall@5",
            "Facet Recall@20",
            "nDCG@5",
            "first_complete_rank（按实际排序顺序）",
            "在线延迟 P50/P95",
            "峰值内存",
            "索引字节",
            "缓存条件与实际重排推理耗时",
            "失败主因与证据次因",
        ],
        "pairing_family": [
            {"left": "P1-B", "right": "P1-DR"},
            {"left": "P1-B", "right": "P2-H"},
            {"left": "P1-B", "right": "P2-HR"},
            {"left": "P1-DR", "right": "P2-H"},
            {"left": "P1-DR", "right": "P2-HR"},
            {"left": "P2-H", "right": "P2-HR"},
        ],
        "annotation_plan": (
            "只用 VAL 题及对应排名建立独立候选池；按 evidence-review-v1 做全量 AI "
            "逐项复核、争议裁决、冻结与统一评分；不得复用 DEV 标注；"
            "报告实际 AI 量、人工量（当前独立人工盲审 0）与无样本项。"
        ),
        "expected_evidence": [
            "四个配置各 60 题的计划/有效/失败/空结果与四项指标。",
            "六对配对的新增/持平/丢失题号与指标差，尤其 P2-H→P2-HR 重排配对。",
            "按缓存条件分列的延迟、实际重排推理耗时、峰值内存与索引字节。",
            "逐失败题的主因、证据次因与原文/排名回查。",
            "开发集到验证集的同题/同配置变化与限制，不做显著性宣称。",
        ],
        "allowed_conclusions": [
            "在固定 VAL-001～VAL-060 与冻结 AI 标注口径下，四个配置的检索表现与配对变化。",
            "开发集与验证集之间的描述性变化、失败类型和成本/缓存边界。",
            "若某配置在验证集未复现开发集优势，如实报告并保留失败案例。",
        ],
        "forbidden_conclusions": [
            "不能把 AI 标注或用户授权写成独立人工盲审或人工真值。",
            "不能宣称统计显著、普遍优于其他检索模型或任意翻译模型。",
            "不能把 Hybrid 组合收益单独归因于 RRF、关键词或 Dense。",
            "不能把开发集结果或单题最高分当成已泛化结论。",
            "不能声称生成回答质量；本轮只评价检索证据。",
            "不能用 VAL 反馈调参后仍称独立验证；若调参，另立探索性版本。",
            "不能拿 T11 共享缓存延迟或未测得的 Hybrid 冷缓存冒充 T13 实测。",
        ],
        "planned_paths": {
            "raw_run_root": "runs/t13",
            "rewrite_dir": "runs/t13/rewrites",
            "retrieval_dir": "runs/t13/retrieval",
            "rerank_dir": "runs/t13/rerank",
            "cache_dir": "runs/t13/cache/rerank",
            "formal_package": "data/retrieval/formal-val-v1",
            "report_dir": "data/retrieval/reports/",
            "exists_at_freeze": False,
        },
        "run_commands": {
            "note": (
                "以下是从项目根目录执行的 T13 命令模板，尚未运行；"
                "VAL 尚未读取。正式运行前先确认 runs/t13 为空并固定同一代码版本。"
                "代码块中的 for /d %D 是交互式 cmd 写法，另存 .bat 时改为 %%D；"
                "请在同一 cmd 窗口按段执行以保留环境变量。"
            ),
            "prechecks": [
                "cd /d .",
                'chcp 65001 >nul',
                'set "PY=.venv\\Scripts\\python.exe"',
                '"%PY%" -X utf8 -m myagent questions validate --split val',
                '"%PY%" -X utf8 -m myagent chunks check',
            ],
            "setup": [
                'if exist "runs\\t13" (echo [错误] runs\\t13 已存在，请先核对来源 & pause & exit)',
                'if not exist "runs\\t13" mkdir "runs\\t13"',
            ],
            "rewrite": [
                '"%PY%" -X utf8 -m myagent rewrite-batch --backend local-onnx '
                "--questions-dir data/retrieval --split val "
                "--from-id VAL-001 --to-id VAL-060 "
                "--output-dir runs/t13/rewrites "
                "--model-dir models/opus-mt-zh-en "
                "--threads 4 --max-input-tokens 256 --max-new-tokens 64",
            ],
            "rewrite_discovery": [
                'set "REWRITE_COUNT=0"',
                'set "REWRITE_RUN="',
                'for /d %D in ("runs\\t13\\rewrites\\p2-rewrite-*") do set /a REWRITE_COUNT+=1 >nul & set "REWRITE_RUN=%D"',
                'if not "%REWRITE_COUNT%"=="1" (echo [错误] 应有且仅有一个 P2 改写批次 & pause & exit)',
                'if not exist "%REWRITE_RUN%\\summary.json" (echo [错误] P2 改写批次缺少 summary.json & pause & exit)',
            ],
            "retrieval": [
                '"%PY%" -X utf8 -m myagent retrieve-batch '
                "--questions-dir data/retrieval/val --split val "
                "--from-id VAL-001 --to-id VAL-060 "
                "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
                "--chunk-config configs/chunking.json "
                "--metadata reference/corpus/papers_meta.jsonl "
                "--text-dir reference/corpus/papers/text "
                "--config configs/bm25.json --index corpus/bm25.sqlite "
                "--index-manifest corpus/bm25_manifest.json --protocol P1 "
                "--method bm25 --output-dir runs/t13/retrieval/p1-b",
                '"%PY%" -X utf8 -m myagent retrieve-batch '
                "--questions-dir data/retrieval/val --split val "
                "--from-id VAL-001 --to-id VAL-060 "
                "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
                "--chunk-config configs/chunking.json "
                "--metadata reference/corpus/papers_meta.jsonl "
                "--text-dir reference/corpus/papers/text "
                "--config configs/bm25.json --index corpus/bm25.sqlite "
                "--index-manifest corpus/bm25_manifest.json "
                "--dense-dir .cache/dense --model-dir models/bge-m3 "
                "--protocol P1 --method dense --output-dir runs/t13/retrieval/p1-d",
                '"%PY%" -X utf8 -m myagent retrieve-batch '
                "--questions-dir data/retrieval/val --split val "
                "--from-id VAL-001 --to-id VAL-060 "
                "--chunks corpus/chunks.jsonl --chunks-manifest corpus/manifest.json "
                "--chunk-config configs/chunking.json "
                "--metadata reference/corpus/papers_meta.jsonl "
                "--text-dir reference/corpus/papers/text "
                "--config configs/bm25.json --index corpus/bm25.sqlite "
                "--index-manifest corpus/bm25_manifest.json "
                "--dense-dir .cache/dense --model-dir models/bge-m3 "
                '--protocol P2 --rewrite-run-dir "%REWRITE_RUN%" '
                "--method hybrid --output-dir runs/t13/retrieval/p2-h",
            ],
            "source_discovery": [
                'set "N=0"',
                'set "SRC_P1_D="',
                'for /d %D in ("runs\\t13\\retrieval\\p1-d\\*") do set /a N+=1 >nul & set "SRC_P1_D=%D"',
                'if not "%N%"=="1" (echo [错误] P1-D 需要且仅需要一个来源 & pause & exit)',
                'if not exist "%SRC_P1_D%\\summary.json" (echo [错误] P1-D 来源缺少 summary.json & pause & exit)',
                'set "N=0"',
                'set "SRC_P2_H="',
                'for /d %D in ("runs\\t13\\retrieval\\p2-h\\*") do set /a N+=1 >nul & set "SRC_P2_H=%D"',
                'if not "%N%"=="1" (echo [错误] P2-H 需要且仅需要一个来源 & pause & exit)',
                'if not exist "%SRC_P2_H%\\summary.json" (echo [错误] P2-H 来源缺少 summary.json & pause & exit)',
            ],
            "rerank": [
                '"%PY%" -X utf8 -m myagent rerank-batch '
                "--cache-dir runs/t13/cache/rerank --cache-mode fill "
                "--model-dir models/bge-reranker-v2-m3 --precision int8 "
                "--batch-size 1 --max-length 1024 --threads 4 "
                "--chunks corpus/chunks.jsonl --from-id VAL-001 --to-id VAL-060 "
                '--run "%SRC_P1_D%" '
                "--output-dir runs/t13/rerank/p1-dr",
                '"%PY%" -X utf8 -m myagent rerank-batch '
                "--cache-dir runs/t13/cache/rerank --cache-mode fill "
                "--model-dir models/bge-reranker-v2-m3 --precision int8 "
                "--batch-size 1 --max-length 1024 --threads 4 "
                "--chunks corpus/chunks.jsonl --from-id VAL-001 --to-id VAL-060 "
                '--run "%SRC_P2_H%" '
                "--output-dir runs/t13/rerank/p2-hr",
            ],
        },
        "val_read_guard": {
            "val_question_file_opened": False,
            "val_rankings_or_labels_read": False,
            "validation_results_used": False,
            "val_path_from_bank_manifest": bank_info["val"]["frozen_path"],
            "val_frozen_sha256": bank_info["val"]["frozen_sha256"],
        },
        "approval": {
            "source_quote": "把所有工单完成好，一次性完成，别再向我确认。",
            "scope": (
                "完成 T12 选型与验证冻结；T13 只写卡冻结，尚未运行，"
                "不读取 VAL 题目排名或标注，不编造验证结果。"
            ),
            "constraints": [
                "保留实验卡局限与禁止结论",
                "T13 运行前不改模型、提示词、索引、融合、重排或缓存条件",
                "任何验证后调参另立探索性版本",
            ],
        },
    }


def _build_payloads(
    *,
    formal_package: Path,
    t11_analysis_path: Path | None,
    label_freeze_root: Path,
    bank_manifest_path: Path,
    source_root: Path,
    generated_at: str,
    frozen_text_tree: Mapping[str, Any] | None = None,
    require_local_text: bool = False,
) -> dict[str, Any]:
    formal_bundle = _load_formal_bundle(formal_package, t11_analysis_path)
    label_info = _load_label_freeze(
        label_freeze_root, formal_bundle["report"]
    )
    corpus_manifest = _read_json(
        Path(source_root) / "corpus/manifest.json", "块库清单"
    )
    corpus_paper_ids = sorted(
        {
            str(paper.get("paper_id") or "")
            for paper in (corpus_manifest.get("corpus") or {}).get("papers")
            or []
        }
    )
    bank_info = _load_bank_manifest(
        bank_manifest_path,
        source_root,
        corpus_paper_ids,
    )
    observed_hashes = _collect_observed_hashes(
        formal_package, formal_bundle["manifest"]
    )
    corpus_snapshot = _collect_corpus_snapshot(
        source_root,
        bank_info["bank"],
        observed_hashes,
        corpus_manifest=corpus_manifest,
        frozen_text_tree=frozen_text_tree,
        require_local_text=require_local_text,
    )
    # 块库清单与标注冻结的 chunks 摘要必须一致。
    chunks_record = next(
        item
        for item in corpus_snapshot["source_files"]
        if item["role"] == "chunks_jsonl"
    )
    freeze_chunks_sha = (
        label_info["manifest"].get("source_versions") or {}
    ).get("chunks_file_sha256")
    if freeze_chunks_sha != chunks_record["canonical_lf_sha256"]:
        raise ValueError("标注冻结的块库摘要与当前 corpus/chunks.jsonl 不一致")
    if (
        corpus_snapshot["fingerprint_sha256"]
        != bank_info["corpus_fingerprint"]
    ):
        raise ValueError("块库指纹与题库清单不一致")

    selection_analysis = _build_selection_analysis(
        formal_bundle,
        label_info,
        bank_info,
        corpus_snapshot,
        observed_hashes,
    )
    config_rows = selection_analysis["configs"]
    frozen_conditions = _build_frozen_conditions(
        formal_package,
        formal_bundle["manifest"],
        corpus_snapshot,
        config_rows,
    )
    t13_card = _build_t13_card(bank_info)
    evaluation_protocol = {
        "primary_metric": {
            "name": "complete_evidence_hit_at_5",
            "display_name": "Complete Evidence Hit@5",
            "definition": "前5个最终不同块合起来覆盖全部必需要点的题数 / 共同有效题数",
            "primary_denominator": 60,
        },
        "secondary_metrics": [
            {
                "name": "facet_recall_at_5",
                "display_name": "Facet Recall@5",
                "definition": "前5块覆盖的要点数 / 题目必需要点总数",
            },
            {
                "name": "facet_recall_at_20",
                "display_name": "Facet Recall@20",
                "definition": "前20候选覆盖的要点数 / 必需要点总数，用于定位召回上限",
            },
            {
                "name": "ndcg_at_5",
                "display_name": "nDCG@5",
                "definition": "按冻结标注的理想正例计算前5名归一化折损累计增益",
            },
            {
                "name": "first_complete_rank_ranking_order",
                "display_name": "首次完整覆盖位置（实际排序顺序）",
                "definition": "重排组用 reranked_candidates，直接组用 candidates；不混用口径",
            },
        ],
        "common_valid_rule": {
            "planned_per_config": 60,
            "valid_statuses": ["completed", "completed_empty"],
            "valid_scoring_statuses": ["scored", "scored_empty"],
            "empty_result_policy": (
                "成功空结果按 scored_empty 计有效零分，不当作执行失败。"
            ),
            "failure_policy": (
                "执行失败、待补和缺失不得删题或冒充有效；"
                "逐题保留失败/空结果，明确列出常见有效分母；"
                "同题配对只使用共同有效题，并记录未配对原因。"
            ),
            "no_post_hoc_deletion": True,
            "pairing_family": t13_card["pairing_family"],
        },
        "failure_cause_policy": FAILURE_CAUSE_POLICY,
        "development_to_validation_rule": (
            "开发集与验证集分别建池、AI 复核、冻结和计分；"
            "按同一批 60 题配对报告变化，不按有利题筛选；"
            "验证反馈若导致改参、改模型或改提示词，必须另立探索性版本。"
        ),
        "statistical_claim_rule": (
            "不宣称统计显著；只报告描述性配对差、失败题和成本/缓存边界。"
        ),
        "allowed_conclusions": t13_card["allowed_conclusions"],
        "forbidden_conclusions": t13_card["forbidden_conclusions"],
    }

    plan_body = {
        "schema_version": SCHEMA_VERSION,
        "plan_version": PLAN_VERSION,
        "generated_at": generated_at,
        "stage": "t12-selection-and-validation-freeze",
        "status": "frozen_not_run",
        "decision": {
            "summary": (
                "基于 60 道 DEV 题、12 配置、720 条统一 AI 标注评分记录，"
                "冻结 T13 四个计分配置：P1-B 基线、P1-DR 低改写强备选、"
                "P2-H 直接对照、P2-HR 默认候选；计划 60×4=240 个计分组合。"
            ),
            "authorization": t13_card["approval"],
            "validation_results_used": False,
            "val_rankings_or_labels_read": False,
            "val_question_file_opened": False,
            "selection_analysis_ref": {
                "analysis_version": SELECTION_ANALYSIS_VERSION,
                "analysis_id": selection_analysis["analysis_id"],
                "canonical_sha256": canonical_sha256(selection_analysis),
            },
        },
        "selection": selection_analysis["selection_decision"],
        "dev_evidence_summary": {
            "report_id": EXPECTED_REPORT_ID,
            "freeze_id": EXPECTED_FREEZE_ID,
            "question_count": 60,
            "config_count": 12,
            "record_count": 720,
            "pair_count": 66,
            "configs": [
                {
                    "label": row["label"],
                    "complete_evidence_hit_at_5_count": row[
                        "complete_evidence_hit_at_5_count"
                    ],
                    "complete_evidence_hit_at_5_denominator": 60,
                    "metrics": row["metrics"],
                    "latency_ms": row["latency_ms"],
                    "stage_timings_ms": row["stage_timings_ms"],
                    "peak_memory_mb": row["resources"]["peak_memory_mb"],
                    "index_size_bytes": row["resources"]["index_size_bytes"],
                    "rerank": row["rerank"],
                    "cache": row["cache"],
                    "failure_counts": row["failure_counts"],
                }
                for row in config_rows
            ],
            "failure_totals": selection_analysis["failure_totals"],
            "rerank_same_candidate_pairs": [
                item
                for item in selection_analysis["key_pairs"]
                if item["category"] == "rerank_same_candidates"
            ],
            "recall_and_fusion": selection_analysis["recall_and_fusion"],
            "limitations": selection_analysis["limitations"],
        },
        "inputs": {
            "formal_evidence": selection_analysis["inputs"][
                "formal_evidence"
            ],
            "label_freeze": selection_analysis["inputs"]["label_freeze"],
            "question_bank": selection_analysis["inputs"]["question_bank"],
            "corpus": selection_analysis["inputs"]["corpus"],
        },
        "frozen_conditions": frozen_conditions,
        "evaluation_protocol": evaluation_protocol,
        "t13_experiment_card": t13_card,
        "limitations": selection_analysis["limitations"],
        "source_hash_audit": {
            "status": "explained_and_verified",
            "observed_hash_sets": {
                key: list(values)
                for key, values in sorted(observed_hashes.items())
            },
            "note": corpus_snapshot["line_ending_note"],
        },
    }
    plan_id = canonical_sha256(plan_body)
    plan_payload = {
        "schema_version": plan_body["schema_version"],
        "plan_version": plan_body["plan_version"],
        "plan_id": plan_id,
        **{
            key: value
            for key, value in plan_body.items()
            if key not in {"schema_version", "plan_version"}
        },
    }
    return {
        "plan": plan_payload,
        "plan_id": plan_id,
        "selection_analysis": selection_analysis,
        "selection_analysis_id": selection_analysis["analysis_id"],
        "warnings": list(corpus_snapshot.get("warnings") or []),
    }


def _manifest_payload(
    *,
    plan: Mapping[str, Any],
    selection_analysis: Mapping[str, Any],
    plan_path: Path,
    selection_path: Path,
) -> dict[str, Any]:
    plan_bytes = _json_bytes(plan)
    selection_bytes = _json_bytes(selection_analysis)
    return {
        "schema_version": SCHEMA_VERSION,
        "manifest_version": PLAN_MANIFEST_VERSION,
        "plan_id": plan.get("plan_id"),
        "generated_at": plan.get("generated_at"),
        "plan": {
            "path": _artifact_path(plan_path),
            "bytes": len(plan_bytes),
            "sha256": _sha256_bytes(plan_bytes),
            "canonical_sha256": canonical_sha256(plan),
        },
        "selection_analysis": {
            "path": _artifact_path(selection_path),
            "bytes": len(selection_bytes),
            "sha256": _sha256_bytes(selection_bytes),
            "canonical_sha256": canonical_sha256(selection_analysis),
            "analysis_id": selection_analysis.get("analysis_id"),
        },
    }


def _resolve_generated_at(
    plan_path: Path,
    generated_at: str | None,
) -> str:
    if generated_at is not None and str(generated_at).strip():
        return str(generated_at).strip()
    plan_path = Path(plan_path)
    if plan_path.is_file():
        existing = _read_json(plan_path, "已有验证冻结计划")
        value = existing.get("generated_at")
        if isinstance(value, str) and value.strip():
            return value
    return datetime.now(timezone.utc).isoformat()


def build_validation_plan(
    *,
    output_path: Path = DEFAULT_PLAN_OUTPUT,
    manifest_path: Path = DEFAULT_MANIFEST_OUTPUT,
    selection_output: Path = DEFAULT_SELECTION_OUTPUT,
    formal_package: Path = DEFAULT_FORMAL_PACKAGE,
    t11_analysis_path: Path | None = DEFAULT_T11_ANALYSIS,
    label_freeze_root: Path = DEFAULT_LABEL_FREEZE_ROOT,
    bank_manifest_path: Path = DEFAULT_BANK_MANIFEST,
    source_root: Path = PROJECT_ROOT,
    generated_at: str | None = None,
    require_local_text: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    selection_output = Path(selection_output)
    resolved_generated_at = _resolve_generated_at(output_path, generated_at)
    payloads = _build_payloads(
        formal_package=Path(formal_package),
        t11_analysis_path=(
            Path(t11_analysis_path) if t11_analysis_path else None
        ),
        label_freeze_root=Path(label_freeze_root),
        bank_manifest_path=Path(bank_manifest_path),
        source_root=Path(source_root),
        generated_at=resolved_generated_at,
        require_local_text=require_local_text,
    )
    plan = payloads["plan"]
    selection_analysis = payloads["selection_analysis"]
    manifest = _manifest_payload(
        plan=plan,
        selection_analysis=selection_analysis,
        plan_path=output_path,
        selection_path=selection_output,
    )
    states = _check_and_write(
        [
            (selection_output, selection_analysis),
            (output_path, plan),
            (manifest_path, manifest),
        ]
    )
    return {
        "ok": True,
        "plan_id": plan.get("plan_id"),
        "selection_analysis_id": selection_analysis.get("analysis_id"),
        "plan_path": str(output_path),
        "manifest_path": str(manifest_path),
        "selection_output": str(selection_output),
        "states": states,
        "warnings": payloads["warnings"],
    }


def verify_validation_plan(
    plan_path: Path = DEFAULT_PLAN_OUTPUT,
    *,
    manifest_path: Path | None = None,
    formal_package: Path = DEFAULT_FORMAL_PACKAGE,
    t11_analysis_path: Path | None = DEFAULT_T11_ANALYSIS,
    label_freeze_root: Path = DEFAULT_LABEL_FREEZE_ROOT,
    bank_manifest_path: Path = DEFAULT_BANK_MANIFEST,
    source_root: Path = PROJECT_ROOT,
    require_local_text: bool = False,
) -> dict[str, Any]:
    plan_path = Path(plan_path)
    if manifest_path is None:
        manifest_path = plan_path.with_name(
            plan_path.stem + ".manifest.json"
        )
    manifest_path = Path(manifest_path)
    errors: list[str] = []
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}：{detail}")

    if not plan_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结计划：{plan_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少验证冻结清单：{manifest_path}")
    manifest = _read_json(manifest_path, "验证冻结计划清单")
    plan = _read_json(plan_path, "验证冻结计划")
    if manifest.get("manifest_version") != PLAN_MANIFEST_VERSION:
        add_check(
            "manifest_version",
            False,
            f"清单版本不是 {PLAN_MANIFEST_VERSION}",
        )
    else:
        add_check("manifest_version", True, "清单版本通过")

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

    selection_info = manifest.get("selection_analysis") or {}
    selection_value = str(selection_info.get("path") or "")
    selection_path = (
        _resolve_selection_analysis_path(
            selection_value,
            plan_path=plan_path,
            manifest_path=manifest_path,
            source_root=Path(source_root),
        )
        if selection_value
        else Path("")
    )
    if not selection_path.is_file():
        add_check("selection_analysis_exists", False, "缺少选型分析文件")
        selection_analysis: dict[str, Any] | None = None
    else:
        selection_bytes = selection_path.read_bytes()
        selection_analysis = _read_json(
            selection_path, "T12 选型分析"
        )
        add_check("selection_analysis_exists", True, "选型分析存在")
        add_check(
            "selection_analysis_bytes",
            len(selection_bytes) == selection_info.get("bytes"),
            f"清单 {selection_info.get('bytes')}，实际 {len(selection_bytes)}",
        )
        add_check(
            "selection_analysis_sha256",
            _sha256_bytes(selection_bytes) == selection_info.get("sha256"),
            "选型分析原始摘要一致"
            if _sha256_bytes(selection_bytes) == selection_info.get("sha256")
            else "选型分析原始摘要不一致",
        )
        computed_analysis_id = canonical_sha256(
            {
                key: value
                for key, value in selection_analysis.items()
                if key != "analysis_id"
            }
        )
        add_check(
            "selection_analysis_id",
            selection_analysis.get("analysis_id") == computed_analysis_id
            and selection_info.get("analysis_id") == computed_analysis_id,
            f"分析 {selection_analysis.get('analysis_id')}，重算 {computed_analysis_id}",
        )

    generated_at = plan.get("generated_at")
    if not isinstance(generated_at, str) or not generated_at.strip():
        add_check("generated_at", False, "计划缺少 generated_at")
        generated_at = "unknown"
    source_root = Path(source_root)
    text_dir = source_root / "reference/corpus/papers/text"
    if text_dir.is_dir():
        add_check(
            "local_text_mode",
            True,
            "本机正文存在，将完整核对 raw/LF/CRLF 与 T11 摘要",
        )
    elif require_local_text:
        add_check(
            "local_text_required",
            False,
            f"缺少本机正文目录：{text_dir}",
        )
    else:
        add_check(
            "local_text_mode",
            True,
            "本机正文缺失，将按计划冻结的 text_tree 做内部一致性离线校验",
        )
    try:
        frozen_text_tree = _extract_frozen_text_tree(plan)
        rebuilt = _build_payloads(
            formal_package=Path(formal_package),
            t11_analysis_path=(
                Path(t11_analysis_path) if t11_analysis_path else None
            ),
            label_freeze_root=Path(label_freeze_root),
            bank_manifest_path=Path(bank_manifest_path),
            source_root=source_root,
            generated_at=generated_at,
            frozen_text_tree=frozen_text_tree,
            require_local_text=require_local_text,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        add_check("plan_rebuild", False, f"按当前输入重建失败：{error}")
        rebuilt = None
    else:
        warnings.extend(rebuilt.get("warnings") or [])
        rebuilt_plan = rebuilt["plan"]
        direct_match = canonical_sha256(rebuilt_plan) == canonical_sha256(
            plan
        )
        compatible_match = False
        if not direct_match:
            compatible_match = canonical_sha256(
                _normalize_run_command_template(rebuilt_plan)
            ) == canonical_sha256(_normalize_run_command_template(plan))
        if direct_match:
            detail = "按当前输入重建的计划与冻结计划一致"
        elif compatible_match:
            detail = (
                "旧冻结命令路径模板按已知占位归一化后与重建计划一致；"
                "未改写冻结文件"
            )
        else:
            detail = (
                "按当前输入重建的计划与冻结计划不一致"
                "（源文件或计划内容已变化）"
            )
        add_check("plan_rebuild", direct_match or compatible_match, detail)
        if compatible_match and not direct_match:
            add_check(
                "run_command_template_compatibility",
                True,
                "仅将旧冻结 prechecks 中的两条项目根绝对路径"
                "按已知模板归一化为相对项目根写法",
            )
    if selection_analysis is not None:
        if rebuilt is None:
            add_check(
                "selection_analysis_rebuild",
                False,
                "因计划重建失败，无法比较重建选型分析",
            )
        else:
            rebuilt_selection = rebuilt["selection_analysis"]
            add_check(
                "selection_analysis_rebuild",
                canonical_sha256(rebuilt_selection)
                == canonical_sha256(selection_analysis),
                "重建选型分析与冻结分析一致"
                if canonical_sha256(rebuilt_selection)
                == canonical_sha256(selection_analysis)
                else "重建选型分析与冻结分析不一致",
            )
    return {
        "ok": not errors,
        "plan_path": str(plan_path),
        "manifest_path": str(manifest_path),
        "selection_analysis_path": str(selection_path),
        "plan_id": plan.get("plan_id"),
        "selection_analysis_id": (
            selection_analysis.get("analysis_id")
            if selection_analysis is not None
            else None
        ),
        "checks": checks,
        "failed_checks": [check for check in checks if not check["ok"]],
        "errors": errors,
        "warnings": warnings,
    }


def format_build_result(result: Mapping[str, Any]) -> str:
    states = result.get("states") or {}
    state_text = "，".join(
        f"{path}={state}" for path, state in states.items()
    )
    lines = [
        "T12 验证冻结计划：已写出/核对",
        f"计划 ID：{result.get('plan_id')}",
        f"选型分析 ID：{result.get('selection_analysis_id')}",
        f"计划：{display_path(Path(result['plan_path']))}",
        f"清单：{display_path(Path(result['manifest_path']))}",
        f"选型分析：{display_path(Path(result['selection_output']))}",
        f"文件状态：{state_text}",
    ]
    for warning in result.get("warnings") or []:
        lines.append(f"提示：{warning}")
    return "\n".join(lines)


def format_verify_result(result: Mapping[str, Any]) -> str:
    status = "通过" if result.get("ok") else "失败"
    lines = [
        f"T12 验证冻结计划校验：{status}",
        f"计划：{result.get('plan_path')}",
        f"清单：{result.get('manifest_path')}",
        f"选型分析：{result.get('selection_analysis_path')}",
        f"计划 ID：{result.get('plan_id')}",
        f"选型分析 ID：{result.get('selection_analysis_id')}",
    ]
    for check in result.get("checks") or []:
        mark = "通过" if check.get("ok") else "失败"
        lines.append(f"[{mark}] {check.get('name')}：{check.get('detail')}")
    for warning in result.get("warnings") or []:
        lines.append(f"提示：{warning}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T12 检索选型分析与 T13 独立验证冻结计划"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="生成不可变 T12 计划与选型分析")
    build.add_argument("--output", type=Path, default=DEFAULT_PLAN_OUTPUT)
    build.add_argument(
        "--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT
    )
    build.add_argument(
        "--selection-output", type=Path, default=DEFAULT_SELECTION_OUTPUT
    )
    build.add_argument(
        "--formal-package", type=Path, default=DEFAULT_FORMAL_PACKAGE
    )
    build.add_argument(
        "--t11-analysis", type=Path, default=DEFAULT_T11_ANALYSIS
    )
    build.add_argument(
        "--label-freeze-root", type=Path, default=DEFAULT_LABEL_FREEZE_ROOT
    )
    build.add_argument(
        "--bank-manifest", type=Path, default=DEFAULT_BANK_MANIFEST
    )
    build.add_argument("--source-root", type=Path, default=PROJECT_ROOT)
    build.add_argument("--generated-at", default=None)
    build.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机 reference/corpus/papers/text 存在并完整核对",
    )

    verify = actions.add_parser("verify", help="校验计划、清单与当前输入重建一致性")
    verify.add_argument("plan", nargs="?", type=Path, default=DEFAULT_PLAN_OUTPUT)
    verify.add_argument("--manifest", type=Path, default=None)
    verify.add_argument(
        "--formal-package", type=Path, default=DEFAULT_FORMAL_PACKAGE
    )
    verify.add_argument(
        "--t11-analysis", type=Path, default=DEFAULT_T11_ANALYSIS
    )
    verify.add_argument(
        "--label-freeze-root", type=Path, default=DEFAULT_LABEL_FREEZE_ROOT
    )
    verify.add_argument(
        "--bank-manifest", type=Path, default=DEFAULT_BANK_MANIFEST
    )
    verify.add_argument("--source-root", type=Path, default=PROJECT_ROOT)
    verify.add_argument(
        "--require-local-text",
        action="store_true",
        help="要求本机 reference/corpus/papers/text 存在并完整核对",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.action == "build":
            result = build_validation_plan(
                output_path=args.output,
                manifest_path=args.manifest_output,
                selection_output=args.selection_output,
                formal_package=args.formal_package,
                t11_analysis_path=args.t11_analysis,
                label_freeze_root=args.label_freeze_root,
                bank_manifest_path=args.bank_manifest,
                source_root=args.source_root,
                generated_at=args.generated_at,
                require_local_text=args.require_local_text,
            )
            print(format_build_result(result))
            return 0
        if args.action == "verify":
            result = verify_validation_plan(
                args.plan,
                manifest_path=args.manifest,
                formal_package=args.formal_package,
                t11_analysis_path=args.t11_analysis,
                label_freeze_root=args.label_freeze_root,
                bank_manifest_path=args.bank_manifest,
                source_root=args.source_root,
                require_local_text=args.require_local_text,
            )
            print(format_verify_result(result))
            return 0 if result["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2
    parser.error(f"未知 validation-plan 操作：{args.action}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
