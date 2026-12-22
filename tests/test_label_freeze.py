import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


POOL_VERSION = "fixture-freeze-pool-v1"
DEV_1_A = "selfrag:1-introduction:l1-10:c0-1000:aaa"
DEV_1_B = "selfrag:1-introduction:l11-20:c1000-2000:bbb"
DEV_1_C = "selfrag:1-introduction:l21-30:c2000-3000:ccc"
DEV_1_D = "selfrag:1-introduction:l31-40:c3000-4000:ddd"
DEV_1_E = "selfrag:1-introduction:l41-50:c4000-5000:eee"
DEV_2_X = "reflexion:1-introduction:l1-10:c0-1000:xxx"
DEV_2_Y = "reflexion:1-introduction:l11-20:c1000-2000:yyy"
VAL_1_V = "selfrag:2-related-work:l1-10:c0-1000:vvv"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _question_payload(
    question_id: str,
    split: str,
    facets: dict[str, str],
    paper_ids: list[str],
) -> dict:
    question = f"{question_id} 的问题是什么？"
    return {
        "id": question_id,
        "split": split,
        "type": "mechanism",
        "question": question,
        "standalone_query": question,
        "paper_ids": paper_ids,
        "paper_hint": "explicit",
        "evidence_scope": "single",
        "requires_numeric": False,
        "language": "zh",
        "facets": facets,
        "version": 1,
        "evidence": [],
    }


def _chunk_fixture() -> dict[str, dict]:
    texts = {
        DEV_1_A: (
            "Self-RAG evaluates whether retrieved passages are relevant "
            "to the question. F1 alpha evidence."
        ),
        DEV_1_B: (
            "Self-RAG checks whether the generated output is supported "
            "by the passage. F2 beta evidence."
        ),
        DEV_1_C: "An unrelated appendix mentions retrieval training logs only.",
        DEV_1_D: "A broad summary mentions relevance and support together.",
        DEV_1_E: "Another unrelated references entry mentions citations.",
        DEV_2_X: "Reflexion stores verbal reflections in an episodic memory buffer.",
        DEV_2_Y: "An unrelated appendix lists prompt templates.",
        VAL_1_V: "Self-RAG uses reflection tokens for retrieval and critique.",
    }
    papers = {
        DEV_1_A: "selfrag",
        DEV_1_B: "selfrag",
        DEV_1_C: "selfrag",
        DEV_1_D: "selfrag",
        DEV_1_E: "selfrag",
        DEV_2_X: "reflexion",
        DEV_2_Y: "reflexion",
        VAL_1_V: "selfrag",
    }
    chunks: dict[str, dict] = {}
    for index, (chunk_id, text) in enumerate(texts.items()):
        chunks[chunk_id] = {
            "chunk_id": chunk_id,
            "paper_id": papers[chunk_id],
            "line_start": index * 10 + 1,
            "line_end": index * 10 + 10,
            "text": text,
            "text_sha256": _text_sha256(text),
        }
    return chunks


def build_fixture(tmp_path: Path) -> dict:
    """构造含 dev/val 两划分的隔离试验夹具。"""
    question_root = tmp_path / "questions"
    dev_question = _question_payload(
        "DEV-001",
        "dev",
        {"F1": "判断检索材料有没有帮助", "F2": "判断回答有没有依据"},
        ["selfrag"],
    )
    dev_2_question = _question_payload(
        "DEV-002",
        "dev",
        {"F1": "反思记忆如何保存"},
        ["reflexion"],
    )
    val_question = _question_payload(
        "VAL-001",
        "val",
        {"F1": "Self-RAG 使用哪些反思标记"},
        ["selfrag"],
    )
    for question in (dev_question, dev_2_question, val_question):
        _write_json(
            question_root / question["split"] / f"{question['id']}.json",
            question,
        )

    chunks = _chunk_fixture()
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in chunks.values()
        ),
        encoding="utf-8",
        newline="\n",
    )

    question_pairs = {
        "DEV-001": (dev_question, [DEV_1_A, DEV_1_B, DEV_1_C, DEV_1_D, DEV_1_E]),
        "DEV-002": (dev_2_question, [DEV_2_X, DEV_2_Y]),
        "VAL-001": (val_question, [VAL_1_V]),
    }
    pool_questions: dict[str, dict] = {}
    for question_id, (question, chunk_ids) in question_pairs.items():
        pairs: dict[str, dict] = {}
        for chunk_id in chunk_ids:
            chunk = chunks[chunk_id]
            pairs[chunk_id] = {
                "paper_id": chunk["paper_id"],
                "title": chunk["paper_id"],
                "section": "1 Introduction",
                "section_heading_line": 1,
                "line_start": chunk["line_start"],
                "line_end": chunk["line_end"],
                "char_start": chunk["line_start"] * 100,
                "char_end": chunk["line_end"] * 100,
                "source_path": f"reference/corpus/papers/text/{chunk['paper_id']}.txt",
                "text": chunk["text"],
                "text_sha256": chunk["text_sha256"],
                "sources": [
                    {
                        "run_dir": "runs/retrieval/run-hidden",
                        "run_id": "run-hidden",
                        "run_version": "version-hidden",
                        "protocol": "P1",
                        "method": "bm25",
                        "rank": 1,
                        "score": 9.99,
                    }
                ],
                "initial_positive": False,
                "initial_facets": [],
            }
        pool_questions[question_id] = {
            "question_id": question_id,
            "split": question["split"],
            "question": question["question"],
            "question_version": question["version"],
            "question_snapshot": {
                "id": question_id,
                "type": question["type"],
                "question": question["question"],
                "facets": question["facets"],
                "paper_ids": question["paper_ids"],
                "paper_hint": question["paper_hint"],
                "version": question["version"],
            },
            "candidate_rows": len(chunk_ids),
            "deduplicated_candidates": len(chunk_ids),
            "initial_positive_count": 0,
            "initial_positives_outside_pool": 0,
            "pairs": pairs,
        }
    pool_root = tmp_path / "pool-root"
    pool = {
        "schema_version": 1,
        "source_runs": [
            {
                "run_dir": "runs/retrieval/run-hidden",
                "run_id": "run-hidden",
                "run_version": "version-hidden",
                "protocol": "P1",
                "method": "bm25",
            }
        ],
        "questions": pool_questions,
        "pool_version": POOL_VERSION,
    }
    _write_json(pool_root / "pool" / "pool.json", pool)

    v2_facets = {
        "DEV-001": {
            DEV_1_A: [],
            DEV_1_B: [],
            DEV_1_C: ["F1"],
            DEV_1_D: ["F1", "F2"],
            DEV_1_E: [],
        },
        "DEV-002": {DEV_2_X: ["F1"], DEV_2_Y: []},
        "VAL-001": {VAL_1_V: []},
    }

    def provenance(facets: list[str], source: str) -> dict:
        return {
            "final": {
                "facets": facets,
                "source": source,
                "reviewer_id": "codex-agent",
                "rationale": "fixture v2 初筛或逐项标注",
                "human_review_claim": False,
            },
            "final_source": source,
            "reviewer_id": "codex-agent",
        }

    base_annotation = {
        "schema_version": 1,
        "annotation_version": 2,
        "pool_version": POOL_VERSION,
        "created_sequence": 10,
        "reason": "fixture v2 AI 标注",
        "questions": {
            "DEV-001": {
                "reviewed_pool": copy.deepcopy(v2_facets["DEV-001"]),
                "reviewed_provenance": {
                    chunk_id: provenance(
                        facets,
                        "ai_agent_adjudicated"
                        if chunk_id in {DEV_1_C, DEV_1_D}
                        else "ai_agent_screen_accepted",
                    )
                    for chunk_id, facets in v2_facets["DEV-001"].items()
                },
                "pending": [],
                "disputed": [],
            },
            "DEV-002": {
                "reviewed_pool": copy.deepcopy(v2_facets["DEV-002"]),
                "reviewed_provenance": {
                    chunk_id: provenance(facets, "ai_agent_screen_accepted")
                    for chunk_id, facets in v2_facets["DEV-002"].items()
                },
                "pending": [],
                "disputed": [],
            },
            "VAL-001": {
                "reviewed_pool": copy.deepcopy(v2_facets["VAL-001"]),
                "reviewed_provenance": {
                    chunk_id: provenance(facets, "ai_agent_screen_accepted")
                    for chunk_id, facets in v2_facets["VAL-001"].items()
                },
                "pending": [],
                "disputed": [],
            },
        },
        "ai_agent_labeling": {
            "decision": "ai_label_without_human_review",
            "total_pairs": 8,
            "reviewed_pairs": 2,
            "screen_accepted_pairs": 6,
            "positive_pairs": 3,
            "empty_pairs": 5,
            "human_review_claim": False,
        },
    }
    _write_json(pool_root / "current_annotations.json", base_annotation)
    base_annotation_path = tmp_path / "review-v0002.json"
    _write_json(base_annotation_path, base_annotation)

    confirmed_cases = {
        "schema_version": 1,
        "correction_set_id": "fixture-label-corrections-v1",
        "base_annotation_version": 2,
        "revision_annotation_version": 3,
        "pool_version": POOL_VERSION,
        "confirmation_source": "fixture 用户共同确认判例",
        "confirmed_at": "2026-12-22",
        "independent_human_blind_review_count": 0,
        "human_review_note": "fixture 确认判例不计入独立人工盲审",
        "revision_reason": "fixture DEV-001 两处漏标修正",
        "questions": {
            "DEV-001": {
                "question_id": "DEV-001",
                "version": dev_question["version"],
                "question": dev_question["question"],
                "standalone_query": dev_question["standalone_query"],
                "facets": dev_question["facets"],
                "paper_ids": dev_question["paper_ids"],
                "fingerprint": _canonical_sha256(
                    {
                        "id": dev_question["id"],
                        "version": dev_question["version"],
                        "question": dev_question["question"],
                        "standalone_query": dev_question["standalone_query"],
                        "facets": dev_question["facets"],
                        "paper_ids": dev_question["paper_ids"],
                    }
                ),
            }
        },
        "cases": [
            {
                "case_id": "DEV-001-A",
                "question_id": "DEV-001",
                "chunk_id": DEV_1_A,
                "paper_id": "selfrag",
                "chunk_line_start": chunks[DEV_1_A]["line_start"],
                "chunk_line_end": chunks[DEV_1_A]["line_end"],
                "chunk_text_sha256": chunks[DEV_1_A]["text_sha256"],
                "base_facets": [],
                "target_facets": ["F1"],
                "rule_ref": "fixture Q31 判例",
                "rationale": "块内 evaluate whether retrieved passages are relevant 直接支持 F1。",
                "source_text": "reference/corpus/papers/text/selfrag.txt",
                "source_line_start": 1,
                "source_line_end": 2,
                "source_quote": "evaluates whether retrieved passages are relevant",
                "doc_refs": ["docs/检索试验题复核.md"],
            },
            {
                "case_id": "DEV-001-B",
                "question_id": "DEV-001",
                "chunk_id": DEV_1_B,
                "paper_id": "selfrag",
                "chunk_line_start": chunks[DEV_1_B]["line_start"],
                "chunk_line_end": chunks[DEV_1_B]["line_end"],
                "chunk_text_sha256": chunks[DEV_1_B]["text_sha256"],
                "base_facets": [],
                "target_facets": ["F2"],
                "rule_ref": "fixture Q31 判例",
                "rationale": "块内 checks whether the generated output is supported 直接支持 F2。",
                "source_text": "reference/corpus/papers/text/selfrag.txt",
                "source_line_start": 11,
                "source_line_end": 12,
                "source_quote": "checks whether the generated output is supported by the passage",
                "doc_refs": ["docs/检索试验题复核.md"],
            },
        ],
    }
    confirmed_cases_path = tmp_path / "confirmed-cases.json"
    _write_json(confirmed_cases_path, confirmed_cases)

    from myagent.pilot_label_corrections import apply_confirmed_cases

    confirmed_annotation_path = tmp_path / "review-v0003.json"
    applied = apply_confirmed_cases(
        confirmed_cases_path,
        base_annotation=base_annotation_path,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_root / "pool" / "pool.json",
        output_path=confirmed_annotation_path,
    )
    assert applied["ok"] is True

    from myagent.evidence_review import (
        add_equivalent_evidence_proposals,
        evidence_item_id,
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    review_root = tmp_path / "review-root"
    t16_facets = {
        "DEV-001": {
            DEV_1_A: ["F1"],
            DEV_1_B: ["F2"],
            DEV_1_C: [],
            DEV_1_D: ["F2"],
            DEV_1_E: [],
        },
        "DEV-002": {DEV_2_X: ["F1"], DEV_2_Y: []},
        "VAL-001": {VAL_1_V: ["F1"]},
    }
    quotes = {
        DEV_1_A: "evaluates whether retrieved passages are relevant",
        DEV_1_B: "checks whether the generated output is supported by the passage",
        DEV_1_C: "unrelated appendix mentions retrieval training logs",
        DEV_1_D: "broad summary mentions relevance and support together",
        DEV_1_E: "unrelated references entry mentions citations",
        DEV_2_X: "stores verbal reflections in an episodic memory buffer",
        DEV_2_Y: "unrelated appendix lists prompt templates",
        VAL_1_V: "uses reflection tokens for retrieval and critique",
    }
    for split, question_ids in (
        ("dev", ["DEV-001", "DEV-002"]),
        ("val", ["VAL-001"]),
    ):
        item_to_pair = {
            evidence_item_id(question_id, chunk_id): (question_id, chunk_id)
            for question_id in question_ids
            for chunk_id in question_pairs[question_id][1]
        }
        initialize_review(
            pool_root,
            review_root,
            split=split,
            question_root=question_root,
            chunks=chunks_path,
            reviewer_id="codex-ai-reviewer",
            model="codex",
            now="2026-12-22T00:00:00+00:00",
        )
        view = export_blind_view(review_root, split)
        decisions = []
        for item in view["items"]:
            # 盲审视图不含题号与块 ID，通过盲审别名回查夹具题块对。
            question_id, chunk_id = item_to_pair[item["review_item_id"]]
            facets = t16_facets[question_id][chunk_id]
            payload = {
                "question_id": question_id,
                "review_item_id": item["review_item_id"],
                "status": "supported" if facets else "reviewed_no_support",
                "facets": facets,
                "quotes": (
                    [{"facet": facet, "quote": quotes[chunk_id]} for facet in facets]
                    if facets
                    else []
                ),
                "rationale": (
                    f"块内原句 {quotes[chunk_id]} 直接对应要点 {facets}。"
                    if facets
                    else f"块内只有 {quotes[chunk_id]}，没有目标要点的直接支持。"
                ),
                "reviewer_id": "codex-ai-reviewer",
                "model": "codex",
                "rule_version": "evidence-review-v1",
            }
            decisions.append(payload)
        import_review_decisions(
            review_root,
            split,
            decisions,
            reviewer_id="codex-ai-reviewer",
            model="codex",
            now="2026-12-22T00:00:01+00:00",
        )
        if split == "dev":
            add_equivalent_evidence_proposals(
                review_root,
                split,
                [
                    {
                        "question_id": "DEV-001",
                        "chunk_id": DEV_1_A,
                        "proposed_facets": ["F1"],
                        "quote": quotes[DEV_1_A],
                        "rationale": "fixture 等价证据 A 支持 F1。",
                    },
                    {
                        "question_id": "DEV-001",
                        "chunk_id": DEV_1_B,
                        "proposed_facets": ["F2"],
                        "quote": quotes[DEV_1_B],
                        "rationale": "fixture 等价证据 B 支持 F2。",
                    },
                    {
                        "question_id": "DEV-002",
                        "chunk_id": DEV_2_X,
                        "proposed_facets": ["F1"],
                        "quote": quotes[DEV_2_X],
                        "rationale": "fixture 等价证据 X 支持 F1。",
                    },
                ],
                reviewer_id="codex-ai-reviewer",
                confirmed_cases=[
                    {
                        "question_id": "DEV-001",
                        "chunk_id": DEV_1_A,
                        "confirmed_facets": ["F1"],
                        "source": "fixture T15 判例 A",
                    },
                    {
                        "question_id": "DEV-001",
                        "chunk_id": DEV_1_B,
                        "confirmed_facets": ["F2"],
                        "source": "fixture T15 判例 B",
                    },
                ],
            )

    evidence_package = _build_evidence_package(
        tmp_path / "evidence-package",
        {
            "DEV-001": dev_question,
            "DEV-002": dev_2_question,
        },
    )

    return {
        "tmp_path": tmp_path,
        "pool_root": pool_root,
        "pool_path": pool_root / "pool" / "pool.json",
        "question_root": question_root,
        "chunks_path": chunks_path,
        "base_annotation_path": base_annotation_path,
        "base_annotation": base_annotation,
        "confirmed_cases_path": confirmed_cases_path,
        "confirmed_annotation_path": confirmed_annotation_path,
        "review_root": review_root,
        "chunks": chunks,
        "t16_facets": t16_facets,
        "v2_facets": v2_facets,
        "evidence_package": evidence_package,
    }


def _build_evidence_package(
    package_dir: Path,
    questions: dict[str, dict],
) -> Path:
    """构造供固定排名重算使用的最小证据包（3 组配置）。"""
    for question_id, question in questions.items():
        _write_json(
            package_dir / "questions" / "dev" / f"{question_id}.json",
            question,
        )
    run_specs = [
        (
            "p1-bm25-fixture",
            "P1",
            "bm25",
            {
                "DEV-001": [DEV_1_A, DEV_1_B, DEV_1_C, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_X, DEV_2_Y],
            },
            {
                "DEV-001": [DEV_1_A, DEV_1_B, DEV_1_C, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_X, DEV_2_Y],
            },
        ),
        (
            "p1-bm25-rerank-fixture",
            "P1",
            "bm25_rerank",
            {
                "DEV-001": [DEV_1_A, DEV_1_B, DEV_1_C, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_X, DEV_2_Y],
            },
            {
                "DEV-001": [DEV_1_B, DEV_1_A, DEV_1_C, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_Y, DEV_2_X],
            },
        ),
        (
            "p2-dense-fixture",
            "P2",
            "dense",
            {
                "DEV-001": [DEV_1_A, DEV_1_B, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_X, DEV_2_Y],
            },
            {
                "DEV-001": [DEV_1_A, DEV_1_B, DEV_1_D, DEV_1_E],
                "DEV-002": [DEV_2_X, DEV_2_Y],
            },
        ),
    ]
    runs_manifest = []
    for run_id, protocol, method, candidates, finals in run_specs:
        run_dir = package_dir / "runs" / "retrieval" / run_id
        _write_json(
            run_dir / "summary.json",
            {
                "run_id": run_id,
                "run_version": "fixture-run-v1",
                "protocol": protocol,
                "method": method,
                "planned_question_ids": sorted(questions),
                "questions": [
                    {"question_id": question_id}
                    for question_id in sorted(questions)
                ],
            },
        )
        for question_id in sorted(questions):
            _write_json(
                run_dir / "questions" / f"{question_id}.json",
                {
                    "question_id": question_id,
                    "status": "completed",
                    "candidates": candidates[question_id],
                    "final_top5": finals[question_id],
                },
            )
        runs_manifest.append(
            {
                "run_id": run_id,
                "run_version": "fixture-run-v1",
                "protocol": protocol,
                "method": method,
            }
        )
    _write_json(
        package_dir / "manifest.json",
        {
            "schema_version": 1,
            "package_version": "pilot-evidence-v1",
            "question_count": len(questions),
            "question_ids": sorted(questions),
            "run_count": len(runs_manifest),
            "runs": runs_manifest,
        },
    )
    return package_dir


def _build_kwargs(fixture: dict) -> dict:
    return {
        "pool_root": fixture["pool_root"],
        "question_root": fixture["question_root"],
        "chunks_path": fixture["chunks_path"],
        "base_annotation": fixture["base_annotation_path"],
        "confirmed_cases": fixture["confirmed_cases_path"],
        "confirmed_annotation": fixture["confirmed_annotation_path"],
        "review_root": fixture["review_root"],
        "split": "dev",
        "annotation_version": 4,
        "frozen_at": "2026-12-22T00:00:02+00:00",
        "evidence_package": fixture["evidence_package"],
    }


def test_merge_prefers_confirmed_cases_deduplicates_pairs_and_records_provenance(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path)
    result = build_frozen_annotation(**_build_kwargs(fixture))

    assert result["ok"] is True
    assert result["status"] == "frozen"
    annotation = result["annotation"]
    assert annotation["annotation_version"] == 4
    assert annotation["pool_version"] == POOL_VERSION
    assert set(annotation["questions"]) == {"DEV-001", "DEV-002"}
    assert "VAL-001" not in annotation["questions"]

    dev1 = annotation["questions"]["DEV-001"]
    assert dev1["reviewed_pool"] == {
        DEV_1_A: ["F1"],
        DEV_1_B: ["F2"],
        DEV_1_C: [],
        DEV_1_D: ["F2"],
        DEV_1_E: [],
    }
    assert dev1["pending"] == []
    assert dev1["disputed"] == []
    assert annotation["questions"]["DEV-002"]["reviewed_pool"] == {
        DEV_2_X: ["F1"],
        DEV_2_Y: [],
    }

    summary = result["quality_report"]["summary"]
    assert summary["total_pairs"] == 7
    assert summary["unique_pairs"] == 7
    assert summary["duplicate_pairs"] == 0
    assert summary["positive_pairs"] == 4
    assert summary["empty_pairs"] == 3
    assert summary["ai_item_reviewed_pairs"] == 7
    assert summary["user_confirmed_case_pairs"] == 2
    assert summary["user_confirmed_case_matches_t16"] == 2
    assert summary["user_confirmed_case_conflicts_t16"] == 0
    assert summary["independent_human_blind_review_pairs"] == 0
    assert summary["human_spot_check_pairs"] == 0
    assert summary["human_ai_agreement"] is None
    assert summary["human_ai_agreement_status"] == "无样本"

    provenance = dev1["reviewed_provenance"][DEV_1_A]
    assert provenance["final"]["facets"] == ["F1"]
    assert provenance["final"]["source"] == "user_confirmed_case"
    assert provenance["confirmed_case"]["case_id"] == "DEV-001-A"
    assert provenance["ai_review"]["status"] == "supported"
    assert provenance["ai_review"]["facets"] == ["F1"]
    assert provenance["initial_screen"]["v2_facets"] == []
    assert provenance["initial_screen"]["v2_source"] == "ai_agent_screen_accepted"
    assert provenance["human_review_claimed"] is False
    assert "adjudication" in provenance
    assert provenance["equivalent_evidence_proposal"]["proposed_facets"] == ["F1"]

    changed = dev1["reviewed_provenance"][DEV_1_C]
    assert changed["final"]["source"] == "ai_evidence_review"
    assert changed["final"]["facets"] == []
    assert changed["ai_review"]["status"] == "reviewed_no_support"
    assert changed["initial_screen"]["v2_facets"] == ["F1"]


def test_repeated_merge_and_artifact_write_are_idempotent_and_preserve_old_files(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import (
        build_frozen_annotation,
        write_frozen_artifacts,
    )

    fixture = build_fixture(tmp_path)
    kwargs = _build_kwargs(fixture)
    first = build_frozen_annotation(**kwargs)
    second = build_frozen_annotation(**kwargs)
    assert first["annotation"] == second["annotation"]
    assert first["quality_report"] == second["quality_report"]

    output_root = tmp_path / "freeze-out"
    written_first = write_frozen_artifacts(first, output_root=output_root)
    assert written_first["ok"] is True
    assert written_first["written"] is True
    annotation_path = Path(written_first["annotation_path"])
    report_path = Path(written_first["quality_report_path"])
    assert annotation_path.is_file()
    assert report_path.is_file()
    assert (output_root / "quality-report.md").is_file()
    assert (output_root / "manifest.json").is_file()
    annotation_bytes = annotation_path.read_bytes()
    report_bytes = report_path.read_bytes()

    written_second = write_frozen_artifacts(second, output_root=output_root)
    assert written_second["ok"] is True
    assert written_second["written"] is False
    assert annotation_path.read_bytes() == annotation_bytes
    assert report_path.read_bytes() == report_bytes

    conflicting = copy.deepcopy(second)
    conflicting["annotation"]["questions"]["DEV-001"]["reviewed_pool"][DEV_1_A] = []
    conflict = write_frozen_artifacts(
        conflicting, output_root=output_root
    )
    assert conflict["ok"] is False
    assert any(
        item["kind"] == "immutable_conflict"
        for item in conflict["conflicts"]
    )
    assert annotation_path.read_bytes() == annotation_bytes
    assert report_path.read_bytes() == report_bytes


def test_t15_confirmed_case_takes_priority_and_records_t16_conflict(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path)
    state_path = (
        fixture["review_root"]
        / "splits"
        / "dev"
        / "review_state.json"
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    pair = state["questions"]["DEV-001"]["pairs"][DEV_1_A]
    pair["review"]["facets"] = ["F1", "F2"]
    pair["review"]["quotes"].append(
        {"facet": "F2", "quote": "F1 alpha evidence"}
    )
    _persist_review_state(state_path, state)

    result = build_frozen_annotation(**_build_kwargs(fixture))

    assert result["ok"] is True
    assert result["annotation"]["questions"]["DEV-001"]["reviewed_pool"][DEV_1_A] == [
        "F1"
    ]
    conflicts = [
        item
        for item in result["quality_report"]["conflicts"]
        if item["kind"] == "confirmed_case_t16_conflict"
    ]
    assert len(conflicts) == 1
    assert conflicts[0]["question_id"] == "DEV-001"
    assert conflicts[0]["chunk_id"] == DEV_1_A
    assert conflicts[0]["resolution"] == "keep_t15_confirmed_case"
    assert conflicts[0]["final_facets"] == ["F1"]
    summary = result["quality_report"]["summary"]
    assert summary["user_confirmed_case_conflicts_t16"] == 1
    assert summary["user_confirmed_case_matches_t16"] == 1
    provenance = result["annotation"]["questions"]["DEV-001"][
        "reviewed_provenance"
    ][DEV_1_A]
    assert provenance["ai_review"]["facets"] == ["F1", "F2"]
    assert provenance["final"]["facets"] == ["F1"]
    assert provenance["adjudication"]["resolution"] == "keep_t15_confirmed_case"


def _review_paths(fixture: dict) -> tuple[Path, Path]:
    split_dir = fixture["review_root"] / "splits" / "dev"
    return split_dir / "review_state.json", split_dir / "decisions.json"


def _load_json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_file(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _persist_review_state(
    state_path: Path,
    state: dict,
    *,
    bump_version: bool = True,
) -> None:
    """写入新的复核版本、不可变快照、当前投影与决策导出。"""
    from myagent.evidence_review import decisions_payload, review_snapshot

    if bump_version:
        state["review_version"] = int(state.get("review_version", 0)) + 1
    snapshot = review_snapshot(state)
    split_dir = state_path.parent
    _write_json_file(state_path, state)
    _write_json_file(
        split_dir
        / "versions"
        / f"review-v{state['review_version']:04d}.json",
        snapshot,
    )
    _write_json_file(split_dir / "current_review.json", snapshot)
    _write_json_file(
        split_dir / "decisions.json",
        decisions_payload(state),
    )


def _set_pair_review(
    fixture: dict,
    question_id: str,
    chunk_id: str,
    *,
    facets: list[str] | None = None,
    status: str | None = None,
) -> None:
    state_path, decisions_path = _review_paths(fixture)
    state = _load_json_file(state_path)
    pair = state["questions"][question_id]["pairs"][chunk_id]
    if facets is not None:
        pair["review"]["facets"] = list(facets)
    if status is not None:
        pair["review_status"] = status
    _persist_review_state(state_path, state)


def test_missing_pending_stale_and_unresolved_pairs_block_with_affected_configs(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import (
        build_frozen_annotation,
        write_frozen_artifacts,
    )

    fixture = build_fixture(tmp_path)
    state_path, decisions_path = _review_paths(fixture)
    original_state = state_path.read_text(encoding="utf-8")
    original_decisions = decisions_path.read_text(encoding="utf-8")

    state = _load_json_file(state_path)
    del state["questions"]["DEV-001"]["pairs"][DEV_1_C]
    _persist_review_state(state_path, state)

    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert result["status"] == "blocked"
    blocked = result["blocked"]
    assert any(
        item["question_id"] == "DEV-001" and item["chunk_id"] == DEV_1_C
        for item in blocked["missing_pairs"]
    )
    assert result["annotation"]["questions"]["DEV-001"]["pending"] == [DEV_1_C]
    assert DEV_1_C not in result["annotation"]["questions"]["DEV-001"][
        "reviewed_pool"
    ]
    affected = next(
        item
        for item in blocked["affected_configs"]
        if item["question_id"] == "DEV-001"
        and item["chunk_id"] == DEV_1_C
    )
    labels = {row["config_label"] for row in affected["configs"]}
    assert labels == {"P1 BM25 直接", "P1 BM25 重排", "P2 Dense 直接"}
    assert all(
        row["pending_chunk_ids"] == [DEV_1_C]
        for row in affected["configs"]
    )

    output_root = tmp_path / "blocked-out"
    written = write_frozen_artifacts(result, output_root=output_root)
    assert written["ok"] is False
    assert Path(written["blocked_report_path"]).is_file()
    assert not (
        output_root / "annotations" / "review-v0004.json"
    ).exists()

    # 补审恢复后可在同一输出目录续跑并写出正式冻结版。
    state_path.write_text(original_state, encoding="utf-8", newline="\n")
    decisions_path.write_text(
        original_decisions, encoding="utf-8", newline="\n"
    )
    resumed = build_frozen_annotation(**_build_kwargs(fixture))
    assert resumed["ok"] is True
    resumed_written = write_frozen_artifacts(
        resumed, output_root=output_root
    )
    assert resumed_written["ok"] is True
    assert (
        output_root / "annotations" / "review-v0004.json"
    ).is_file()

    for status, bucket in (
        ("pending", "pending_pairs"),
        ("stale", "stale_pairs"),
        ("unresolved", "unresolved_pairs"),
    ):
        case_dir = tmp_path / f"case-{status}"
        case_fixture = build_fixture(case_dir)
        _set_pair_review(
            case_fixture,
            "DEV-001",
            DEV_1_C,
            status=status,
        )
        case_result = build_frozen_annotation(**_build_kwargs(case_fixture))
        assert case_result["ok"] is False
        assert case_result["status"] == "blocked"
        assert any(
            item["question_id"] == "DEV-001"
            and item["chunk_id"] == DEV_1_C
            and item["status"] == status
            for item in case_result["blocked"][bucket]
        )


def test_missing_ideal_positives_and_uncovered_required_facets_block(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation
    from myagent.pilot_label_corrections import apply_confirmed_cases

    fixture = build_fixture(tmp_path / "missing-ideal")
    _set_pair_review(
        fixture, "DEV-002", DEV_2_X, facets=[], status="reviewed_no_support"
    )
    _set_pair_review(
        fixture, "DEV-002", DEV_2_Y, facets=[], status="reviewed_no_support"
    )
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert result["status"] == "blocked"
    assert any(
        item["question_id"] == "DEV-002"
        for item in result["blocked"]["missing_ideal_positive_questions"]
    )
    assert result["quality_report"]["summary"][
        "missing_ideal_positive_questions"
    ] == 1

    # 清除 DEV-001 的 F1 全部正例，保留 F2 正例：触发要点未覆盖。
    fixture = build_fixture(tmp_path / "uncovered-facets")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"][0]["target_facets"] = ["F2"]
    _write_json_file(fixture["confirmed_cases_path"], cases)
    revised_v3_path = tmp_path / "uncovered-facets" / "review-v0003-alt.json"
    reapplied = apply_confirmed_cases(
        fixture["confirmed_cases_path"],
        base_annotation=fixture["base_annotation_path"],
        question_root=fixture["question_root"],
        chunks_path=fixture["chunks_path"],
        pool_path=fixture["pool_path"],
        output_path=revised_v3_path,
    )
    assert reapplied["ok"] is True
    fixture["confirmed_annotation_path"] = revised_v3_path
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert result["status"] == "blocked"
    uncovered = result["blocked"]["uncovered_required_facets_questions"]
    assert any(
        item["question_id"] == "DEV-001"
        and item["missing_facets"] == ["F1"]
        for item in uncovered
    )
    assert not result["blocked"]["missing_ideal_positive_questions"]


def test_version_pool_rule_and_confirmed_annotation_mismatches_block(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    def conflict_kinds(result: dict) -> set[str]:
        return {item["kind"] for item in result["conflicts"]}

    base_dir = tmp_path / "base-version"
    fixture = build_fixture(base_dir)
    base = _load_json_file(fixture["base_annotation_path"])
    base["annotation_version"] = 1
    _write_json_file(fixture["base_annotation_path"], base)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert result["status"] == "conflict"
    assert "annotation_version" in conflict_kinds(result)

    base_dir = tmp_path / "base-pool"
    fixture = build_fixture(base_dir)
    base = _load_json_file(fixture["base_annotation_path"])
    base["pool_version"] = "wrong-pool-version"
    _write_json_file(fixture["base_annotation_path"], base)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "pool_version_mismatch" in conflict_kinds(result)

    state_dir = tmp_path / "state-pool"
    fixture = build_fixture(state_dir)
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    state["pool_version"] = "wrong-pool-version"
    _write_json_file(state_path, state)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "pool_version_mismatch" in conflict_kinds(result)

    state_dir = tmp_path / "state-annotation-version"
    fixture = build_fixture(state_dir)
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    state["source_annotation_version"] = 99
    _write_json_file(state_path, state)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert "annotation_version" in conflict_kinds(result)

    state_dir = tmp_path / "state-rule"
    fixture = build_fixture(state_dir)
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    state["rule_version"] = "other-rule"
    _write_json_file(state_path, state)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert "rule_version_mismatch" in conflict_kinds(result)

    revised_dir = tmp_path / "revised-mismatch"
    fixture = build_fixture(revised_dir)
    revised = _load_json_file(fixture["confirmed_annotation_path"])
    revised["questions"]["DEV-001"]["reviewed_pool"][DEV_1_C] = []
    _write_json_file(fixture["confirmed_annotation_path"], revised)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "confirmed_annotation_mismatch" in conflict_kinds(result)


def test_target_facets_out_of_question_block_and_quotes_are_verified(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path / "bad-target")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"][0]["target_facets"] = ["F3"]
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "invalid_target_facets"
        for item in result["conflicts"]
    )

    fixture = build_fixture(tmp_path / "bad-quote")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"][0]["source_quote"] = "quote not present in chunk"
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "confirmed_case_quote_missing"
        for item in result["conflicts"]
    )

    fixture = build_fixture(tmp_path / "bad-chunk-sha")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"][0]["chunk_text_sha256"] = "0" * 64
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "confirmed_case_chunk_mismatch"
        for item in result["conflicts"]
    )

    fixture = build_fixture(tmp_path / "bad-pair")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"][0]["chunk_id"] = "unknown:chunk:id"
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "confirmed_case_pair_missing"
        for item in result["conflicts"]
    )


def test_confirmed_cases_for_other_split_are_ignored_and_missing_cases_not_claimed(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path / "other-split")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"].append(
        {
            "case_id": "VAL-001-A",
            "question_id": "VAL-001",
            "chunk_id": VAL_1_V,
            "base_facets": [],
            "target_facets": ["F1"],
        }
    )
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is True
    summary = result["quality_report"]["summary"]
    assert summary["confirmed_case_ignored_other_split"] == 1
    assert summary["user_confirmed_case_pairs"] == 2
    assert "VAL-001" not in result["annotation"]["questions"]
    assert len(result["annotation"]["label_freeze"]["ignored_confirmed_cases"]) == 1

    fixture = build_fixture(tmp_path / "no-cases")
    kwargs = _build_kwargs(fixture)
    kwargs["confirmed_cases"] = None
    kwargs["confirmed_annotation"] = None
    result = build_frozen_annotation(**kwargs)
    assert result["ok"] is True
    summary = result["quality_report"]["summary"]
    assert summary["user_confirmed_case_pairs"] == 0
    assert (
        result["quality_report"]["source_versions"]["confirmed_cases_sha256"]
        is None
    )
    provenance = result["annotation"]["questions"]["DEV-001"][
        "reviewed_provenance"
    ][DEV_1_A]
    assert provenance["confirmed_case"] is None
    assert provenance["final"]["source"] == "ai_evidence_review"


def test_duplicate_decisions_and_proposals_are_deduplicated_or_detected(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path / "same-decision")
    _, decisions_path = _review_paths(fixture)
    decisions = _load_json_file(decisions_path)
    decisions["decisions"].append(copy.deepcopy(decisions["decisions"][0]))
    _write_json_file(decisions_path, decisions)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is True
    summary = result["quality_report"]["summary"]
    assert summary["duplicate_decision_pairs"] == 1
    assert summary["duplicate_pairs"] == 1
    assert summary["unique_pairs"] == 7
    assert summary["positive_pairs"] == 4

    fixture = build_fixture(tmp_path / "conflicting-decision")
    _, decisions_path = _review_paths(fixture)
    decisions = _load_json_file(decisions_path)
    duplicate = copy.deepcopy(decisions["decisions"][0])
    duplicate["facets"] = ["F1"] if not duplicate["facets"] else []
    decisions["decisions"].append(duplicate)
    _write_json_file(decisions_path, decisions)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "duplicate_review_decision"
        for item in result["conflicts"]
    )

    fixture = build_fixture(tmp_path / "same-proposal")
    proposals_path = (
        fixture["review_root"]
        / "splits"
        / "dev"
        / "equivalent_evidence_proposals.json"
    )
    proposals = _load_json_file(proposals_path)
    proposals["proposals"].append(
        copy.deepcopy(proposals["proposals"][0])
    )
    _write_json_file(proposals_path, proposals)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is True
    summary = result["quality_report"]["summary"]
    assert summary["duplicate_proposal_pairs"] == 1
    assert summary["equivalent_evidence_proposals"] == 3

    fixture = build_fixture(tmp_path / "conflicting-proposal")
    proposals_path = (
        fixture["review_root"]
        / "splits"
        / "dev"
        / "equivalent_evidence_proposals.json"
    )
    proposals = _load_json_file(proposals_path)
    duplicate = copy.deepcopy(proposals["proposals"][0])
    duplicate["rationale"] = "另一份不一致的等价证据理由。"
    proposals["proposals"].append(duplicate)
    _write_json_file(proposals_path, proposals)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "duplicate_proposal"
        for item in result["conflicts"]
    )

    fixture = build_fixture(tmp_path / "duplicate-json-key")
    text = fixture["base_annotation_path"].read_text(encoding="utf-8")
    text = text.rstrip()[:-1] + ', "annotation_version": 2\n}\n'
    fixture["base_annotation_path"].write_text(
        text, encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError, match="重复键"):
        build_frozen_annotation(**_build_kwargs(fixture))

    fixture = build_fixture(tmp_path / "duplicate-case")
    cases = _load_json_file(fixture["confirmed_cases_path"])
    cases["cases"].append(copy.deepcopy(cases["cases"][0]))
    _write_json_file(fixture["confirmed_cases_path"], cases)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["kind"] == "duplicate_confirmed_case"
        for item in result["conflicts"]
    )


def test_review_snapshots_decisions_and_quotes_are_strict(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    def conflict_kinds(result: dict) -> set[str]:
        return {item["kind"] for item in result["conflicts"]}

    fixture = build_fixture(tmp_path / "missing-snapshot")
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    snapshot_path = (
        state_path.parent
        / "versions"
        / f"review-v{int(state['review_version']):04d}.json"
    )
    snapshot_path.unlink()
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "review_snapshot_missing" in conflict_kinds(result)

    fixture = build_fixture(tmp_path / "tampered-snapshot")
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    snapshot_path = (
        state_path.parent
        / "versions"
        / f"review-v{int(state['review_version']):04d}.json"
    )
    snapshot = _load_json_file(snapshot_path)
    first_pair = next(
        iter(snapshot["questions"]["DEV-001"]["pairs"].values())
    )
    first_pair["status"] = "pending"
    _write_json_file(snapshot_path, snapshot)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "review_snapshot_mismatch" in conflict_kinds(result)

    fixture = build_fixture(tmp_path / "legacy-snapshot")
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    snapshot_path = (
        state_path.parent
        / "versions"
        / f"review-v{int(state['review_version']):04d}.json"
    )
    legacy_snapshot = _load_json_file(snapshot_path)
    legacy_snapshot.pop("source_annotation_pool_version", None)
    _write_json_file(snapshot_path, legacy_snapshot)
    assert build_frozen_annotation(**_build_kwargs(fixture))["ok"] is True

    fixture = build_fixture(tmp_path / "wrong-source-pool")
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    state["source_annotation_pool_version"] = "wrong-source-pool"
    _persist_review_state(state_path, state)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "source_annotation_pool_version_mismatch" in conflict_kinds(
        result
    )

    fixture = build_fixture(tmp_path / "missing-source-pool")
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    state.pop("source_annotation_pool_version", None)
    _persist_review_state(state_path, state)
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert "source_annotation_pool_version_missing" in conflict_kinds(
        result
    )

    fixture = build_fixture(tmp_path / "missing-old-version")
    state_path, _ = _review_paths(fixture)
    (state_path.parent / "versions" / "review-v0001.json").unlink()
    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is True
    assert (
        result["quality_report"]["trace"]["old_versions_preserved"]
        is False
    )

    fixture = build_fixture(tmp_path / "decision-tamper")
    _, decisions_path = _review_paths(fixture)
    original_bytes = decisions_path.read_bytes()
    original = _load_json_file(decisions_path)

    decision_cases = [
        (
            lambda payload: payload.update({"decisions": {}}),
            "review_decisions_invalid",
        ),
        (
            lambda payload: payload["decisions"].append("not-an-object"),
            "review_decision_invalid",
        ),
        (
            lambda payload: payload["decisions"].append(
                {
                    **copy.deepcopy(payload["decisions"][0]),
                    "chunk_id": "not-in-pool",
                }
            ),
            "review_decision_unknown_pair",
        ),
        (
            lambda payload: payload["decisions"][0].pop(
                "pair_identity_sha256"
            ),
            "review_decision_missing_fields",
        ),
        (
            lambda payload: payload["decisions"][0].update(
                {"unexpected_field": "x"}
            ),
            "review_decision_extra_fields",
        ),
        (
            lambda payload: payload["decisions"][0].update(
                {"facets": ["F9"]}
            ),
            "review_decision_mismatch",
        ),
        (
            lambda payload: payload["decisions"].pop(0),
            "review_decision_missing_pair",
        ),
        (
            lambda payload: payload.update(
                {
                    "review_version": int(
                        payload["review_version"]
                    )
                    + 1
                }
            ),
            "review_decision_metadata_mismatch",
        ),
        (
            lambda payload: payload["counts"].update(
                {
                    "total_pairs": int(
                        payload["counts"]["total_pairs"]
                    )
                    + 1
                }
            ),
            "review_decision_metadata_mismatch",
        ),
    ]
    for mutate, expected_kind in decision_cases:
        payload = copy.deepcopy(original)
        mutate(payload)
        _write_json_file(decisions_path, payload)
        result = build_frozen_annotation(**_build_kwargs(fixture))
        assert result["ok"] is False
        assert expected_kind in conflict_kinds(result)
        decisions_path.write_bytes(original_bytes)


def test_review_quotes_require_minimum_length_visibility_and_full_coverage(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    def build_with_quote(
        folder: str,
        *,
        facets: list[str] | None = None,
        quotes: list[dict],
    ) -> dict:
        fixture = build_fixture(tmp_path / folder)
        state_path, _ = _review_paths(fixture)
        state = _load_json_file(state_path)
        pair = state["questions"]["DEV-001"]["pairs"][DEV_1_A]
        if facets is not None:
            pair["review"]["facets"] = facets
        pair["review"]["quotes"] = quotes
        _persist_review_state(state_path, state)
        return build_frozen_annotation(**_build_kwargs(fixture))

    short = build_with_quote(
        "too-short",
        quotes=[{"facet": "F1", "quote": "F1"}],
    )
    assert short["ok"] is False
    assert any(
        item["kind"] == "review_quote_invalid"
        and "过短" in item.get("detail", "")
        for item in short["conflicts"]
    )

    invisible = build_with_quote(
        "invisible",
        quotes=[
            {
                "facet": "F1",
                "quote": "not present in the chunk text",
            }
        ],
    )
    assert invisible["ok"] is False
    assert any(
        item["kind"] == "review_quote_missing"
        and "不可见" in item.get("detail", "")
        for item in invisible["conflicts"]
    )

    uncovered = build_with_quote(
        "uncovered-facet",
        facets=["F1", "F2"],
        quotes=[
            {
                "facet": "F1",
                "quote": "evaluates whether retrieved passages are relevant",
            }
        ],
    )
    assert uncovered["ok"] is False
    assert any(
        item["kind"] == "review_quote_invalid"
        and "缺少可核验短引" in item.get("detail", "")
        for item in uncovered["conflicts"]
    )


@pytest.mark.parametrize("change", ("version", "question", "facets"))
def test_question_changes_mark_review_pairs_stale(
    tmp_path: Path, change: str
) -> None:
    from myagent.evidence_review import initialize_review
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path / change)
    pool_path = fixture["pool_root"] / "pool" / "pool.json"
    pool = _load_json_file(pool_path)
    pool["pool_version"] = f"fixture-freeze-pool-v2-{change}"
    pool_snapshot = pool["questions"]["DEV-001"]["question_snapshot"]
    question_path = fixture["question_root"] / "dev" / "DEV-001.json"
    question = _load_json_file(question_path)
    if change == "version":
        pool_snapshot["version"] = 2
        question["version"] = 2
    elif change == "question":
        changed = "改写后的 DEV-001 问题是什么？"
        pool_snapshot["question"] = changed
        question["question"] = changed
        question["standalone_query"] = changed
    else:
        pool_snapshot["facets"] = {
            **dict(pool_snapshot["facets"]),
            "F3": "新增要点三",
        }
        question["facets"] = {
            **dict(question["facets"]),
            "F3": "新增要点三",
        }
    pool["questions"]["DEV-001"]["question"] = question["question"]
    pool["questions"]["DEV-001"]["question_version"] = question["version"]
    _write_json_file(pool_path, pool)
    _write_json_file(question_path, question)
    confirmed_cases = _load_json_file(fixture["confirmed_cases_path"])
    confirmed_cases["pool_version"] = pool["pool_version"]
    confirmed_question = confirmed_cases["questions"]["DEV-001"]
    for field in (
        "version",
        "question",
        "standalone_query",
        "facets",
        "paper_ids",
    ):
        confirmed_question[field] = copy.deepcopy(question[field])
    confirmed_question["fingerprint"] = _canonical_sha256(
        {
            "id": question["id"],
            "version": question["version"],
            "question": question["question"],
            "standalone_query": question["standalone_query"],
            "facets": question["facets"],
            "paper_ids": question["paper_ids"],
        }
    )
    _write_json_file(fixture["confirmed_cases_path"], confirmed_cases)
    for annotation_path in (
        fixture["pool_root"] / "current_annotations.json",
        fixture["base_annotation_path"],
        fixture["confirmed_annotation_path"],
    ):
        annotation = _load_json_file(annotation_path)
        annotation["pool_version"] = pool["pool_version"]
        _write_json_file(annotation_path, annotation)

    synced = initialize_review(
        fixture["pool_root"],
        fixture["review_root"],
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
        now="2026-12-22T00:10:00+00:00",
    )
    assert synced["stale_pairs"] >= 1

    result = build_frozen_annotation(**_build_kwargs(fixture))
    assert result["ok"] is False
    assert any(
        item["question_id"] == "DEV-001"
        and item["chunk_id"] == DEV_1_A
        for item in result["blocked"]["stale_pairs"]
    )


def test_freeze_manifest_verification_rejects_missing_extra_and_bad_entries(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import (
        build_frozen_annotation,
        verify_frozen_artifacts,
        write_frozen_artifacts,
    )

    fixture = build_fixture(tmp_path)
    frozen = build_frozen_annotation(**_build_kwargs(fixture))
    output_root = tmp_path / "freeze-out"
    written = write_frozen_artifacts(frozen, output_root=output_root)
    assert written["ok"] is True
    assert verify_frozen_artifacts(frozen, output_root=output_root)["ok"] is True

    manifest_path = output_root / "manifest.json"
    original_bytes = manifest_path.read_bytes()
    baseline = _load_json_file(manifest_path)

    def verify_mutation(
        mutate,
        expected_false_check: str,
    ) -> None:
        payload = copy.deepcopy(baseline)
        mutate(payload)
        _write_json_file(manifest_path, payload)
        verified = verify_frozen_artifacts(
            frozen, output_root=output_root
        )
        assert verified["ok"] is False
        checks = {item["name"]: item for item in verified["checks"]}
        assert checks[expected_false_check]["ok"] is False
        manifest_path.write_bytes(original_bytes)

    verify_mutation(
        lambda payload: payload["files"].pop(),
        "manifest_paths_exact",
    )
    verify_mutation(
        lambda payload: payload["files"].append(
            {
                "path": "unexpected.json",
                "role": "unexpected",
                "bytes": 0,
                "sha256": "0" * 64,
            }
        ),
        "manifest_paths_exact",
    )
    verify_mutation(
        lambda payload: payload["files"].append(
            copy.deepcopy(payload["files"][0])
        ),
        "manifest_unique_paths",
    )
    first_path = baseline["files"][0]["path"]
    verify_mutation(
        lambda payload: payload["files"][0].update(
            {"bytes": int(payload["files"][0]["bytes"]) + 1}
        ),
        f"manifest_bytes:{first_path}",
    )
    verify_mutation(
        lambda payload: payload["files"][0].update(
            {"sha256": "0" * 64}
        ),
        f"manifest_sha256:{first_path}",
    )
    verify_mutation(
        lambda payload: payload["files"].append("not-an-object"),
        "manifest_files_objects",
    )


def test_out_of_pool_proposal_promotes_new_pool_and_freezes_rescore_chain(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        add_equivalent_evidence_proposals,
        export_blind_view,
        import_review_decisions,
        initialize_review,
        promote_equivalent_evidence_proposals,
    )
    from myagent.label_freeze import build_frozen_annotation
    from myagent.label_rescore import build_label_freeze_rescore

    fixture = build_fixture(tmp_path)
    new_chunk_id = "selfrag:1-introduction:l61-70:c6000-7000:new"
    new_text = (
        "Self-RAG checks whether the generated output is supported "
        "by the passage. F2 delta evidence."
    )
    new_chunk = {
        "chunk_id": new_chunk_id,
        "paper_id": "selfrag",
        "title": "selfrag",
        "section": "1 Introduction",
        "section_heading_line": 1,
        "line_start": 61,
        "line_end": 70,
        "char_start": 6000,
        "char_end": 7000,
        "source_path": "reference/corpus/papers/text/selfrag.txt",
        "text": new_text,
        "text_sha256": _text_sha256(new_text),
    }
    with fixture["chunks_path"].open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(new_chunk, ensure_ascii=False) + "\n"
        )

    proposal = {
        "question_id": "DEV-001",
        "chunk_id": new_chunk_id,
        "proposed_facets": ["F2"],
        "quote": "checks whether the generated output is supported by the passage",
        "rationale": "池外候选块的可见原句直接支持生成回答有依据这一要点。",
    }
    proposed = add_equivalent_evidence_proposals(
        fixture["review_root"],
        "dev",
        [proposal],
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
        now="2026-12-22T00:20:00+00:00",
    )
    assert proposed["out_of_pool_proposals"] == 1

    pre_freeze = build_frozen_annotation(**_build_kwargs(fixture))
    assert pre_freeze["ok"] is False
    assert any(
        item["kind"] == "proposal_pair_not_in_pool"
        for item in pre_freeze["conflicts"]
    )
    assert (
        pre_freeze["quality_report"]["summary"]["proposals_new_candidates"]
        == 1
    )

    promoted_pool = tmp_path / "promoted-pool"
    promoted = promote_equivalent_evidence_proposals(
        fixture["review_root"],
        "dev",
        output_pool_root=promoted_pool,
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
        now="2026-12-22T00:21:00+00:00",
    )
    assert promoted["changed"] is True
    assert [item["chunk_id"] for item in promoted["added_pairs"]] == [
        new_chunk_id
    ]
    promoted_annotation = _load_json_file(fixture["base_annotation_path"])
    promoted_annotation["pool_version"] = promoted["pool_version"]
    promoted_annotation_path = promoted_pool / "current_annotations.json"
    _write_json_file(promoted_annotation_path, promoted_annotation)
    promoted_v3_annotation = _load_json_file(
        fixture["confirmed_annotation_path"]
    )
    promoted_v3_annotation["pool_version"] = promoted["pool_version"]
    promoted_v3_annotation_path = promoted_pool / "review-v0003.json"
    _write_json_file(
        promoted_v3_annotation_path, promoted_v3_annotation
    )

    synced = initialize_review(
        promoted_pool,
        fixture["review_root"],
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
        now="2026-12-22T00:22:00+00:00",
    )
    assert synced["candidate_added_pairs"] == 1

    pending_view = export_blind_view(
        fixture["review_root"], "dev", pending_only=True
    )
    assert len(pending_view["items"]) == 1
    assert pending_view["items"][0]["text"] == new_text
    imported = import_review_decisions(
        fixture["review_root"],
        "dev",
        [
            {
                "question_id": "DEV-001",
                "review_item_id": pending_view["items"][0][
                    "review_item_id"
                ],
                "status": "supported",
                "facets": ["F2"],
                "quotes": [
                    {
                        "facet": "F2",
                        "quote": "checks whether the generated output is supported by the passage",
                    }
                ],
                "rationale": "提升块内原句直接支持 F2。",
                "reviewer_id": "codex-ai-reviewer",
                "model": "codex",
                "rule_version": "evidence-review-v1",
            }
        ],
        now="2026-12-22T00:23:00+00:00",
    )
    assert imported["changed"] == 1

    kwargs = _build_kwargs(fixture)
    kwargs["pool_root"] = promoted_pool
    kwargs["base_annotation"] = promoted_annotation_path
    frozen = build_frozen_annotation(**kwargs)
    assert frozen["ok"] is True
    assert frozen["quality_report"]["summary"]["proposals_new_candidates"] == 0
    assert frozen["quality_report"]["summary"]["proposals_already_in_pool"] == 4
    assert (
        frozen["annotation"]["questions"]["DEV-001"]["reviewed_pool"][
            new_chunk_id
        ]
        == ["F2"]
    )

    rescored = build_label_freeze_rescore(
        evidence_package=fixture["evidence_package"],
        v2_annotation=promoted_annotation_path,
        v3_annotation=promoted_v3_annotation_path,
        merged_annotation=frozen["annotation"],
        verify_repeatability=False,
    )
    assert rescored["ok"] is True


def test_rescore_compares_three_versions_with_fixed_rankings_and_writes_outputs(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation
    from myagent.label_rescore import (
        build_label_freeze_rescore,
        render_rescore_markdown,
        write_label_rescore_results,
    )

    fixture = build_fixture(tmp_path)
    frozen = build_frozen_annotation(**_build_kwargs(fixture))
    assert frozen["ok"] is True

    result = build_label_freeze_rescore(
        evidence_package=fixture["evidence_package"],
        v2_annotation=fixture["base_annotation_path"],
        v3_annotation=fixture["confirmed_annotation_path"],
        merged_annotation=frozen["annotation"],
        verify_repeatability=True,
    )
    assert result["ok"] is True
    report = result["report"]
    assert report["report_version"] == "label-freeze-rescore-v1"
    assert report["fixed_rankings"]["config_count"] == 3
    assert report["fixed_rankings"]["question_count"] == 2
    assert report["fixed_rankings"]["record_count"] == 6
    assert report["fixed_rankings"]["rankings_identical_across_versions"] is True
    assert all(check["ok"] for check in report["checks"])
    assert report["repeatability"]["checked"] is True
    assert report["repeatability"]["identical"] is True

    for key in ("v2", "v3", "merged"):
        version = report["versions"][key]
        assert version["record_count"] == 6
        assert version["config_count"] == 3
        assert version["pair_comparisons_count"] == 3
        assert version["paired_across_configs_count"] == 2
    assert [
        row["common_valid_count"]
        for row in report["common_valid_denominator"]["configs"]
    ] == [2, 2, 2]
    assert report["common_valid_denominator"]["unpaired_total"] == 0

    changes = report["annotation_changes"]
    assert len(changes["v2_to_v3"]) == 2
    assert len(changes["v3_to_merged"]) == 2
    assert len(changes["v2_to_merged"]) == 4
    assert report["version_comparisons"]["v2_to_v3"][
        "changed_question_ids"
    ] == ["DEV-001"]
    assert report["version_comparisons"]["v3_to_merged"][
        "changed_question_ids"
    ] == ["DEV-001"]
    assert report["version_comparisons"]["v2_to_merged"][
        "changed_question_ids"
    ] == ["DEV-001"]
    for key in ("v2_to_v3", "v3_to_merged", "v2_to_merged"):
        comparison = report["version_comparisons"][key]
        assert comparison["pair_comparisons_total"] == 3
        assert comparison["ranking_identical"] is True
        assert comparison["denominator_differences"] == []
        assert (
            comparison["pair_comparisons_changed_count"]
            <= comparison["pair_comparisons_any_changed_count"]
            <= comparison["pair_comparisons_total"]
        )

    deterministic = build_label_freeze_rescore(
        evidence_package=fixture["evidence_package"],
        v2_annotation=fixture["base_annotation_path"],
        v3_annotation=fixture["confirmed_annotation_path"],
        merged_annotation=frozen["annotation"],
        verify_repeatability=False,
    )
    assert deterministic["report"]["report_id"] == report["report_id"]

    output_root = tmp_path / "rescore-out"
    summary_path = tmp_path / "rescore-summary.json"
    written = write_label_rescore_results(
        result, output_root=output_root, summary_path=summary_path
    )
    report_path = Path(written["report_path"])
    markdown_path = Path(written["markdown_path"])
    manifest_path = Path(written["manifest_path"])
    assert report_path.is_file()
    assert markdown_path.is_file()
    assert manifest_path.is_file()
    assert summary_path.is_file()
    assert "三版本成绩" in markdown_path.read_text(encoding="utf-8")
    assert "三版本成绩" in render_rescore_markdown(report)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = report_path.parent / entry["path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

    # 重复写出保持字节一致。
    report_bytes = report_path.read_bytes()
    markdown_bytes = markdown_path.read_bytes()
    repeated = write_label_rescore_results(
        result, output_root=output_root, summary_path=summary_path
    )
    assert repeated["report_id"] == written["report_id"]
    assert report_path.read_bytes() == report_bytes
    assert markdown_path.read_bytes() == markdown_bytes


def test_rescore_detects_unpaired_denominator_and_missing_pairs(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation
    from myagent.label_rescore import build_label_freeze_rescore

    fixture = build_fixture(tmp_path)
    frozen = build_frozen_annotation(**_build_kwargs(fixture))
    incomplete = copy.deepcopy(frozen["annotation"])
    del incomplete["questions"]["DEV-002"]["reviewed_pool"][DEV_2_Y]
    result = build_label_freeze_rescore(
        evidence_package=fixture["evidence_package"],
        v2_annotation=fixture["base_annotation_path"],
        v3_annotation=fixture["confirmed_annotation_path"],
        merged_annotation=incomplete,
        verify_repeatability=False,
    )
    assert result["ok"] is False
    report = result["report"]
    assert report["common_valid_denominator"]["unpaired_total"] > 0
    failed_names = {item["name"] for item in report["deviations"]}
    assert "common_valid_denominator" in failed_names


def test_freeze_is_isolated_per_split_and_preserves_t16_state(
    tmp_path: Path,
) -> None:
    from myagent.label_freeze import build_frozen_annotation

    fixture = build_fixture(tmp_path)
    state_path, _ = _review_paths(fixture)
    state_before = state_path.read_bytes()

    dev_result = build_frozen_annotation(**_build_kwargs(fixture))
    val_kwargs = _build_kwargs(fixture)
    val_kwargs["split"] = "val"
    val_result = build_frozen_annotation(**val_kwargs)

    assert dev_result["ok"] is True
    assert val_result["ok"] is True
    assert set(dev_result["annotation"]["questions"]) == {
        "DEV-001",
        "DEV-002",
    }
    assert set(val_result["annotation"]["questions"]) == {"VAL-001"}
    assert val_result["annotation"]["questions"]["VAL-001"][
        "reviewed_pool"
    ] == {VAL_1_V: ["F1"]}
    assert state_path.read_bytes() == state_before
    assert (
        fixture["review_root"] / "splits" / "val" / "review_state.json"
    ).is_file()


def test_label_freeze_cli_freeze_verify_versions_rescore_and_blocked(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path / "fixture")
    root = Path(__file__).resolve().parents[1]
    freeze_output = tmp_path / "freeze-cli"
    rescore_output = tmp_path / "rescore-cli"
    summary_output = tmp_path / "rescore-summary.json"

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "myagent",
                "label-freeze",
                *args,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    common_freeze_args = [
        "--pool-root",
        str(fixture["pool_root"]),
        "--question-root",
        str(fixture["question_root"]),
        "--chunks",
        str(fixture["chunks_path"]),
        "--base-annotation",
        str(fixture["base_annotation_path"]),
        "--confirmed-cases",
        str(fixture["confirmed_cases_path"]),
        "--confirmed-annotation",
        str(fixture["confirmed_annotation_path"]),
        "--review-root",
        str(fixture["review_root"]),
        "--split",
        "dev",
        "--annotation-version",
        "4",
        "--evidence-package",
        str(fixture["evidence_package"]),
    ]

    frozen = run_cli(
        "freeze",
        *common_freeze_args,
        "--output-root",
        str(freeze_output),
        "--frozen-at",
        "2026-12-22T00:00:02+00:00",
    )
    assert frozen.returncode == 0, frozen.stderr
    assert "status=frozen" in frozen.stdout
    assert "冻结 ID：" in frozen.stdout
    annotation_path = freeze_output / "annotations" / "review-v0004.json"
    assert annotation_path.is_file()
    annotation_bytes = annotation_path.read_bytes()

    repeated = run_cli(
        "freeze",
        *common_freeze_args,
        "--output-root",
        str(freeze_output),
        "--frozen-at",
        "2026-12-22T00:00:02+00:00",
    )
    assert repeated.returncode == 0, repeated.stderr
    assert annotation_path.read_bytes() == annotation_bytes

    verified = run_cli(
        "verify",
        *common_freeze_args,
        "--output-root",
        str(freeze_output),
    )
    assert verified.returncode == 0, verified.stderr
    assert "ok=True" in verified.stdout
    assert "[通过]" in verified.stdout

    versions = run_cli(
        "versions", "--output-root", str(freeze_output)
    )
    assert versions.returncode == 0, versions.stderr
    versions_payload = json.loads(versions.stdout)
    assert versions_payload["versions"][0]["annotation_version"] == 4

    rescored = run_cli(
        "rescore",
        "--evidence-package",
        str(fixture["evidence_package"]),
        "--v2-annotation",
        str(fixture["base_annotation_path"]),
        "--v3-annotation",
        str(fixture["confirmed_annotation_path"]),
        "--merged-annotation",
        str(annotation_path),
        "--output-root",
        str(rescore_output),
        "--summary-output",
        str(summary_output),
    )
    assert rescored.returncode == 0, rescored.stderr
    assert "三版本固定排名重算" in rescored.stdout
    assert summary_output.is_file()
    rescore_dirs = list(rescore_output.glob("label-freeze-rescore-*"))
    assert len(rescore_dirs) == 1
    assert (rescore_dirs[0] / "rescore-report.json").is_file()
    assert (rescore_dirs[0] / "rescore-report.md").is_file()

    # 缺审时返回非 0 并列出受影响题号与配置。
    state_path, _ = _review_paths(fixture)
    state = _load_json_file(state_path)
    del state["questions"]["DEV-001"]["pairs"][DEV_1_C]
    _persist_review_state(state_path, state)
    blocked_output = tmp_path / "blocked-cli"
    blocked = run_cli(
        "freeze",
        *common_freeze_args,
        "--output-root",
        str(blocked_output),
        "--frozen-at",
        "2026-12-22T00:00:02+00:00",
    )
    assert blocked.returncode == 2
    assert "status=blocked" in blocked.stdout
    assert DEV_1_C in blocked.stdout
    assert "P1 BM25 直接" in blocked.stdout
    assert not (
        blocked_output / "annotations" / "review-v0004.json"
    ).exists()

    missing_verify = run_cli(
        "verify",
        *common_freeze_args,
        "--output-root",
        str(tmp_path / "not-frozen"),
    )
    assert missing_verify.returncode == 2


def test_real_t18_freeze_and_rescore_acceptance_numbers(
    tmp_path: Path,
) -> None:
    """用真实试验数据核对 T18 验收口径（仅开发划分 12 题）。"""
    root = Path(__file__).resolve().parents[1]
    review_root = root / "data" / "retrieval" / "review-pilot-v4"
    evidence_package = (
        root / "data" / "retrieval" / "pilot-evidence-agent-v2"
    )
    if not (
        (review_root / "pool" / "pool.json").is_file()
        and (evidence_package / "manifest.json").is_file()
    ):
        pytest.skip("缺少真实 T18 试验输入")

    from myagent.label_freeze import build_frozen_annotation
    from myagent.label_rescore import build_label_freeze_rescore

    frozen = build_frozen_annotation(
        pool_root=review_root,
        question_root=root / "data" / "retrieval",
        chunks_path=root / "corpus" / "chunks.jsonl",
        base_annotation=review_root / "annotations" / "review-v0002.json",
        confirmed_cases=review_root / "inputs" / "confirmed-cases.json",
        confirmed_annotation=review_root
        / "annotations"
        / "review-v0003.json",
        review_root=(
            root / "data" / "retrieval" / "evidence-review-pilot-v1"
        ),
        split="dev",
        annotation_version=4,
        frozen_at="2026-12-22T00:00:02+00:00",
        evidence_package=evidence_package,
    )
    assert frozen["ok"] is True
    assert frozen["status"] == "frozen"
    summary = frozen["quality_report"]["summary"]
    assert summary["total_pairs"] == 596
    assert summary["unique_pairs"] == 596
    assert summary["positive_pairs"] == 62
    assert summary["empty_pairs"] == 534
    assert summary["ai_item_reviewed_pairs"] == 596
    assert summary["ai_changed_from_v2_pairs"] == 23
    assert summary["ai_changes_empty_to_support"] == 7
    assert summary["ai_changes_support_to_empty"] == 14
    assert summary["ai_changes_support_changed"] == 2
    assert summary["user_confirmed_case_pairs"] == 2
    assert summary["user_confirmed_case_matches_t16"] == 2
    assert summary["user_confirmed_case_conflicts_t16"] == 0
    assert summary["independent_human_blind_review_pairs"] == 0
    assert summary["human_spot_check_pairs"] == 0
    assert summary["human_ai_agreement"] is None
    assert summary["human_ai_agreement_status"] == "无样本"
    assert summary["legacy_screen_accepted_pairs"] == 262
    assert summary["reused_legacy_pairs"] == 0
    assert summary["equivalent_evidence_proposals"] == 7
    assert summary["proposals_already_in_pool"] == 7
    assert summary["proposals_new_candidates"] == 0
    assert summary["pending_pairs"] == 0
    assert summary["stale_pairs"] == 0
    assert summary["unresolved_pairs"] == 0
    assert summary["missing_pairs"] == 0
    assert summary["missing_ideal_positive_questions"] == 0
    assert not frozen["conflicts"]

    rescored = build_label_freeze_rescore(
        evidence_package=evidence_package,
        v2_annotation=review_root / "annotations" / "review-v0002.json",
        v3_annotation=review_root / "annotations" / "review-v0003.json",
        merged_annotation=frozen["annotation"],
        verify_repeatability=True,
    )
    assert rescored["ok"] is True
    report = rescored["report"]
    assert report["fixed_rankings"]["config_count"] == 12
    assert report["fixed_rankings"]["question_count"] == 12
    assert report["fixed_rankings"]["record_count"] == 144
    assert report["fixed_rankings"]["rankings_identical_across_versions"] is True
    assert report["repeatability"]["identical"] is True
    expected_hits = {
        "P1 BM25 直接": (3, 3, 3),
        "P1 BM25 重排": (4, 5, 5),
        "P1 Dense 直接": (7, 7, 6),
        "P1 Dense 重排": (7, 7, 7),
        "P1 Hybrid 直接": (5, 5, 5),
        "P1 Hybrid 重排": (7, 7, 7),
        "P2 BM25 直接": (5, 6, 6),
        "P2 BM25 重排": (6, 6, 6),
        "P2 Dense 直接": (6, 6, 5),
        "P2 Dense 重排": (8, 8, 8),
        "P2 Hybrid 直接": (7, 7, 7),
        "P2 Hybrid 重排": (8, 8, 8),
    }
    actual_hits = {
        row["config_label"]: (
            row["v2"]["complete_hits"],
            row["v3"]["complete_hits"],
            row["merged"]["complete_hits"],
        )
        for row in report["config_table"]
    }
    assert actual_hits == expected_hits
    assert [
        row["common_valid_count"]
        for row in report["common_valid_denominator"]["configs"]
    ] == [12] * 12
    assert report["common_valid_denominator"]["unpaired_total"] == 0
    for key in ("v2", "v3", "merged"):
        assert report["versions"][key]["pair_comparisons_count"] == 66
    for key in ("v2_to_v3", "v3_to_merged", "v2_to_merged"):
        assert report["version_comparisons"][key]["pair_comparisons_total"] == 66
    assert report["version_comparisons"]["v2_to_v3"][
        "annotation_change_count"
    ] == 2
    assert report["version_comparisons"]["v2_to_v3"][
        "changed_question_ids"
    ] == ["DEV-001"]
    assert report["version_comparisons"]["v2_to_v3"][
        "pair_comparisons_changed_count"
    ] == 20
    assert report["version_comparisons"]["v3_to_merged"][
        "annotation_change_count"
    ] == 21
    assert report["version_comparisons"]["v3_to_merged"][
        "pair_comparisons_changed_count"
    ] == 20
    assert report["version_comparisons"]["v2_to_merged"][
        "annotation_change_count"
    ] == 23
    assert report["version_comparisons"]["v2_to_merged"][
        "changed_record_count"
    ] == 61
    assert report["version_comparisons"]["v2_to_merged"][
        "pair_comparisons_changed_count"
    ] == 36
    assert report["version_comparisons"]["v2_to_merged"][
        "changed_question_ids"
    ] == [
        "DEV-001",
        "DEV-004",
        "DEV-005",
        "DEV-008",
        "DEV-009",
        "DEV-010",
        "DEV-011",
        "DEV-012",
    ]


def test_formal_profile_freezes_without_pilot_confirmed_cases(tmp_path):
    from myagent.label_freeze import (
        build_frozen_annotation,
        verify_frozen_artifacts,
        write_frozen_artifacts,
    )

    fixture = build_fixture(tmp_path)
    kwargs = _build_kwargs(fixture)
    kwargs.update(
        {
            "confirmed_cases": None,
            "confirmed_annotation": None,
            "source_profile": "formal",
            "evidence_stage": "dev",
            "annotation_version": 1,
        }
    )
    frozen = build_frozen_annotation(**kwargs)
    assert frozen["ok"] is True
    assert frozen["status"] == "frozen"
    assert frozen["quality_report"]["source_profile"] == "formal"
    assert frozen["annotation"]["label_freeze"]["source_profile"] == "formal"
    acceptance = frozen["quality_report"]["acceptance"]
    assert acceptance["formal_annotation_freeze_accepted"] is True
    assert acceptance["pilot_freeze_accepted"] is False
    assert acceptance["accepted_for"] == [
        "formal_annotation_freeze",
        "formal_fixed_ranking_rescore",
    ]
    assert acceptance["user_confirmed_case_pairs"] == 0
    assert frozen["quality_report"]["summary"][
        "user_confirmed_case_pairs"
    ] == 0

    output_root = tmp_path / "formal-freeze"
    written = write_frozen_artifacts(frozen, output_root=output_root)
    assert written["ok"] is True
    assert verify_frozen_artifacts(frozen, output_root=output_root)["ok"] is True
    markdown = (output_root / "quality-report.md").read_text(
        encoding="utf-8"
    )
    assert "来源配置：`formal`" in markdown
    assert "正式标注冻结验收" in markdown
    assert "默认检索路径" in frozen["quality_report"]["acceptance"][
        "formal_selection_reason"
    ]


def test_formal_val_profile_uses_validation_wording_and_legacy_verify_switch(
    tmp_path: Path,
) -> None:
    from myagent.cli import build_parser
    from myagent.label_freeze import (
        build_frozen_annotation,
        verify_frozen_artifacts,
        write_frozen_artifacts,
    )

    parser = build_parser()
    assert (
        parser.parse_args(
            ["label-freeze", "verify"]
        ).allow_legacy_split_wording
        is False
    )
    assert (
        parser.parse_args(
            [
                "label-freeze",
                "verify",
                "--allow-legacy-split-wording",
            ]
        ).allow_legacy_split_wording
        is True
    )

    fixture = build_fixture(tmp_path)
    kwargs = _build_kwargs(fixture)
    kwargs.update(
        {
            "confirmed_cases": None,
            "confirmed_annotation": None,
            "source_profile": "formal",
            "evidence_stage": "validation",
            "split": "val",
            "annotation_version": 1,
        }
    )
    frozen = build_frozen_annotation(**kwargs)
    assert frozen["ok"] is True
    report = frozen["quality_report"]
    assert report["split"] == "val"
    assert report["source_profile"] == "formal"
    assert "独立验证集（VAL）" in report["acceptance"][
        "formal_selection_reason"
    ]
    assert "T12" not in report["acceptance"]["formal_selection_reason"]
    assert report["limitations"][-1] == (
        "本冻结覆盖独立验证集；若题面、证据映射或标注随后修订，"
        "必须保留旧版并另建版本，不能据此宣称完全未触碰验证集。"
    )

    current_root = tmp_path / "formal-val-current"
    assert write_frozen_artifacts(
        frozen, output_root=current_root
    )["ok"] is True
    assert verify_frozen_artifacts(
        frozen, output_root=current_root
    )["ok"] is True

    legacy_report = copy.deepcopy(report)
    legacy_report["acceptance"]["formal_selection_reason"] = (
        "本次冻结只覆盖当前正式划分的统一标注；默认检索路径、参数与"
        "提示词仍需 T12 决策，独立验证需 T13 单独建池、冻结并运行。"
    )
    legacy_report["limitations"][-1] = (
        "正式开发集结果不构成独立验证；T12 选择与 T13 验证须分别记录。"
    )
    legacy_frozen = copy.deepcopy(frozen)
    legacy_frozen["quality_report"] = legacy_report
    legacy_root = tmp_path / "formal-val-legacy"
    assert write_frozen_artifacts(
        legacy_frozen, output_root=legacy_root
    )["ok"] is True

    strict = verify_frozen_artifacts(frozen, output_root=legacy_root)
    assert strict["ok"] is False
    strict_checks = {
        item["name"]: item for item in strict["checks"]
    }
    assert strict_checks["quality_report_matches_rebuild"]["ok"] is False
    assert strict_checks["markdown_matches_render"]["ok"] is False

    compatible = verify_frozen_artifacts(
        frozen,
        output_root=legacy_root,
        allow_legacy_split_wording=True,
    )
    assert compatible["ok"] is True
    compatible_checks = {
        item["name"]: item for item in compatible["checks"]
    }
    assert "已知正式验证集旧文案" in compatible_checks[
        "quality_report_matches_rebuild"
    ]["explanation"]
    assert "已知正式验证集旧文案" in compatible_checks[
        "markdown_matches_render"
    ]["explanation"]

    tampered_report = copy.deepcopy(legacy_report)
    tampered_report["limitations"][-1] += "（额外改动）"
    tampered_frozen = copy.deepcopy(frozen)
    tampered_frozen["quality_report"] = tampered_report
    tampered_root = tmp_path / "formal-val-tampered"
    assert write_frozen_artifacts(
        tampered_frozen, output_root=tampered_root
    )["ok"] is True
    tampered = verify_frozen_artifacts(
        frozen,
        output_root=tampered_root,
        allow_legacy_split_wording=True,
    )
    assert tampered["ok"] is False
    tampered_checks = {
        item["name"]: item for item in tampered["checks"]
    }
    assert tampered_checks["quality_report_matches_rebuild"]["ok"] is False
    assert tampered_checks["markdown_matches_render"]["ok"] is False


def test_formal_pool_baseline_annotation_uses_initial_facets(tmp_path):
    from myagent.label_freeze import build_pool_baseline_annotation

    fixture = build_fixture(tmp_path)
    pool_path = fixture["pool_root"] / "pool" / "pool.json"
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    dev_1 = pool["questions"]["DEV-001"]
    dev_1["pairs"][DEV_1_C].update(
        {"initial_positive": True, "initial_facets": ["F1"]}
    )
    dev_1["pairs"][DEV_1_D].update(
        {"initial_positive": True, "initial_facets": ["F1", "F2"]}
    )
    dev_1["initial_positive_count"] = 2
    _write_json(pool_path, pool)

    result = build_pool_baseline_annotation(
        fixture["pool_root"],
        split="dev",
        annotation_version=1,
        output_root=tmp_path / "formal-baseline",
        question_root=fixture["question_root"],
        generated_at="2026-12-22T00:00:00+00:00",
    )
    assert result["question_count"] == 2
    assert result["pair_count"] == 7
    assert result["positive_pairs"] == 2
    annotation = json.loads(
        Path(result["annotation_path"]).read_text(encoding="utf-8")
    )
    assert annotation["pool_version"] == POOL_VERSION
    assert annotation["source_profile"] == "formal_initial_baseline"
    assert "VAL-001" not in annotation["questions"]
    dev1 = annotation["questions"]["DEV-001"]
    assert dev1["reviewed_pool"][DEV_1_A] == []
    assert dev1["reviewed_pool"][DEV_1_C] == ["F1"]
    assert dev1["reviewed_pool"][DEV_1_D] == ["F1", "F2"]
    assert (
        dev1["reviewed_provenance"][DEV_1_C]["final"]["source"]
        == "pool_initial_evidence_mapping"
    )
    assert (
        annotation["questions"]["DEV-002"]["reviewed_pool"][DEV_2_X]
        == []
    )
