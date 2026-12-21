import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path


POOL_VERSION = "fixture-pool-v2"
CHUNK_A = "selfrag:1-introduction:l52-68:c3200-4200:aa054999da78"
CHUNK_B = "selfrag:1-introduction:l149-166:c5600-6600:3adc3a63897d"
QUOTE_A = (
    "Subsequently, SELF-RAG concurrently processes multiple retrieved passages, "
    "evaluating their relevance and then generating corresponding task outputs "
    "(Step 2)."
)
QUOTE_B = (
    "Moreover, SELF-RAG provides citations for each segment with its "
    "self-assessment of whether the output is supported by the passage, leading "
    "to easier fact verification."
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fixture_question() -> dict:
    return {
        "id": "DEV-001",
        "split": "dev",
        "type": "mechanism",
        "question": "Self-RAG 取回一段材料后，怎样判断它对问题有没有帮助？又怎样判断生成的回答有没有依据？",
        "standalone_query": "Self-RAG 取回一段材料后，怎样判断它对问题有没有帮助？又怎样判断生成的回答有没有依据？",
        "paper_ids": ["selfrag"],
        "paper_hint": "explicit",
        "evidence_scope": "single",
        "requires_numeric": False,
        "language": "zh",
        "facets": {
            "F1": "判断检索材料能否帮助解决问题",
            "F2": "判断生成回答中的可核实陈述是否得到材料支持",
        },
        "version": 1,
        "evidence": [],
    }


def _build_fixture(tmp_path: Path) -> dict:
    question_root = tmp_path / "questions"
    question = _fixture_question()
    _write_json(question_root / "dev" / "DEV-001.json", question)

    chunk_a_text = (
        "flection tokens). Reflection tokens are categorized into retrieval and "
        "critique tokens. " + QUOTE_A + " It then generates critique tokens."
    )
    chunk_b_text = (
        "r vacation No Retrieval Figure 1: Overview of SELF-RAG. "
        + QUOTE_B
        + " SELF-RAG trains an arbitrary LM to generate text with reflection tokens."
    )
    chunks = {
        CHUNK_A: {
            "chunk_id": CHUNK_A,
            "paper_id": "selfrag",
            "line_start": 52,
            "line_end": 68,
            "text": chunk_a_text,
            "text_sha256": _sha256_text(chunk_a_text),
        },
        CHUNK_B: {
            "chunk_id": CHUNK_B,
            "paper_id": "selfrag",
            "line_start": 149,
            "line_end": 166,
            "text": chunk_b_text,
            "text_sha256": _sha256_text(chunk_b_text),
        },
        "selfrag:1-introduction:l1-10:c0-1000:empty-a": {
            "chunk_id": "selfrag:1-introduction:l1-10:c0-1000:empty-a",
            "paper_id": "selfrag",
            "line_start": 1,
            "line_end": 10,
            "text": "Unrelated fixture text A.",
            "text_sha256": _sha256_text("Unrelated fixture text A."),
        },
        "selfrag:1-introduction:l11-20:c1000-2000:empty-b": {
            "chunk_id": "selfrag:1-introduction:l11-20:c1000-2000:empty-b",
            "paper_id": "selfrag",
            "line_start": 11,
            "line_end": 20,
            "text": "Unrelated fixture text B.",
            "text_sha256": _sha256_text("Unrelated fixture text B."),
        },
    }
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in chunks.values()
        ),
        encoding="utf-8",
        newline="\n",
    )

    source_lines = [""] * 170
    source_lines[55] = (
        "calls a retriever model on demand (Step 1). Subsequently, SELF-RAG "
        "concurrently processes multiple"
    )
    source_lines[56] = (
        "retrieved passages, evaluating their relevance and then generating "
        "corresponding task outputs (Step"
    )
    source_lines[57] = (
        "2). It then generates critique tokens to criticize its own output."
    )
    source_lines[159] = (
        "generation quality. Moreover, SELF-RAG provides citations for each "
        "segment with its self-assessment"
    )
    source_lines[160] = (
        "of whether the output is supported by the passage, leading to easier "
        "fact verification."
    )
    paper_text_root = tmp_path / "papers" / "text"
    paper_text_root.mkdir(parents=True, exist_ok=True)
    (paper_text_root / "selfrag.txt").write_text(
        "\n".join(source_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    pool = {
        "schema_version": 1,
        "pool_version": POOL_VERSION,
        "questions": {
            "DEV-001": {
                "pairs": {
                    chunk_id: {
                        "paper_id": row["paper_id"],
                        "line_start": row["line_start"],
                        "line_end": row["line_end"],
                        "text_sha256": row["text_sha256"],
                        "text": row["text"],
                    }
                    for chunk_id, row in chunks.items()
                }
            }
        },
    }
    pool_path = tmp_path / "pool.json"
    _write_json(pool_path, pool)

    def provenance(facets: list[str]) -> dict:
        return {
            "final": {
                "facets": facets,
                "source": "ai_agent_screen_accepted",
                "reviewer_id": "codex-agent",
                "rationale": "fixture 初筛",
            },
            "final_source": "ai_agent_screen_accepted",
            "reviewer_id": "codex-agent",
        }

    annotation = {
        "schema_version": 1,
        "annotation_version": 2,
        "pool_version": POOL_VERSION,
        "created_sequence": 10,
        "reason": "fixture v2",
        "questions": {
            "DEV-001": {
                "reviewed_pool": {
                    CHUNK_A: [],
                    CHUNK_B: [],
                    "selfrag:1-introduction:l1-10:c0-1000:empty-a": [],
                    "selfrag:1-introduction:l11-20:c1000-2000:empty-b": [],
                },
                "reviewed_provenance": {
                    CHUNK_A: provenance([]),
                    CHUNK_B: provenance([]),
                    "selfrag:1-introduction:l1-10:c0-1000:empty-a": provenance([]),
                    "selfrag:1-introduction:l11-20:c1000-2000:empty-b": provenance([]),
                },
                "pending": [],
                "disputed": [],
            },
            "DEV-002": {
                "reviewed_pool": {"other-pair": ["F1"]},
                "reviewed_provenance": {"other-pair": provenance(["F1"])},
                "pending": [],
                "disputed": [],
            },
        },
        "ai_agent_labeling": {
            "decision": "ai_label_without_human_review",
            "total_pairs": 5,
            "positive_pairs": 1,
            "empty_pairs": 4,
        },
    }
    selected_question = {
        "id": question["id"],
        "version": question["version"],
        "question": question["question"],
        "standalone_query": question["standalone_query"],
        "facets": question["facets"],
        "paper_ids": question["paper_ids"],
    }
    cases = {
        "schema_version": 1,
        "correction_set_id": "fixture-corrections-v1",
        "base_annotation_version": 2,
        "revision_annotation_version": 3,
        "pool_version": POOL_VERSION,
        "confirmation_source": "fixture 用户确认判例",
        "confirmed_at": "2026-12-22",
        "independent_human_blind_review_count": 0,
        "human_review_note": "fixture 不计入独立人工盲审",
        "revision_reason": "fixture 修订",
        "questions": {
            "DEV-001": {
                "question_id": "DEV-001",
                "version": question["version"],
                "question": question["question"],
                "standalone_query": question["standalone_query"],
                "facets": question["facets"],
                "paper_ids": question["paper_ids"],
                "fingerprint": _canonical_sha256(selected_question),
            }
        },
        "cases": [
            {
                "case_id": "DEV-001-A",
                "question_id": "DEV-001",
                "chunk_id": CHUNK_A,
                "paper_id": "selfrag",
                "chunk_line_start": 52,
                "chunk_line_end": 68,
                "chunk_text_sha256": chunks[CHUNK_A]["text_sha256"],
                "base_facets": [],
                "target_facets": ["F1"],
                "rule_ref": "fixture F1 判例",
                "rationale": "fixture F1 原文依据",
                "source_text": "reference/corpus/papers/text/selfrag.txt",
                "source_line_start": 56,
                "source_line_end": 58,
                "source_quote": QUOTE_A,
                "doc_refs": [
                    "docs/检索试验题复核.md#dev-001--判断动作与示例",
                ],
            },
            {
                "case_id": "DEV-001-B",
                "question_id": "DEV-001",
                "chunk_id": CHUNK_B,
                "paper_id": "selfrag",
                "chunk_line_start": 149,
                "chunk_line_end": 166,
                "chunk_text_sha256": chunks[CHUNK_B]["text_sha256"],
                "base_facets": [],
                "target_facets": ["F2"],
                "rule_ref": "fixture F2 判例",
                "rationale": "fixture F2 原文依据",
                "source_text": "reference/corpus/papers/text/selfrag.txt",
                "source_line_start": 160,
                "source_line_end": 161,
                "source_quote": QUOTE_B,
                "doc_refs": [
                    "docs/检索试验题复核.md#dev-001--判断动作与示例",
                ],
            },
        ],
        "expected_rescore": {
            "expected_record_count": 144,
            "expected_config_count": 12,
            "affected_question_ids": ["DEV-001"],
            "complete_hit_changes": [
                {
                    "protocol": "P1",
                    "method": "bm25_rerank",
                    "valid_count": 12,
                    "before": 4,
                    "after": 5,
                },
                {
                    "protocol": "P2",
                    "method": "bm25",
                    "valid_count": 12,
                    "before": 5,
                    "after": 6,
                },
            ],
            "unchanged_complete_hit_configs": 10,
            "other_questions_identical": True,
        },
    }
    return {
        "question_root": question_root,
        "chunks_path": chunks_path,
        "pool_path": pool_path,
        "paper_text_root": paper_text_root,
        "annotation": annotation,
        "cases": cases,
        "question": question,
        "chunks": chunks,
    }


def _validate(fixture: dict, **overrides):
    from myagent.pilot_label_corrections import validate_confirmed_cases

    kwargs = {
        "base_annotation": fixture["annotation"],
        "question_root": fixture["question_root"],
        "chunks_path": fixture["chunks_path"],
        "pool_path": fixture["pool_path"],
        "paper_text_root": fixture["paper_text_root"],
    }
    kwargs.update(overrides)
    return validate_confirmed_cases(fixture["cases"], **kwargs)


def test_validate_confirmed_cases_checks_question_chunks_quotes_and_coverage(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)

    result = _validate(fixture)

    assert result["ok"] is True
    assert result["conflicts"] == []
    assert len(result["cases"]) == 2
    assert all(item["checks"]["question"]["ok"] for item in result["cases"])
    assert all(item["checks"]["chunk"]["ok"] for item in result["cases"])
    assert all(
        item["checks"]["paper_text"]["ok"] for item in result["cases"]
    )
    assert all(item["supports_single_facet"] for item in result["cases"])
    assert result["summary"]["required_facets"] == ["F1", "F2"]
    assert result["summary"]["target_facets_union"] == ["F1", "F2"]
    assert result["summary"]["combined_covers_all_facets"] is True
    assert result["summary"]["affected_pair_count"] == 2
    assert result["summary"]["independent_human_blind_review_count"] == 0
    assert result["paper_text_checked"] is True
    assert result["confirmation_source"] == "fixture 用户确认判例"
    assert result["confirmed_at"] == "2026-12-22"


def test_missing_paper_text_is_reported_and_can_be_required(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)
    (fixture["paper_text_root"] / "selfrag.txt").unlink()

    optional = _validate(fixture)
    assert optional["ok"] is True
    assert optional["paper_text_checked"] is False
    assert any(
        not item["checks"]["paper_text"]["checked"]
        for item in optional["cases"]
    )

    required = _validate(fixture, require_paper_text=True)
    assert required["ok"] is False
    assert required["paper_text_checked"] is False
    assert any(
        item["kind"] == "paper_text_missing"
        for item in required["conflicts"]
    )


def test_conflicts_list_question_chunk_version_and_base_facet_differences(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)

    wrong_version = copy.deepcopy(fixture["annotation"])
    wrong_version["annotation_version"] = 1
    version_result = _validate(fixture, base_annotation=wrong_version)
    assert version_result["ok"] is False
    assert any(
        item["kind"] == "annotation_version"
        and item["expected"] == 2
        and item["actual"] == 1
        for item in version_result["conflicts"]
    )

    changed_question = copy.deepcopy(fixture["question"])
    changed_question["question"] = "被改写的题目"
    changed_question["standalone_query"] = "被改写的题目"
    _write_json(
        fixture["question_root"] / "dev" / "DEV-001.json",
        changed_question,
    )
    question_result = _validate(fixture)
    assert question_result["ok"] is False
    assert any(
        item["kind"] == "question_mismatch"
        and item["field"] == "question"
        and item["expected"] != item["actual"]
        for item in question_result["conflicts"]
    )

    fixture = _build_fixture(tmp_path / "chunk-change")
    changed_chunks_path = fixture["chunks_path"]
    rows = [
        json.loads(line)
        for line in changed_chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    for row in rows:
        if row["chunk_id"] == CHUNK_A:
            row["text"] = row["text"].replace(
                "evaluating their relevance", "evaluating something else"
            )
            row["text_sha256"] = _sha256_text(row["text"])
    changed_chunks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    chunk_result = _validate(fixture)
    assert chunk_result["ok"] is False
    assert any(
        item["kind"] == "chunk_mismatch"
        and item["field"] == "text_sha256"
        for item in chunk_result["conflicts"]
    )
    assert any(
        item["kind"] == "chunk_quote_missing"
        for item in chunk_result["conflicts"]
    )

    fixture = _build_fixture(tmp_path / "facet-change")
    changed_annotation = copy.deepcopy(fixture["annotation"])
    changed_annotation["questions"]["DEV-001"]["reviewed_pool"][CHUNK_A] = [
        "F2"
    ]
    facet_result = _validate(fixture, base_annotation=changed_annotation)
    assert facet_result["ok"] is False
    assert any(
        item["kind"] == "base_facets_mismatch"
        and item["expected"] == []
        and item["actual"] == ["F2"]
        for item in facet_result["conflicts"]
    )


def test_build_revised_annotation_changes_exactly_two_pairs_and_is_idempotent(
    tmp_path: Path,
) -> None:
    from myagent.pilot_label_corrections import (
        build_revised_annotation,
        diff_annotations,
    )

    fixture = _build_fixture(tmp_path)
    original = copy.deepcopy(fixture["annotation"])
    built = build_revised_annotation(
        fixture["cases"],
        base_annotation=fixture["annotation"],
        question_root=fixture["question_root"],
        chunks_path=fixture["chunks_path"],
        pool_path=fixture["pool_path"],
        paper_text_root=fixture["paper_text_root"],
    )

    assert built["ok"] is True
    assert built["status"] == "applied"
    revised = built["annotation"]
    assert revised["annotation_version"] == 3
    assert (
        revised["questions"]["DEV-001"]["reviewed_pool"][CHUNK_A]
        == ["F1"]
    )
    assert (
        revised["questions"]["DEV-001"]["reviewed_pool"][CHUNK_B]
        == ["F2"]
    )
    assert (
        revised["questions"]["DEV-002"]["reviewed_pool"]["other-pair"]
        == ["F1"]
    )
    assert fixture["annotation"] == original
    assert built["diff"]["label_change_count"] == 2
    assert built["diff"]["unchanged_pair_count"] == 3
    assert built["diff"]["changed_question_ids"] == ["DEV-001"]

    provenance = revised["questions"]["DEV-001"]["reviewed_provenance"][
        CHUNK_A
    ]
    assert provenance["final"]["facets"] == ["F1"]
    assert provenance["correction"]["case_id"] == "DEV-001-A"
    assert provenance["correction"]["facets_before"] == []
    assert provenance["correction"]["facets_after"] == ["F1"]
    assert provenance["correction"]["independent_human_blind_review"] is False

    labeling = revised["ai_agent_labeling"]
    assert labeling["base_positive_pairs"] == 1
    assert labeling["base_empty_pairs"] == 4
    assert labeling["positive_pairs"] == 3
    assert labeling["empty_pairs"] == 2
    assert labeling["total_pairs"] == 5
    assert labeling["user_confirmed_correction_pairs"] == 2
    assert labeling["independent_human_blind_review_count"] == 0
    assert "正例 1 → 3" in labeling["correction_note"]

    diff = diff_annotations(fixture["annotation"], revised)
    assert diff["label_change_count"] == 2
    assert {
        (item["question_id"], item["chunk_id"])
        for item in diff["label_changes"]
    } == {
        ("DEV-001", CHUNK_A),
        ("DEV-001", CHUNK_B),
    }

    repeated = build_revised_annotation(
        fixture["cases"],
        base_annotation=revised,
        question_root=fixture["question_root"],
        chunks_path=fixture["chunks_path"],
        pool_path=fixture["pool_path"],
        paper_text_root=fixture["paper_text_root"],
    )
    assert repeated["ok"] is True
    assert repeated["status"] == "already_applied"
    assert repeated["annotation"] == revised
    assert repeated["diff"]["label_change_count"] == 0
    assert (
        repeated["annotation"]["ai_agent_labeling"] == labeling
    )


def test_corrected_chunks_support_single_facets_and_combine_to_two_of_two(
    tmp_path: Path,
) -> None:
    from myagent.pilot_label_corrections import build_revised_annotation
    from myagent.scoring_report import score_question_ranking

    fixture = _build_fixture(tmp_path)
    built = build_revised_annotation(
        fixture["cases"],
        base_annotation=fixture["annotation"],
        question_root=fixture["question_root"],
        chunks_path=fixture["chunks_path"],
        pool_path=fixture["pool_path"],
        paper_text_root=fixture["paper_text_root"],
    )
    revised = built["annotation"]
    reviewed_pool = revised["questions"]["DEV-001"]["reviewed_pool"]
    empty_a = "selfrag:1-introduction:l1-10:c0-1000:empty-a"
    empty_b = "selfrag:1-introduction:l11-20:c1000-2000:empty-b"

    only_a = [CHUNK_A, empty_a, empty_b]
    only_b = [CHUNK_B, empty_a, empty_b]
    both = [CHUNK_A, CHUNK_B, empty_a]

    result_a = score_question_ranking(
        fixture["question"],
        reviewed_pool,
        set(),
        only_a,
        only_a,
    )
    result_b = score_question_ranking(
        fixture["question"],
        reviewed_pool,
        set(),
        only_b,
        only_b,
    )
    result_both = score_question_ranking(
        fixture["question"],
        reviewed_pool,
        set(),
        both,
        both,
    )

    assert result_a["facet_recall_at_5"] == 0.5
    assert result_a["complete_evidence_hit_at_5"] == 0
    assert result_a["covered_facets_at_5"] == ["F1"]
    assert result_a["missing_facets_at_5"] == ["F2"]

    assert result_b["facet_recall_at_5"] == 0.5
    assert result_b["complete_evidence_hit_at_5"] == 0
    assert result_b["covered_facets_at_5"] == ["F2"]
    assert result_b["missing_facets_at_5"] == ["F1"]

    assert result_both["facet_recall_at_5"] == 1
    assert result_both["complete_evidence_hit_at_5"] == 1
    assert result_both["covered_facets_at_5"] == ["F1", "F2"]
    assert result_both["missing_facets_at_5"] == []


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _real_correction_inputs() -> tuple[dict, dict, Path, Path, Path, Path]:
    root = _project_root()
    review_root = root / "data" / "retrieval" / "review-pilot-v4"
    cases_path = review_root / "inputs" / "confirmed-cases.json"
    base_path = review_root / "annotations" / "review-v0002.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    base = json.loads(base_path.read_text(encoding="utf-8"))
    return (
        cases,
        base,
        root / "data" / "retrieval",
        root / "corpus" / "chunks.jsonl",
        review_root / "pool" / "pool.json",
        root / "data" / "retrieval" / "pilot-evidence-agent-v2",
    )


def test_real_v2_v3_rescore_matches_expected_scores_and_preserves_other_questions(
    tmp_path: Path,
) -> None:
    from myagent.pilot_label_corrections import (
        build_revised_annotation,
        compare_fixed_ranking_rescores,
        write_rescore_results,
    )

    cases, base, question_root, chunks_path, pool_path, package = (
        _real_correction_inputs()
    )
    built = build_revised_annotation(
        cases,
        base_annotation=base,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
        paper_text_root=None,
    )
    assert built["ok"] is True
    assert built["diff"]["label_change_count"] == 2
    assert built["diff"]["unchanged_pair_count"] == 594

    result = compare_fixed_ranking_rescores(
        package,
        base_annotation=base,
        revised_annotation=built["annotation"],
        cases_payload=cases,
    )
    comparison = result["comparison"]

    assert comparison["all_ok"] is True
    assert comparison["deviations"] == []
    assert comparison["fixed_rankings"]["record_count"] == 144
    assert comparison["fixed_rankings"]["config_count"] == 12
    assert comparison["fixed_rankings"]["question_count"] == 12
    assert comparison["fixed_rankings"]["rankings_identical"] is True
    assert len(comparison["configs"]) == 12

    by_key = {
        (item["protocol"], item["method"]): item
        for item in comparison["configs"]
    }
    assert by_key[("P1", "bm25_rerank")]["complete_hits_before"] == 4
    assert by_key[("P1", "bm25_rerank")]["complete_hits_after"] == 5
    assert by_key[("P2", "bm25")]["complete_hits_before"] == 5
    assert by_key[("P2", "bm25")]["complete_hits_after"] == 6
    unchanged = [
        item
        for item in comparison["configs"]
        if (item["protocol"], item["method"])
        not in {("P1", "bm25_rerank"), ("P2", "bm25")}
    ]
    assert len(unchanged) == 10
    assert all(
        item["complete_hits_before"] == item["complete_hits_after"]
        for item in unchanged
    )

    assert comparison["other_question_records"]["checked_records"] == 132
    assert comparison["other_question_records"]["identical"] is True
    assert comparison["other_question_records"]["changed_records"] == []
    assert {
        item["question_id"] for item in comparison["changed_records"]
    } == {"DEV-001"}

    evidence = comparison["affected_questions"][0]
    assert evidence["question_id"] == "DEV-001"
    assert [item["chunk_id"] for item in evidence["chunks"]] == [
        CHUNK_A,
        CHUNK_B,
    ]
    assert evidence["chunks"][0]["source_quote"] == QUOTE_A
    assert evidence["chunks"][1]["source_quote"] == QUOTE_B
    assert all(
        set(item["rankings"]) == {
            config["run_id"] for config in comparison["configs"]
        }
        for item in evidence["chunks"]
    )
    assert result["before_report"]["annotation"]["version"] == 2
    assert result["after_report"]["annotation"]["version"] == 3
    assert (
        result["before_report"]["question_results"]
        != result["after_report"]["question_results"]
    )

    written = write_rescore_results(
        result, output_root=tmp_path / "rescore"
    )
    output_dir = Path(written["output_dir"])
    assert (output_dir / "comparison.json").is_file()
    assert (output_dir / "results.md").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "before-question-results.json").is_file()
    assert (output_dir / "after-question-results.json").is_file()
    before_rows = json.loads(
        (output_dir / "before-question-results.json").read_text(
            encoding="utf-8"
        )
    )
    after_rows = json.loads(
        (output_dir / "after-question-results.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(before_rows) == 144
    assert len(after_rows) == 144
    manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["report_id"] == comparison["report_id"]
    assert manifest["all_ok"] is True
    results_md = (output_dir / "results.md").read_text(encoding="utf-8")
    assert "4/12" in results_md
    assert "5/12" in results_md
    assert "5/12" in results_md
    assert "6/12" in results_md
    assert "DEV-001" in results_md
    assert "evaluating their relevance" in results_md
    assert "未进入候选" in results_md
    assert "前五未进入" in results_md
    assert "None" not in results_md


def test_rescore_explains_each_expectation_deviation() -> None:
    from myagent.pilot_label_corrections import (
        build_revised_annotation,
        compare_fixed_ranking_rescores,
    )

    cases, base, question_root, chunks_path, pool_path, package = (
        _real_correction_inputs()
    )
    built = build_revised_annotation(
        cases,
        base_annotation=base,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
        paper_text_root=None,
    )
    wrong_cases = copy.deepcopy(cases)
    wrong_cases["expected_rescore"]["complete_hit_changes"][1]["after"] = 7

    result = compare_fixed_ranking_rescores(
        package,
        base_annotation=base,
        revised_annotation=built["annotation"],
        cases_payload=wrong_cases,
    )
    comparison = result["comparison"]

    assert comparison["all_ok"] is False
    assert len(comparison["deviations"]) >= 1
    deviation = next(
        item
        for item in comparison["deviations"]
        if item["name"].startswith("complete_hit:P2:bm25")
    )
    assert deviation["expected"]["after"] == 7
    assert deviation["actual"]["after"] == 6
    assert "P2" in deviation["explanation"]
    assert "核对" in deviation["explanation"]


def test_apply_confirmed_cases_writes_once_and_preserves_conflicting_output(
    tmp_path: Path,
) -> None:
    from myagent.pilot_label_corrections import (
        apply_confirmed_cases,
        build_revised_annotation,
    )

    fixture = _build_fixture(tmp_path / "fixture")
    output_path = tmp_path / "review-v0003.json"
    kwargs = {
        "base_annotation": fixture["annotation"],
        "question_root": fixture["question_root"],
        "chunks_path": fixture["chunks_path"],
        "pool_path": fixture["pool_path"],
        "paper_text_root": fixture["paper_text_root"],
    }
    first = apply_confirmed_cases(
        fixture["cases"], output_path=output_path, **kwargs
    )
    assert first["ok"] is True
    assert first["written"] is True
    assert first["status"] == "applied"
    written_payload = json.loads(
        output_path.read_text(encoding="utf-8")
    )
    assert written_payload["annotation_version"] == 3
    first_bytes = output_path.read_bytes()

    repeated = apply_confirmed_cases(
        fixture["cases"], output_path=output_path, **kwargs
    )
    assert repeated["ok"] is True
    assert repeated["written"] is False
    assert output_path.read_bytes() == first_bytes

    built = build_revised_annotation(fixture["cases"], **kwargs)
    from_revised = apply_confirmed_cases(
        fixture["cases"],
        base_annotation=built["annotation"],
        output_path=output_path,
        question_root=fixture["question_root"],
        chunks_path=fixture["chunks_path"],
        pool_path=fixture["pool_path"],
        paper_text_root=fixture["paper_text_root"],
    )
    assert from_revised["ok"] is True
    assert from_revised["status"] == "already_applied"
    assert from_revised["written"] is False

    conflicting = copy.deepcopy(written_payload)
    conflicting["questions"]["DEV-001"]["reviewed_pool"][CHUNK_A] = []
    output_path.write_text(
        json.dumps(conflicting, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    conflict_bytes = output_path.read_bytes()
    conflict = apply_confirmed_cases(
        fixture["cases"], output_path=output_path, **kwargs
    )
    assert conflict["ok"] is False
    assert conflict["written"] is False
    assert any(
        item["kind"] == "output_conflict"
        for item in conflict["conflicts"]
    )
    assert output_path.read_bytes() == conflict_bytes


def test_committed_v3_snapshot_matches_v2_plus_confirmed_cases() -> None:
    from myagent.pilot_label_corrections import verify_confirmed_revision

    cases, base, question_root, chunks_path, pool_path, _ = (
        _real_correction_inputs()
    )
    root = _project_root()
    revised_path = (
        root
        / "data"
        / "retrieval"
        / "review-pilot-v4"
        / "annotations"
        / "review-v0003.json"
    )
    assert revised_path.is_file()

    result = verify_confirmed_revision(
        cases,
        base_annotation=base,
        revised_annotation=revised_path,
        question_root=question_root,
        chunks_path=chunks_path,
        pool_path=pool_path,
    )

    assert result["ok"] is True
    assert result["status"] == "verified"
    assert result["revision_match"] is True
    assert result["conflicts"] == []
    assert result["revised_annotation"]["annotation_version"] == 3
    assert result["revised_annotation"]["base_annotation_version"] == 2
    labeling = result["revised_annotation"]["ai_agent_labeling"]
    assert labeling["base_positive_pairs"] == 69
    assert labeling["base_empty_pairs"] == 527
    assert labeling["positive_pairs"] == 71
    assert labeling["empty_pairs"] == 525
    assert labeling["total_pairs"] == 596
    assert labeling["user_confirmed_correction_pairs"] == 2
    assert labeling["independent_human_blind_review_count"] == 0
    corrections = result["revised_annotation"]["label_corrections"]
    assert corrections["changed_pair_count"] == 2
    assert corrections["unchanged_pair_count"] == 594
    assert corrections["changed_question_ids"] == ["DEV-001"]


def test_label_corrections_cli_verify_apply_and_rescore(
    tmp_path: Path,
) -> None:
    cases, _, _, _, _, _ = _real_correction_inputs()
    root = _project_root()
    review_root = root / "data" / "retrieval" / "review-pilot-v4"
    cases_path = review_root / "inputs" / "confirmed-cases.json"
    base_path = review_root / "annotations" / "review-v0002.json"
    output_path = tmp_path / "review-v0003.json"
    report_root = tmp_path / "rescore"

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "myagent",
                "label-corrections",
                *args,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    applied = run_cli(
        "apply",
        "--input",
        str(cases_path),
        "--base-annotation",
        str(base_path),
        "--output",
        str(output_path),
    )
    assert applied.returncode == 0, applied.stderr
    assert "修订已写入" in applied.stdout
    assert output_path.is_file()

    repeated = run_cli(
        "apply",
        "--input",
        str(cases_path),
        "--base-annotation",
        str(base_path),
        "--output",
        str(output_path),
    )
    assert repeated.returncode == 0, repeated.stderr
    assert "未改写" in repeated.stdout or "幂等" in repeated.stdout

    verified = run_cli(
        "verify",
        "--input",
        str(cases_path),
        "--base-annotation",
        str(base_path),
        "--revised-annotation",
        str(output_path),
    )
    assert verified.returncode == 0, verified.stderr
    assert "校验通过" in verified.stdout
    assert "2" in verified.stdout
    assert "确认来源：" in verified.stdout
    assert "未记录" not in verified.stdout

    rescored = run_cli(
        "rescore",
        "--input",
        str(cases_path),
        "--base-annotation",
        str(base_path),
        "--revised-annotation",
        str(output_path),
        "--output-root",
        str(report_root),
    )
    assert rescored.returncode == 0, rescored.stderr
    assert "144" in rescored.stdout
    assert "4/12" in rescored.stdout
    assert "5/12" in rescored.stdout
    assert "6/12" in rescored.stdout
    assert "预期核对：通过" in rescored.stdout
    report_dirs = list(report_root.glob("label-corrections-*"))
    assert len(report_dirs) == 1
    assert (report_dirs[0] / "comparison.json").is_file()
