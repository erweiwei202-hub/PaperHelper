import hashlib
import json
from pathlib import Path

import pytest

from myagent.review_common import canonical_sha256


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _method_for_label(label: str) -> str:
    code = label.split("-")[1][0]
    method = {"B": "bm25", "D": "dense", "H": "hybrid"}[code]
    return f"{method}_rerank" if label.endswith("R") else method


def test_file_hash_variants_normalize_crlf_and_lf(tmp_path):
    from myagent.validation_plan import _file_hash_variants

    lf_bytes = b"alpha\nbeta\n"
    crlf_bytes = b"alpha\r\nbeta\r\n"
    path = tmp_path / "sample.json"
    path.write_bytes(crlf_bytes)
    info = _file_hash_variants(path)
    assert info["line_ending"] == "crlf"
    assert info["raw_sha256"] == hashlib.sha256(crlf_bytes).hexdigest()
    assert info["lf_sha256"] == hashlib.sha256(lf_bytes).hexdigest()
    assert info["crlf_sha256"] == hashlib.sha256(crlf_bytes).hexdigest()
    assert info["bytes"] == len(crlf_bytes)
    assert info["lf_bytes"] == len(lf_bytes)
    assert info["crlf_bytes"] == len(crlf_bytes)

    path.write_bytes(lf_bytes)
    info = _file_hash_variants(path)
    assert info["line_ending"] == "lf"
    assert info["raw_sha256"] == info["lf_sha256"]
    assert info["crlf_sha256"] == hashlib.sha256(crlf_bytes).hexdigest()


def test_classify_failures_assigns_primary_and_secondary_categories():
    from myagent.validation_plan import (
        EXPECTED_CONFIG_LABELS,
        FAILURE_CAUSE_POLICY,
        classify_failures,
    )

    question_ids = [f"DEV-{number:03d}" for number in range(1, 61)]
    configs = [
        {
            "run_id": label,
            "protocol": label.split("-")[0],
            "method": _method_for_label(label),
            "rerank_enabled": label.endswith("R"),
        }
        for label in EXPECTED_CONFIG_LABELS
    ]

    def record(label: str, question_id: str) -> dict:
        return {
            "question_id": question_id,
            "config": {"run_id": label},
            "scoring_status": "scored",
            "complete_evidence_hit_at_5": 1.0,
            "required_facets": ["F1", "F2"],
            "covered_facets_at_20": ["F1", "F2"],
            "covered_facets_at_5": ["F1", "F2"],
            "candidate_ids": ["c1"],
            "final_ids": ["c1"],
            "missing_facets_at_20": [],
            "missing_facets_at_5": [],
            "first_complete_rank": 1,
            "facet_recall_at_5": 1.0,
            "facet_recall_at_20": 1.0,
            "ndcg_at_5": 1.0,
        }

    records = {
        (label, question_id): record(label, question_id)
        for label in EXPECTED_CONFIG_LABELS
        for question_id in question_ids
    }

    empty = records[("P1-B", "DEV-001")]
    empty.update(
        {
            "scoring_status": "scored_empty",
            "complete_evidence_hit_at_5": 0.0,
            "candidate_ids": [],
            "final_ids": [],
            "covered_facets_at_20": [],
            "covered_facets_at_5": [],
            "missing_facets_at_20": [],
            "missing_facets_at_5": [],
            "first_complete_rank": None,
        }
    )

    recall_gap = records[("P1-B", "DEV-002")]
    recall_gap.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "covered_facets_at_20": ["F1"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_20": ["F2"],
            "missing_facets_at_5": ["F1", "F2"],
            "first_complete_rank": None,
        }
    )

    ranking = records[("P1-B", "DEV-003")]
    ranking.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "candidate_ids": ["c1", "c2", "c3"],
            "final_ids": ["c1", "c2"],
            "covered_facets_at_20": ["F1", "F2"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_5": ["F2"],
            "first_complete_rank": None,
        }
    )

    fusion = records[("P1-H", "DEV-004")]
    fusion.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "covered_facets_at_20": ["F1"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_20": ["F2"],
            "missing_facets_at_5": ["F1", "F2"],
            "first_complete_rank": None,
        }
    )

    rewrite = records[("P2-B", "DEV-019")]
    rewrite.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "covered_facets_at_20": ["F1"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_20": ["F2"],
            "missing_facets_at_5": ["F1", "F2"],
            "first_complete_rank": None,
        }
    )

    chunk = records[("P1-D", "DEV-025")]
    chunk.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "covered_facets_at_20": ["F1"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_20": ["F2"],
            "missing_facets_at_5": ["F1", "F2"],
            "first_complete_rank": None,
        }
    )

    fusion_rewrite = records[("P2-H", "DEV-041")]
    fusion_rewrite.update(
        {
            "complete_evidence_hit_at_5": 0.0,
            "covered_facets_at_20": ["F1"],
            "covered_facets_at_5": ["F1"],
            "missing_facets_at_20": ["F2"],
            "missing_facets_at_5": ["F1", "F2"],
            "first_complete_rank": None,
        }
    )

    reviewed_pool = {"c1": ["F2"], "c2": ["F2"], "c3": []}
    annotation = {
        "questions": {
            question_id: {"reviewed_pool": reviewed_pool}
            for question_id in question_ids
        }
    }
    report = {
        "configs": configs,
        "question_results": list(records.values()),
    }
    union = {
        "P1": {"questions": {"fusion_truncated": ["DEV-004"]}},
        "P2": {"questions": {"fusion_truncated": ["DEV-041"]}},
    }

    registry, summary, totals = classify_failures(report, annotation, union)
    by_key = {(item["label"], item["question_id"]): item for item in registry}

    assert by_key[("P1-B", "DEV-001")]["primary_cause"] == "empty_result"
    assert by_key[("P1-B", "DEV-001")]["secondary_causes"] == []
    assert by_key[("P1-B", "DEV-002")]["primary_cause"] == "initial_recall_gap"
    assert by_key[("P1-B", "DEV-002")]["primary_category"] == "recall"
    ranking_item = by_key[("P1-B", "DEV-003")]
    assert ranking_item["primary_cause"] == "ranking_error"
    assert ranking_item["secondary_causes"] == ["evidence_redundancy"]
    assert ranking_item["secondary_categories"] == ["redundancy"]
    assert by_key[("P1-H", "DEV-004")]["primary_cause"] == "fusion_truncation"
    rewrite_item = by_key[("P2-B", "DEV-019")]
    assert rewrite_item["secondary_causes"] == ["query_rewrite_degeneration"]
    assert rewrite_item["secondary_categories"] == ["query"]
    chunk_item = by_key[("P1-D", "DEV-025")]
    assert chunk_item["secondary_causes"] == ["chunk_truncation"]
    assert chunk_item["secondary_categories"] == ["chunk"]
    fusion_rewrite_item = by_key[("P2-H", "DEV-041")]
    assert fusion_rewrite_item["primary_cause"] == "fusion_truncation"
    assert fusion_rewrite_item["secondary_causes"] == [
        "query_rewrite_degeneration"
    ]
    assert summary["P1-B"]["failure_count"] == 3
    assert summary["P1-B"]["primary_causes"]["empty_result"] == 1
    assert totals["failure_count"] == 7
    assert totals["primary_causes"]["fusion_truncation"] == 2
    assert "query_rewrite_degeneration" in FAILURE_CAUSE_POLICY["categories"][
        "query"
    ]
    assert "empty_result" not in FAILURE_CAUSE_POLICY["categories"]["query"]


def _fake_build_payloads(**kwargs):
    generated_at = kwargs["generated_at"]
    plan_body = {
        "schema_version": 1,
        "plan_version": "validation-plan-v1",
        "generated_at": generated_at,
        "status": "frozen_not_run",
        "note": "ok",
    }
    plan_id = canonical_sha256(plan_body)
    plan = {
        "schema_version": 1,
        "plan_version": "validation-plan-v1",
        "plan_id": plan_id,
        "generated_at": generated_at,
        "status": "frozen_not_run",
        "note": "ok",
    }
    selection_body = {
        "schema_version": 1,
        "analysis_version": "t12-selection-analysis-v1",
        "note": "ok",
    }
    analysis_id = canonical_sha256(selection_body)
    selection = {
        "schema_version": 1,
        "analysis_version": "t12-selection-analysis-v1",
        "analysis_id": analysis_id,
        "note": "ok",
    }
    return {
        "plan": plan,
        "plan_id": plan_id,
        "selection_analysis": selection,
        "selection_analysis_id": analysis_id,
        "warnings": [],
    }


def test_build_is_idempotent_and_verify_detects_tampering(
    tmp_path, monkeypatch
):
    import myagent.validation_plan as validation_plan

    monkeypatch.setattr(
        validation_plan, "_build_payloads", _fake_build_payloads
    )
    plan_path = tmp_path / "plan.json"
    manifest_path = tmp_path / "plan.manifest.json"
    selection_path = tmp_path / "selection.json"
    kwargs = {
        "output_path": plan_path,
        "manifest_path": manifest_path,
        "selection_output": selection_path,
        "generated_at": "2026-12-22T00:00:00+00:00",
    }
    first = validation_plan.build_validation_plan(**kwargs)
    assert first["ok"] is True
    assert set(first["states"].values()) == {"write"}
    plan_bytes = plan_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()
    selection_bytes = selection_path.read_bytes()

    second = validation_plan.build_validation_plan(**kwargs)
    assert set(second["states"].values()) == {"unchanged"}
    assert plan_path.read_bytes() == plan_bytes
    assert manifest_path.read_bytes() == manifest_bytes
    assert selection_path.read_bytes() == selection_bytes

    verified = validation_plan.verify_validation_plan(
        plan_path, manifest_path=manifest_path
    )
    assert verified["ok"] is True, verified["errors"]

    tampered = _read_json(plan_path)
    tampered["note"] = "tampered"
    _write_json(plan_path, tampered)
    failed = validation_plan.verify_validation_plan(
        plan_path, manifest_path=manifest_path
    )
    assert failed["ok"] is False
    failed_names = {check["name"] for check in failed["failed_checks"]}
    assert "plan_sha256" in failed_names
    assert "plan_rebuild" in failed_names
    plan_path.write_bytes(plan_bytes)

    manifest = _read_json(manifest_path)
    manifest["plan"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    failed_manifest = validation_plan.verify_validation_plan(
        plan_path, manifest_path=manifest_path
    )
    assert failed_manifest["ok"] is False
    assert any(
        check["name"] == "plan_sha256"
        for check in failed_manifest["failed_checks"]
    )


def test_validation_plan_cli_build_and_verify(
    tmp_path, monkeypatch, capsys
):
    import myagent.validation_plan as validation_plan
    from myagent.cli import main

    monkeypatch.setattr(
        validation_plan, "_build_payloads", _fake_build_payloads
    )
    plan_path = tmp_path / "plan.json"
    manifest_path = tmp_path / "plan.manifest.json"
    selection_path = tmp_path / "selection.json"
    build_code = main(
        [
            "validation-plan",
            "build",
            "--output",
            str(plan_path),
            "--manifest-output",
            str(manifest_path),
            "--selection-output",
            str(selection_path),
            "--generated-at",
            "2026-12-22T00:00:00+00:00",
        ]
    )
    assert build_code == 0
    output = capsys.readouterr().out
    assert "T12 验证冻结计划" in output
    assert "plan.json=write" in output

    verify_code = main(
        [
            "validation-plan",
            "verify",
            str(plan_path),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert verify_code == 0
    output = capsys.readouterr().out
    assert "T12 验证冻结计划校验：通过" in output
    assert "[通过] plan_rebuild" in output

    tampered = _read_json(plan_path)
    tampered["note"] = "tampered"
    _write_json(plan_path, tampered)
    failed_code = main(
        [
            "validation-plan",
            "verify",
            str(plan_path),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert failed_code == 1
    output = capsys.readouterr().out
    assert "T12 验证冻结计划校验：失败" in output


def test_real_t12_build_freezes_four_configs_and_240_combinations(
    tmp_path,
):
    from myagent.validation_plan import build_validation_plan

    root = Path(__file__).resolve().parents[1]
    formal_package = root / "data" / "retrieval" / "formal-dev-v1"
    if not (formal_package / "manifest.json").is_file():
        pytest.skip("缺少 T11 正式证据包")

    output = tmp_path / "validation-plan-v1.json"
    manifest = tmp_path / "validation-plan-v1.manifest.json"
    selection_output = tmp_path / "t12-selection-analysis-v1.json"
    built = build_validation_plan(
        output_path=output,
        manifest_path=manifest,
        selection_output=selection_output,
        generated_at="2026-12-22T00:00:00+00:00",
    )
    assert built["ok"] is True
    plan = _read_json(output)
    selection = _read_json(selection_output)

    assert plan["status"] == "frozen_not_run"
    decision = plan["decision"]
    assert decision["validation_results_used"] is False
    assert decision["val_rankings_or_labels_read"] is False
    assert decision["val_question_file_opened"] is False
    assert [
        item["label"] for item in plan["selection"]["selected_configs"]
    ] == ["P1-B", "P1-DR", "P2-H", "P2-HR"]
    card = plan["t13_experiment_card"]
    assert card["planned_scored_combinations"] == 240
    assert card["planned_support_runs"] == 60
    assert card["planned_execution_outputs_if_counting_support"] == 300
    assert card["val_read_guard"]["val_question_file_opened"] is False
    assert card["val_read_guard"]["val_rankings_or_labels_read"] is False
    assert "SRC_P1_D" in "\n".join(card["run_commands"]["rerank"])
    assert "p2-rewrite-*" not in "\n".join(
        card["run_commands"]["retrieval"]
    )

    rows = {
        row["label"]: row
        for row in plan["dev_evidence_summary"]["configs"]
    }
    assert {
        label: rows[label]["complete_evidence_hit_at_5_count"]
        for label in ("P1-B", "P1-DR", "P2-H", "P2-HR")
    } == {"P1-B": 13, "P1-DR": 38, "P2-H": 33, "P2-HR": 39}
    assert rows["P2-HR"]["failure_counts"]["primary_causes"] == {
        "empty_result": 0,
        "initial_recall_gap": 12,
        "fusion_truncation": 5,
        "ranking_error": 4,
    }
    assert selection["failure_totals"]["secondary_causes"][
        "evidence_redundancy"
    ] == 7

    frozen = plan["frozen_conditions"]
    assert frozen["rerank"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert frozen["rerank"]["max_length"] == 1024
    assert frozen["rerank"]["cache"]["t13_plan_cache_dir"] == (
        "runs/t13/cache/rerank"
    )
    assert frozen["query_protocols"]["P2"]["prompt_version"] == (
        "p2-local-visible-v1"
    )
    source_files = {
        item["role"]: item
        for item in frozen["corpus"]["source_files"]
    }
    assert "crlf" in source_files["corpus_manifest"]["matched_variants"]
    assert "crlf" in source_files["bm25_manifest"]["matched_variants"]
    assert "crlf" in source_files["papers_metadata"]["matched_variants"]
    assert frozen["corpus"]["text_tree"]["matches_t11"] in (True, None)
