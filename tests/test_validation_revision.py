import copy
import json
from pathlib import Path

import pytest


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _question_map():
    from myagent.validation_revision import (
        CORRECTION_QUESTION_ID,
        EXPECTED_NEW_F1,
        EXPECTED_OLD_F1,
        EXPECTED_VAL029_OLD_FACETS,
        EXPECTED_VAL029_OLD_COVERAGE_CASES,
        EXPECTED_VAL029_OLD_EVIDENCE,
    )

    v1 = {}
    for number in range(1, 61):
        question_id = f"VAL-{number:03d}"
        f1 = (
            EXPECTED_OLD_F1
            if question_id == CORRECTION_QUESTION_ID
            else f"要点一 {question_id}"
        )
        v1[question_id] = {
            "id": question_id,
            "split": "val",
            "version": 1,
            "question": f"问题 {question_id}",
            "facets": {"F1": f1, "F2": f"要点二 {question_id}"},
        }
    v1["VAL-029"]["evidence"] = copy.deepcopy(
        EXPECTED_VAL029_OLD_EVIDENCE
    )
    v1["VAL-029"]["facets"] = copy.deepcopy(EXPECTED_VAL029_OLD_FACETS)
    v1["VAL-029"]["coverage_cases"] = copy.deepcopy(
        EXPECTED_VAL029_OLD_COVERAGE_CASES
    )
    v2 = copy.deepcopy(v1)
    v2[CORRECTION_QUESTION_ID]["version"] = 2
    v2[CORRECTION_QUESTION_ID]["facets"]["F1"] = EXPECTED_NEW_F1
    return v1, v2


def _write_question_root(root: Path, questions: dict) -> None:
    for question_id, payload in questions.items():
        _write_json(root / "val" / f"{question_id}.json", payload)


def _v2_fixture(tmp_path: Path, monkeypatch):
    import myagent.validation_revision as revision

    v1_questions, v2_questions = _question_map()
    v1_root = tmp_path / "val-v1"
    v2_root = tmp_path / "val-v2"
    _write_question_root(v1_root, v1_questions)
    _write_question_root(v2_root, v2_questions)

    frozen_text = "".join(
        revision._canonical_question_line(v2_questions[question_id]) + "\n"
        for question_id in sorted(v2_questions)
    )
    frozen_path = tmp_path / "frozen-v2" / "val.jsonl"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(frozen_text, encoding="utf-8", newline="\n")
    frozen_sha = revision.question_bank_frozen_sha256(v2_questions)
    frozen_manifest_path = tmp_path / "frozen-v2" / "val.manifest.json"
    _write_json(
        frozen_manifest_path,
        {
            "schema_version": 1,
            "bank_version": "retrieval-bank-v2",
            "split": "val",
            "status": "frozen",
            "question_count": 60,
            "question_ids": sorted(v2_questions),
            "frozen_path": str(frozen_path),
            "frozen_sha256": frozen_sha,
        },
    )

    v1_frozen_sha = revision.question_bank_frozen_sha256(v1_questions)
    source_body = {
        "schema_version": 1,
        "plan_version": "validation-plan-v1",
        "generated_at": "2026-12-22T15:03:25+08:00",
        "stage": "t12-selection-and-validation-freeze",
        "status": "frozen_not_run",
        "t13_experiment_card": {
            "planned_scored_combinations": 240,
            "planned_support_runs": 60,
            "run_commands": {
                "rerank": ["--run \"%SRC_P1_D%\""],
            },
            "val_read_guard": {
                "val_frozen_sha256": v1_frozen_sha,
            },
        },
    }
    source_plan_id = revision.canonical_sha256(source_body)
    monkeypatch.setattr(revision, "SOURCE_PLAN_ID", source_plan_id)
    source_plan = {
        "schema_version": 1,
        "plan_version": "validation-plan-v1",
        "plan_id": source_plan_id,
        "generated_at": "2026-12-22T15:03:25+08:00",
        "stage": "t12-selection-and-validation-freeze",
        "status": "frozen_not_run",
        "t13_experiment_card": copy.deepcopy(
            source_body["t13_experiment_card"]
        ),
    }
    source_plan_path = tmp_path / "validation-plan-v1.json"
    _write_json(source_plan_path, source_plan)
    source_manifest_path = tmp_path / "validation-plan-v1.manifest.json"
    _write_json(
        source_manifest_path,
        {
            "schema_version": 1,
            "manifest_version": "validation-plan-manifest-v1",
            "plan_id": source_plan_id,
            "selection_analysis": {
                "analysis_id": "a" * 64,
            },
        },
    )
    return {
        "v1_root": v1_root,
        "v2_root": v2_root,
        "frozen_manifest": frozen_manifest_path,
        "source_plan": source_plan_path,
        "source_manifest": source_manifest_path,
        "source_plan_id": source_plan_id,
    }


def _v3_fixture(tmp_path: Path, monkeypatch):
    import myagent.validation_revision as revision

    fixture = _v2_fixture(tmp_path, monkeypatch)
    v2_plan_path = tmp_path / "validation-plan-v2.json"
    v2_manifest_path = tmp_path / "validation-plan-v2.manifest.json"
    revision.build_validation_plan_v2(
        source_plan_path=fixture["source_plan"],
        source_manifest_path=fixture["source_manifest"],
        question_root_v1=fixture["v1_root"],
        question_root_v2=fixture["v2_root"],
        frozen_bank_v2_manifest_path=fixture["frozen_manifest"],
        output_path=v2_plan_path,
        manifest_path=v2_manifest_path,
        generated_at="2026-12-22T16:30:00+08:00",
        correction_time="2026-12-22T16:25:00+08:00",
        first_use_time="2026-12-22T15:23:31.051934+08:00",
        v1_run_root="E:/runs/t13",
        v2_run_root="E:/runs/t13-v2",
        rerank_cache_root="E:/runs/t13/cache/rerank",
        project_root=tmp_path,
        verify_source=False,
    )
    v2_plan = _read_json(v2_plan_path)
    monkeypatch.setattr(revision, "SOURCE_PLAN_V2_ID", v2_plan["plan_id"])

    v2_questions = {}
    for path in sorted((fixture["v2_root"] / "val").glob("VAL-*.json")):
        v2_questions[path.stem] = _read_json(path)
    v3_questions = copy.deepcopy(v2_questions)
    val029 = v3_questions["VAL-029"]
    val029["version"] = 2
    val029["facets"] = copy.deepcopy(revision.EXPECTED_VAL029_NEW_FACETS)
    val029["evidence"] = copy.deepcopy(
        revision.EXPECTED_VAL029_NEW_EVIDENCE
    )
    val029["coverage_cases"] = copy.deepcopy(
        revision.EXPECTED_VAL029_NEW_COVERAGE_CASES
    )
    v3_root = tmp_path / "val-v3"
    _write_question_root(v3_root, v3_questions)
    frozen_text = "".join(
        revision._canonical_question_line(v3_questions[question_id]) + "\n"
        for question_id in sorted(v3_questions)
    )
    frozen_path = tmp_path / "frozen-v3" / "val.jsonl"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(frozen_text, encoding="utf-8", newline="\n")
    frozen_sha = revision.question_bank_frozen_sha256(v3_questions)
    frozen_manifest_path = tmp_path / "frozen-v3" / "val.manifest.json"
    _write_json(
        frozen_manifest_path,
        {
            "schema_version": 1,
            "bank_version": "retrieval-bank-v3",
            "split": "val",
            "status": "frozen",
            "question_count": 60,
            "question_ids": sorted(v3_questions),
            "frozen_path": str(frozen_path),
            "frozen_sha256": frozen_sha,
        },
    )
    return {
        **fixture,
        "v2_plan": v2_plan_path,
        "v2_manifest": v2_manifest_path,
        "v2_plan_id": v2_plan["plan_id"],
        "v3_root": v3_root,
        "v3_frozen_manifest": frozen_manifest_path,
        "v3_questions": v3_questions,
    }


def test_validate_question_correction_accepts_only_val_050_f1_and_version():
    from myagent.validation_revision import validate_question_correction

    v1, v2 = _question_map()
    result = validate_question_correction(v1, v2)
    assert result["question_id"] == "VAL-050"
    assert result["fields_changed"] == ["version", "facets.F1"]
    assert result["other_questions_identical"] is True
    assert result["question_text_changed"] is False

    changed_other = copy.deepcopy(v2)
    changed_other["VAL-001"]["question"] = "改了别的题"
    with pytest.raises(ValueError, match="只允许 VAL-050 变化"):
        validate_question_correction(v1, changed_other)

    changed_facet = copy.deepcopy(v2)
    changed_facet["VAL-050"]["facets"]["F2"] = "改了其它要点"
    with pytest.raises(ValueError, match="除 F1 外的其它要点"):
        validate_question_correction(v1, changed_facet)

    changed_version = copy.deepcopy(v2)
    changed_version["VAL-050"]["version"] = 3
    with pytest.raises(ValueError, match="版本必须"):
        validate_question_correction(v1, changed_version)

    changed_field = copy.deepcopy(v2)
    changed_field["VAL-050"]["standalone_query"] = "改了查询"
    with pytest.raises(ValueError, match="除 version 与 facets.F1 外"):
        validate_question_correction(v1, changed_field)


def test_build_and_verify_v2_plan_is_immutable_and_detects_tampering(
    tmp_path, monkeypatch
):
    from myagent.validation_revision import (
        build_validation_plan_v2,
        verify_validation_plan_v2,
    )

    fixture = _v2_fixture(tmp_path, monkeypatch)
    plan_path = tmp_path / "validation-plan-v2.json"
    manifest_path = tmp_path / "validation-plan-v2.manifest.json"
    kwargs = {
        "source_plan_path": fixture["source_plan"],
        "source_manifest_path": fixture["source_manifest"],
        "question_root_v1": fixture["v1_root"],
        "question_root_v2": fixture["v2_root"],
        "frozen_bank_v2_manifest_path": fixture["frozen_manifest"],
        "output_path": plan_path,
        "manifest_path": manifest_path,
        "generated_at": "2026-12-22T16:30:00+08:00",
        "correction_time": "2026-12-22T16:25:00+08:00",
        "first_use_time": "2026-12-22T15:23:31.051934+08:00",
        "v1_run_root": "E:/runs/t13",
        "v2_run_root": "E:/runs/t13-v2",
        "rerank_cache_root": "E:/runs/t13/cache/rerank",
        "project_root": tmp_path,
        "verify_source": False,
    }

    first = build_validation_plan_v2(**kwargs)
    assert first["ok"] is True
    assert set(first["states"].values()) == {"write"}
    plan_bytes = plan_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()

    second = build_validation_plan_v2(**kwargs)
    assert set(second["states"].values()) == {"unchanged"}
    assert plan_path.read_bytes() == plan_bytes
    assert manifest_path.read_bytes() == manifest_bytes

    plan = _read_json(plan_path)
    assert plan["plan_version"] == "validation-plan-v2"
    assert plan["status"] == "frozen_question_correction_not_run"
    assert plan["t13_experiment_card"]["planned_scored_combinations"] == 240
    commands = plan["question_correction"]["execution_rebinding"]["commands"]
    assert "%REWRITE_RUN%" in "\n".join(commands["retrieval"])
    assert "%SRC_P1_D%" in "\n".join(commands["rerank"])
    assert "%SRC_P2_H%" in "\n".join(commands["rerank"])
    assert "--dense-dir .cache/dense --model-dir models/bge-m3" in "\n".join(
        commands["retrieval"]
    )
    discovery = commands["rewrite_discovery"] + commands["source_discovery"]
    assert any("REWRITE_COUNT" in line for line in discovery)
    assert any("SRC_P1_D" in line for line in discovery)
    assert any("SRC_P2_H" in line for line in discovery)
    assert plan["question_correction"]["trigger"]["score_based_tuning"] is False

    verified = verify_validation_plan_v2(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert verified["ok"] is True, verified["errors"]
    verified_names = {check["name"] for check in verified["checks"]}
    assert {"plan_rebuild", "plan_bytes_rebuild", "manifest_rebuild"} <= (
        verified_names
    )

    tampered = _read_json(plan_path)
    tampered["status"] = "tampered"
    _write_json(plan_path, tampered)
    failed = verify_validation_plan_v2(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert failed["ok"] is False
    failed_names = {check["name"] for check in failed["failed_checks"]}
    assert "plan_sha256" in failed_names
    assert "plan_rebuild" in failed_names

    plan_path.write_bytes(plan_bytes)
    manifest = _read_json(manifest_path)
    manifest["plan"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    failed_manifest = verify_validation_plan_v2(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert failed_manifest["ok"] is False
    assert any(
        check["name"] == "plan_sha256"
        for check in failed_manifest["failed_checks"]
    )

    manifest_path.write_bytes(manifest_bytes)
    frozen_manifest = _read_json(fixture["frozen_manifest"])
    frozen_manifest["frozen_sha256"] = "f" * 64
    _write_json(fixture["frozen_manifest"], frozen_manifest)
    with pytest.raises(ValueError, match="冻结快照摘要"):
        build_validation_plan_v2(
            **{
                **kwargs,
                "output_path": tmp_path / "validation-plan-other.json",
                "manifest_path": tmp_path / "validation-plan-other.manifest.json",
            }
        )


def test_cli_validation_plan_v2_build_and_verify(
    tmp_path, monkeypatch, capsys
):
    from myagent.cli import main

    fixture = _v2_fixture(tmp_path, monkeypatch)
    plan_path = tmp_path / "validation-plan-v2.json"
    manifest_path = tmp_path / "validation-plan-v2.manifest.json"
    build_code = main(
        [
            "validation-plan",
            "build-v2",
            "--source-plan",
            str(fixture["source_plan"]),
            "--source-manifest",
            str(fixture["source_manifest"]),
            "--question-root-v1",
            str(fixture["v1_root"]),
            "--question-root-v2",
            str(fixture["v2_root"]),
            "--frozen-bank-manifest",
            str(fixture["frozen_manifest"]),
            "--output",
            str(plan_path),
            "--manifest-output",
            str(manifest_path),
            "--generated-at",
            "2026-12-22T16:30:00+08:00",
            "--correction-time",
            "2026-12-22T16:25:00+08:00",
            "--first-use-time",
            "2026-12-22T15:23:31.051934+08:00",
            "--v1-run-root",
            "E:/runs/t13",
            "--v2-run-root",
            "E:/runs/t13-v2",
            "--rerank-cache-root",
            "E:/runs/t13/cache/rerank",
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert build_code == 0
    output = capsys.readouterr().out
    assert "T13 验证冻结计划 v2：已生成/核对" in output
    assert "validation-plan-v2.json=write" in output

    verify_code = main(
        [
            "validation-plan",
            "verify-v2",
            str(plan_path),
            "--manifest",
            str(manifest_path),
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert verify_code == 0
    output = capsys.readouterr().out
    assert "T13 验证冻结计划 v2 校验：通过" in output
    assert "[通过] plan_rebuild" in output

    tampered = _read_json(plan_path)
    tampered["status"] = "tampered"
    _write_json(plan_path, tampered)
    failed_code = main(
        [
            "validation-plan",
            "verify-v2",
            str(plan_path),
            "--manifest",
            str(manifest_path),
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert failed_code == 1
    assert "T13 验证冻结计划 v2 校验：失败" in capsys.readouterr().out


def test_validation_revision_run_defaults_follow_project_root(
    tmp_path, monkeypatch
):
    import myagent.validation_revision as revision

    fixture = _v2_fixture(tmp_path, monkeypatch)
    first_use = tmp_path / "runs" / "t13" / "first-use.txt"
    first_use.parent.mkdir(parents=True, exist_ok=True)
    first_use.write_text("2026-12-22T15:23:31.051934+08:00", encoding="utf-8")
    plan_path = tmp_path / "custom-v2.json"
    manifest_path = tmp_path / "custom-v2.manifest.json"
    revision.build_validation_plan_v2(
        source_plan_path=fixture["source_plan"],
        source_manifest_path=fixture["source_manifest"],
        question_root_v1=fixture["v1_root"],
        question_root_v2=fixture["v2_root"],
        frozen_bank_v2_manifest_path=fixture["frozen_manifest"],
        output_path=plan_path,
        manifest_path=manifest_path,
        generated_at="2026-12-22T16:30:00+08:00",
        correction_time="2026-12-22T16:25:00+08:00",
        project_root=tmp_path,
        verify_source=False,
    )
    plan = _read_json(plan_path)
    correction = plan["question_correction"]
    rebinding = correction["execution_rebinding"]
    assert Path(rebinding["v1_run_root"]) == tmp_path / "runs" / "t13"
    assert Path(rebinding["v2_run_root"]) == tmp_path / "runs" / "t13-v2"
    assert Path(rebinding["rerank_cache_dir"]) == (
        tmp_path / "runs" / "t13" / "cache" / "rerank"
    )
    assert correction["trigger"]["first_val_use_at"] == (
        "2026-12-22T15:23:31.051934+08:00"
    )
    default_paths = revision._default_run_paths(tmp_path)
    assert Path(default_paths["v3_run_root"]) == (
        tmp_path / "runs" / "t13-v3"
    )


def test_validate_question_revision_v3_accepts_only_approved_val029_split():
    from myagent.validation_revision import (
        EXPECTED_VAL029_NEW_COVERAGE_CASES,
        EXPECTED_VAL029_NEW_EVIDENCE,
        EXPECTED_VAL029_NEW_FACETS,
        validate_question_revision_v3,
    )

    _v1, v2 = _question_map()
    v3 = copy.deepcopy(v2)
    q = v3["VAL-029"]
    q["version"] = 2
    q["facets"] = copy.deepcopy(EXPECTED_VAL029_NEW_FACETS)
    q["evidence"] = copy.deepcopy(EXPECTED_VAL029_NEW_EVIDENCE)
    q["coverage_cases"] = copy.deepcopy(
        EXPECTED_VAL029_NEW_COVERAGE_CASES
    )

    result = validate_question_revision_v3(v2, v3)
    assert result["question_id"] == "VAL-029"
    assert result["fields_changed_vs_v2"] == [
        "version",
        "facets",
        "evidence",
        "coverage_cases",
    ]
    assert result["question_text_changed"] is False
    assert result["other_questions_identical"] is True

    changed_other = copy.deepcopy(v3)
    changed_other["VAL-001"]["question"] = "改了别的题"
    with pytest.raises(ValueError, match="只允许 VAL-029 变化"):
        validate_question_revision_v3(v2, changed_other)

    changed_facet = copy.deepcopy(v3)
    changed_facet["VAL-029"]["facets"]["F1"] = "改了要点"
    with pytest.raises(ValueError, match="v3 facets"):
        validate_question_revision_v3(v2, changed_facet)

    changed_evidence = copy.deepcopy(v3)
    changed_evidence["VAL-029"]["evidence"][1]["facets"] = ["F1"]
    with pytest.raises(ValueError, match="v3 evidence"):
        validate_question_revision_v3(v2, changed_evidence)

    changed_coverage = copy.deepcopy(v3)
    changed_coverage["VAL-029"]["coverage_cases"][1]["facets"] = [
        "F1",
        "F2",
        "F3",
    ]
    with pytest.raises(ValueError, match="v3 coverage_cases"):
        validate_question_revision_v3(v2, changed_coverage)

    changed_query = copy.deepcopy(v3)
    changed_query["VAL-029"]["standalone_query"] = "改了查询"
    with pytest.raises(
        ValueError,
        match="除 version、facets、evidence、coverage_cases",
    ):
        validate_question_revision_v3(v2, changed_query)


def test_build_and_verify_v3_plan_is_immutable_and_detects_tampering(
    tmp_path, monkeypatch
):
    from myagent.validation_revision import (
        build_validation_plan_v3,
        verify_validation_plan_v3,
    )

    fixture = _v3_fixture(tmp_path, monkeypatch)
    plan_path = tmp_path / "validation-plan-v3.json"
    manifest_path = tmp_path / "validation-plan-v3.manifest.json"
    kwargs = {
        "source_plan_path": fixture["v2_plan"],
        "source_manifest_path": fixture["v2_manifest"],
        "question_root_v1": fixture["v1_root"],
        "question_root_v2": fixture["v2_root"],
        "question_root_v3": fixture["v3_root"],
        "frozen_bank_v2_manifest_path": fixture["frozen_manifest"],
        "frozen_bank_v3_manifest_path": fixture["v3_frozen_manifest"],
        "output_path": plan_path,
        "manifest_path": manifest_path,
        "generated_at": "2026-12-22T17:20:00+08:00",
        "revision_time": "2026-12-22T17:15:00+08:00",
        "first_use_time": "2026-12-22T15:23:31.051934+08:00",
        "v1_run_root": "E:/runs/t13",
        "v2_run_root": "E:/runs/t13-v2",
        "v3_run_root": "E:/runs/t13-v3",
        "rerank_cache_root": "E:/runs/t13/cache/rerank",
        "project_root": tmp_path,
        "verify_source": False,
    }

    first = build_validation_plan_v3(**kwargs)
    assert first["ok"] is True
    assert set(first["states"].values()) == {"write"}
    plan_bytes = plan_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()

    second = build_validation_plan_v3(**kwargs)
    assert set(second["states"].values()) == {"unchanged"}
    assert plan_path.read_bytes() == plan_bytes
    assert manifest_path.read_bytes() == manifest_bytes

    plan = _read_json(plan_path)
    assert plan["plan_version"] == "validation-plan-v3"
    assert plan["status"] == "frozen_question_revision_v3_not_run"
    assert "question_correction" not in plan
    revision = plan["question_revision"]
    assert revision["revision_id"] == (
        "val-029-facet-split-and-val-050-preserved-v3"
    )
    assert revision["trigger"]["score_based_tuning"] is False
    assert revision["question_change"]["changed_question_ids_vs_v1"] == [
        "VAL-029",
        "VAL-050",
    ]
    assert revision["unchanged_experiment_choices"][
        "planned_scored_combinations"
    ] == 240
    rebinding = revision["execution_rebinding"]
    assert rebinding["question_dir"] == "val-v3/val"
    assert rebinding["v3_run_root"] == "E:/runs/t13-v3"
    assert (
        rebinding["supersession_marker"]
        == "E:/runs/t13-v2/superseded-by-validation-v3.json"
    )
    commands = rebinding["commands"]
    assert "%REWRITE_RUN%" in "\n".join(commands["retrieval"])
    assert "%SRC_P1_D%" in "\n".join(commands["rerank"])
    assert "%SRC_P2_H%" in "\n".join(commands["rerank"])
    assert "--questions-dir val-v3/val" in "\n".join(
        commands["rewrite"] + commands["retrieval"]
    )
    assert revision["derivation_chain"][0]["plan_id"] == (
        fixture["source_plan_id"]
    )
    assert revision["derivation_chain"][1]["plan_id"] == (
        fixture["v2_plan_id"]
    )

    verified = verify_validation_plan_v3(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert verified["ok"] is True, verified["errors"]
    verified_names = {check["name"] for check in verified["checks"]}
    assert {
        "plan_rebuild",
        "plan_bytes_rebuild",
        "manifest_rebuild",
        "manifest_derived_from_v2",
        "derivation_chain",
    } <= verified_names

    tampered = _read_json(plan_path)
    tampered["status"] = "tampered"
    _write_json(plan_path, tampered)
    failed = verify_validation_plan_v3(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert failed["ok"] is False
    failed_names = {check["name"] for check in failed["failed_checks"]}
    assert "plan_sha256" in failed_names
    assert "plan_rebuild" in failed_names

    plan_path.write_bytes(plan_bytes)
    manifest = _read_json(manifest_path)
    manifest["plan"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    failed_manifest = verify_validation_plan_v3(
        plan_path,
        manifest_path=manifest_path,
        project_root=tmp_path,
        verify_source=False,
    )
    assert failed_manifest["ok"] is False
    assert any(
        check["name"] == "plan_sha256"
        for check in failed_manifest["failed_checks"]
    )

    manifest_path.write_bytes(manifest_bytes)
    frozen_manifest = _read_json(fixture["v3_frozen_manifest"])
    frozen_manifest["frozen_sha256"] = "f" * 64
    _write_json(fixture["v3_frozen_manifest"], frozen_manifest)
    with pytest.raises(ValueError, match="冻结快照摘要"):
        build_validation_plan_v3(
            **{
                **kwargs,
                "output_path": tmp_path / "validation-plan-other.json",
                "manifest_path": tmp_path
                / "validation-plan-other.manifest.json",
            }
        )


def test_cli_validation_plan_v3_build_and_verify(
    tmp_path, monkeypatch, capsys
):
    from myagent.cli import main

    fixture = _v3_fixture(tmp_path, monkeypatch)
    plan_path = tmp_path / "validation-plan-v3.json"
    manifest_path = tmp_path / "validation-plan-v3.manifest.json"
    build_code = main(
        [
            "validation-plan",
            "build-v3",
            "--source-plan",
            str(fixture["v2_plan"]),
            "--source-manifest",
            str(fixture["v2_manifest"]),
            "--question-root-v1",
            str(fixture["v1_root"]),
            "--question-root-v2",
            str(fixture["v2_root"]),
            "--question-root-v3",
            str(fixture["v3_root"]),
            "--frozen-bank-v2-manifest",
            str(fixture["frozen_manifest"]),
            "--frozen-bank-v3-manifest",
            str(fixture["v3_frozen_manifest"]),
            "--output",
            str(plan_path),
            "--manifest-output",
            str(manifest_path),
            "--generated-at",
            "2026-12-22T17:20:00+08:00",
            "--revision-time",
            "2026-12-22T17:15:00+08:00",
            "--first-use-time",
            "2026-12-22T15:23:31.051934+08:00",
            "--v1-run-root",
            "E:/runs/t13",
            "--v2-run-root",
            "E:/runs/t13-v2",
            "--v3-run-root",
            "E:/runs/t13-v3",
            "--rerank-cache-root",
            "E:/runs/t13/cache/rerank",
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert build_code == 0
    output = capsys.readouterr().out
    assert "T13 验证冻结计划 v3：已生成/核对" in output
    assert "validation-plan-v3.json=write" in output

    verify_code = main(
        [
            "validation-plan",
            "verify-v3",
            str(plan_path),
            "--manifest",
            str(manifest_path),
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert verify_code == 0
    output = capsys.readouterr().out
    assert "T13 验证冻结计划 v3 校验：通过" in output
    assert "[通过] plan_rebuild" in output

    tampered = _read_json(plan_path)
    tampered["status"] = "tampered"
    _write_json(plan_path, tampered)
    failed_code = main(
        [
            "validation-plan",
            "verify-v3",
            str(plan_path),
            "--manifest",
            str(manifest_path),
            "--project-root",
            str(tmp_path),
            "--skip-source-verify",
        ]
    )
    assert failed_code == 1
    assert "T13 验证冻结计划 v3 校验：失败" in capsys.readouterr().out
