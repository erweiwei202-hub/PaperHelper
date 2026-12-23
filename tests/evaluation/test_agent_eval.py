import copy
import json

import pytest

from myagent.agent_eval import (
    AgentEvaluationError,
    build_manifest,
    build_template,
    compare_configurations,
    freeze_dataset,
    load_frozen_dataset,
    read_json,
    select_scoring_attempts,
    summarize_records,
    validate_records,
    validate_paper_split,
    validate_source_inheritance,
)


def _approved_complete_template():
    dataset = build_template(version="approved-v1")
    for record in dataset["records"]:
        record["status"] = "approved"
        record["provenance"]["review_status"] = "approved"
        record["scoring"]["expected_actions"] = ["answer"]
        record["scoring"]["required_points"] = ["回答目标事实"]
    return dataset


def test_template_reaches_all_quotas_without_fake_review():
    dataset = build_template(version="draft-v1")
    records = dataset["records"]

    summary = summarize_records(records)

    assert summary["unit_count"] == 260
    assert summary["complete"] is True
    assert summary["collection_counts"] == {
        "main_qa": 120,
        "decision": 40,
        "fault": 36,
        "long_context": 64,
    }
    assert summary["split_counts"] == {"dev": 130, "val": 130}
    assert summary["status_counts"] == {"pending_review": 260}
    main_dev = [
        item
        for item in records
        if item["collection"] == "main_qa" and item["split"] == "dev"
    ]
    assert sum("cross_paper" in item["tags"] for item in main_dev) == 6
    assert sum("insufficient_evidence" in item["tags"] for item in main_dev) == 3
    assert {item["session_id"] for item in main_dev}.__len__() == 15


def test_complete_validation_rejects_missing_unit_and_wrong_round():
    records = build_template()["records"]
    missing = records[:-1]
    assert validate_records(records, require_complete=True)["complete"] is True
    with pytest.raises(AgentEvaluationError, match="long_context/val"):
        validate_records(missing, require_complete=True)

    changed = copy.deepcopy(records)
    long_record = next(
        item
        for item in changed
        if item["collection"] == "long_context"
        and item["split"] == "dev"
        and item["round"] == 16
    )
    long_record["round"] = 15
    with pytest.raises(AgentEvaluationError, match="轮次"):
        validate_records(changed, require_complete=True)


@pytest.mark.parametrize("field", ["required_points", "optional_points", "forbidden_conclusions"])
def test_driver_rejects_hidden_scoring_fields_at_any_depth(field):
    record = build_template("decision")["records"][0]
    record["driver"]["visible_history"] = [{field: "泄漏答案"}]

    with pytest.raises(AgentEvaluationError, match=f"visible_history.0.{field}"):
        validate_records([record])


def test_optional_points_are_distinct_and_legacy_records_remain_valid():
    record = build_template("main_qa")["records"][0]
    scoring = record["scoring"]
    scoring["required_points"] = ["真实任务"]
    scoring.pop("optional_points")
    validate_records([record])
    scoring["optional_points"] = ["仓库数量"]
    validate_records([record])
    for invalid in ("仓库数量", [" "], ["真实任务"], ["题量", " 题量"]):
        scoring["optional_points"] = invalid
        with pytest.raises(AgentEvaluationError):
            validate_records([record])


def test_approved_record_cannot_keep_empty_template_scoring():
    record = build_template("decision")["records"][0]
    record["status"] = "approved"
    record["provenance"]["review_status"] = "approved"

    with pytest.raises(AgentEvaluationError, match="空模板"):
        validate_records([record])


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"id":"one","id":"two"}', encoding="utf-8")

    with pytest.raises(AgentEvaluationError, match="重复键"):
        read_json(path)


def test_source_inheritance_requires_same_split_and_existing_source():
    dataset = build_template("decision")
    source, child = dataset["records"][0], dataset["records"][1]
    child["provenance"]["derived_from"] = {
        "collection": "decision",
        "split": "dev",
        "source_id": source["id"],
    }
    assert validate_source_inheritance([source, child]) == 1

    child["provenance"]["derived_from"]["split"] = "val"
    with pytest.raises(AgentEvaluationError, match="同一划分"):
        validate_source_inheritance([source, child])


def test_source_inheritance_rejects_missing_source_and_cross_split_paper():
    record = build_template("decision")["records"][0]
    record["provenance"]["derived_from"] = {
        "collection": "decision",
        "split": "dev",
        "source_id": "missing",
    }
    with pytest.raises(AgentEvaluationError, match="不存在"):
        validate_source_inheritance([record])

    record["provenance"]["derived_from"] = None
    record["paper_ids"] = ["paper-on-validation-side"]
    with pytest.raises(AgentEvaluationError, match="不属于 dev"):
        validate_paper_split(
            [record],
            paper_split={
                "dev": ["paper-on-dev-side"],
                "val": ["paper-on-validation-side"],
            },
        )


def test_freeze_is_immutable_and_round_trips_complete_approved_dataset(tmp_path):
    dataset = _approved_complete_template()
    first = freeze_dataset(
        dataset["records"], version="v1", output_root=tmp_path
    )

    loaded = load_frozen_dataset(tmp_path / "v1")
    assert first["unit_count"] == 260
    assert first["complete"] is True
    assert loaded["records"] == dataset["records"]
    assert freeze_dataset(
        dataset["records"], version="v1", output_root=tmp_path
    ) == first

    changed = copy.deepcopy(dataset["records"])
    changed[0]["driver"]["question"] = "内容已改变"
    with pytest.raises(AgentEvaluationError, match="拒绝覆盖"):
        freeze_dataset(changed, version="v1", output_root=tmp_path)


def test_freeze_refuses_pending_by_default(tmp_path):
    dataset = build_template()

    with pytest.raises(AgentEvaluationError, match="approved"):
        freeze_dataset(
            dataset["records"], version="pending", output_root=tmp_path
        )
    assert not (tmp_path / "pending").exists()


def test_detects_frozen_snapshot_tampering(tmp_path):
    dataset = _approved_complete_template()
    freeze_dataset(dataset["records"], version="v1", output_root=tmp_path)
    snapshot = tmp_path / "v1" / "records.json"
    snapshot.write_text(
        snapshot.read_text(encoding="utf-8").replace("回答目标事实", "被改动", 1),
        encoding="utf-8",
    )

    with pytest.raises(AgentEvaluationError, match="摘要"):
        load_frozen_dataset(tmp_path / "v1")


def test_scoring_attempt_selection_keeps_failures_and_first_completed_attempt():
    plan = ["u1", "u2"]
    attempts = [
        {
            "attempt_id": "a3",
            "unit_id": "u1",
            "config_id": "cfg",
            "status": "completed",
            "compliant": True,
            "sequence": 3,
        },
        {
            "attempt_id": "a1",
            "unit_id": "u1",
            "config_id": "cfg",
            "status": "timeout",
            "compliant": True,
            "sequence": 1,
        },
        {
            "attempt_id": "a2",
            "unit_id": "u1",
            "config_id": "cfg",
            "status": "completed",
            "compliant": False,
            "sequence": 2,
        },
        {
            "attempt_id": "a4",
            "unit_id": "u2",
            "config_id": "cfg",
            "status": "failed",
            "compliant": True,
            "sequence": 4,
        },
    ]

    result = select_scoring_attempts(plan, attempts, config_ids=["cfg"])

    assert result["selected"]["cfg"] == {"u1": "a3"}
    assert result["missing"]["cfg"] == ["u2"]
    assert result["attempts"] == attempts
    assert result["per_config"]["cfg"] == {
        "selected": 1,
        "missing": 1,
        "failed_execution_attempts": 2,
    }


def test_pairing_uses_only_same_context_and_keeps_pending_and_one_sided():
    left = [
        {
            "unit_id": "u1",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": False,
        },
        {
            "unit_id": "u2",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": True,
        },
        {
            "unit_id": "u3",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": None,
        },
    ]
    right = [
        {
            "unit_id": "u1",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": True,
        },
        {
            "unit_id": "u2",
            "split": "dev",
            "budget": "16k",
            "initial_state": "empty",
            "strict_success": False,
        },
        {
            "unit_id": "u3",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": False,
        },
        {
            "unit_id": "u4",
            "split": "dev",
            "budget": "8k",
            "initial_state": "empty",
            "strict_success": True,
        },
    ]

    result = compare_configurations(left, right)

    assert result["valid_pairs"] == 1
    assert result["pending_pairs"] == 1
    assert result["common"] == 2
    assert result["improved"] == ["u1"]
    assert result["tied_success"] == []
    assert result["degraded"] == []
    assert result["left_only"] == ["u2"]
    assert result["right_only"] == ["u2", "u4"]


def test_cli_template_output_is_strict_json(tmp_path):
    from myagent.agent_eval import main

    output = tmp_path / "template.json"
    assert main(["template", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 260
    assert (
        main(["validate", str(output), "--complete"]) == 0
    )


def test_full_validation_paths_reject_cross_split_inheritance(tmp_path):
    dataset = _approved_complete_template()
    records = dataset["records"]
    source = next(item for item in records if item["split"] == "dev")
    child = next(
        item
        for item in records
        if item["collection"] == "decision" and item["split"] == "val"
    )
    child["provenance"]["derived_from"] = {
        "collection": source["collection"],
        "split": source["split"],
        "source_id": source["id"],
    }

    with pytest.raises(AgentEvaluationError, match="同一划分"):
        validate_records(records, require_complete=True)
    with pytest.raises(AgentEvaluationError, match="同一划分"):
        build_manifest(records, version="bad")
    with pytest.raises(AgentEvaluationError, match="同一划分"):
        freeze_dataset(records, version="bad", output_root=tmp_path)
    assert not (tmp_path / "bad").exists()


def test_freeze_binds_paper_split_and_reload_rechecks_it(tmp_path):
    dataset = _approved_complete_template()
    records = dataset["records"]
    for record in records:
        record["paper_ids"] = [
            "dev-paper" if record["split"] == "dev" else "val-paper"
        ]
    paper_split = {"dev": ["dev-paper"], "val": ["val-paper"]}

    manifest = freeze_dataset(
        records,
        version="v-split",
        output_root=tmp_path,
        paper_split=paper_split,
    )
    loaded = load_frozen_dataset(tmp_path / "v-split")

    assert manifest["paper_split"] == paper_split
    assert manifest["paper_split_sha256"]
    assert loaded["manifest"]["paper_split"] == paper_split
    tampered = copy.deepcopy(records)
    tampered[0]["paper_ids"] = ["val-paper"]
    with pytest.raises(AgentEvaluationError, match="不属于 dev"):
        freeze_dataset(
            tampered,
            version="v-split-bad",
            output_root=tmp_path,
            paper_split=paper_split,
        )


def test_freeze_rejects_cross_split_evidence_with_valid_target(tmp_path):
    records = _approved_complete_template()["records"]
    record = next(item for item in records if item["split"] == "dev")
    record["paper_ids"] = ["selfrag"]
    record["scoring"]["evidence"] = [{"paper_id": "selfrag"}, {"paper_id": "lats"}]
    split = {"dev": ["selfrag"], "val": ["lats"]}

    with pytest.raises(AgentEvaluationError, match="不属于 dev.*lats"):
        validate_records(records, paper_split=split)
    with pytest.raises(AgentEvaluationError, match="不属于 dev.*lats"):
        freeze_dataset(records, version="mixed", output_root=tmp_path, paper_split=split)
    assert not (tmp_path / "mixed").exists()


def test_cli_complete_validation_rejects_incomplete_dataset(tmp_path):
    from myagent.agent_eval import main

    path = tmp_path / "incomplete.json"
    path.write_text(
        json.dumps(build_template()["records"][:-1]),
        encoding="utf-8",
    )

    assert main(["validate", str(path), "--complete"]) == 2


def test_cli_validation_preserves_and_checks_paper_split(tmp_path):
    from myagent.agent_eval import main

    dataset = _approved_complete_template()
    dev = next(item for item in dataset["records"] if item["split"] == "dev")
    dev["paper_ids"] = ["val-only-paper"]
    path = tmp_path / "wrong-paper.json"
    path.write_text(
        json.dumps(
            {
                "records": dataset["records"],
                "paper_split": {
                    "dev": ["dev-paper"],
                    "val": ["val-only-paper"],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert main(["validate", str(path), "--complete"]) == 2
