import copy

import pytest

from myagent.corpus.chunk_store import lookup_chunk
from myagent.evaluation.agent_datasets import (
    load_dataset_payload,
    validate_m1_dataset,
    validate_qa_dataset,
)
from myagent.evaluation.agent_eval import AgentEvaluationError
from myagent.evaluation.agent_scoring import (
    _semantic_fields,
    attempts_for_unit,
    build_review_sample,
    call_judge,
    evaluate_unit,
    normalize_execution_attempt,
    validate_review_decision,
)
from myagent.experiments.agent_evaluation import _validate_dataset_for_card
from myagent.experiments.offline_agent_eval import OfflineSemanticJudge


def _qa_payload():
    return load_dataset_payload(
        "data/agent_eval/pilot-qa-draft-v3.json"
    )["payload"]


def _m1_payload():
    return load_dataset_payload("data/agent_eval/m1-draft-v1.json")[
        "payload"
    ]


def test_v3_validation_reports_exact_stage_one_counts():
    summary = validate_qa_dataset(_qa_payload())

    assert summary["group_count"] == 4
    assert summary["unit_count"] == 16
    assert summary["response_units"] == 10
    assert summary["response_required_points"] == 27
    assert summary["response_optional_points"] == 3
    assert summary["evidence_bindings"] == 18
    assert summary["groups"] == {
        "qa-dev-01": [1, 2, 3, 4],
        "qa-dev-06": [1, 2, 3, 4],
        "qa-dev-09": [1, 2, 3, 4],
        "qa-dev-12": [1, 2, 3, 4],
    }
    assert summary["status_counts"] == {"pending_review": 16}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda payload: payload["paper_split"]["dev"].append(
                "paper-only-in-dataset"
            ),
            "paper_split",
        ),
    ],
)
def test_dataset_split_must_match_project_authority(mutation, message):
    payload = _qa_payload()
    mutation(payload)
    with pytest.raises(AgentEvaluationError, match=message):
        _validate_dataset_for_card("QA-pilot", payload)


def test_cross_paper_chunk_and_wrong_quote_fail_before_execution():
    payload = _qa_payload()
    records = payload["records"]
    first = records[0]
    other_paper_evidence = next(
        evidence
        for record in records
        for evidence in record["scoring"]["evidence"]
        if evidence["paper_id"] != first["paper_ids"][0]
    )
    first["scoring"]["evidence"][0]["chunk_ids"] = [
        other_paper_evidence["chunk_ids"][0]
    ]
    with pytest.raises(AgentEvaluationError, match="跨错论文"):
        validate_qa_dataset(payload)

    payload = _qa_payload()
    payload["records"][0]["scoring"]["evidence"][0]["quote"] = (
        "仓库中不存在的伪造原句"
    )
    with pytest.raises(AgentEvaluationError, match="原句不在块"):
        validate_qa_dataset(payload)


def test_m1_quota_controls_and_reversal_contract():
    summary = validate_m1_dataset(_m1_payload())

    assert summary["unit_count"] == 16
    assert summary["pair_count"] == 6
    assert summary["controls"] == {
        "missing_condition": 2,
        "explicit_condition": 2,
    }
    assert summary["status_counts"] == {"pending_review": 16}

    payload = _m1_payload()
    left = next(item for item in payload["records"] if item["id"] == "m1-u03")
    right = next(item for item in payload["records"] if item["id"] == "m1-u04")
    left["driver"]["history"][3]["message"] = "适用范围设置为多数任务。"
    left["driver"]["history"][4]["message"] = "更正：适用范围设置为 ALCE。"
    right["driver"]["history"][3]["message"] = "适用范围设置为 ALCE。"
    right["driver"]["history"][4]["message"] = "更正：适用范围设置为多数任务。"
    with pytest.raises(AgentEvaluationError, match="未按最后更正反转"):
        validate_m1_dataset(payload)


def test_normalized_attempt_statuses_and_first_compliant_selection():
    config = {"max_model_calls": 2, "max_searches": 1, "max_tool_calls": 1}
    assert normalize_execution_attempt(
        {
            "attempt_id": "a1",
            "status": "ok",
            "action": "answer",
            "budget": {"model_calls": 1, "search_calls": 0, "tool_calls": 0},
            "model_requests": [{}],
            "tool_calls": [],
        },
        config=config,
    )["status"] == "completed"
    timeout = normalize_execution_attempt(
        {
            "attempt_id": "a2",
            "status": "error",
            "termination_events": [{"reason": "time_limit"}],
        },
        config=config,
    )
    assert timeout["status"] == "timeout"
    interrupted = normalize_execution_attempt(
        {"attempt_id": "a3", "status": "interrupted"},
        config=config,
    )
    assert interrupted["status"] == "cancelled"

    plan_unit = {"unit_id": "u1", "turn_id": "t1", "agent_config": config}
    archive = {
        "turns": [
            {
                "turn_id": "t1",
                "scoring_attempt_id": "a1",
                "attempts": [
                    {
                        "attempt_id": "a1",
                        "status": "ok",
                        "action": "answer",
                        "budget": {
                            "model_calls": 1,
                            "search_calls": 0,
                            "tool_calls": 0,
                        },
                        "model_requests": [{"visible_evidence_ids": []}],
                        "tool_calls": [],
                    },
                    {
                        "attempt_id": "a2",
                        "status": "ok",
                        "action": "answer",
                        "budget": {
                            "model_calls": 1,
                            "search_calls": 0,
                            "tool_calls": 0,
                        },
                        "model_requests": [],
                        "tool_calls": [],
                    },
                ],
            }
        ]
    }
    assert attempts_for_unit(plan_unit, archive)[
        "selected_attempt_id"
    ] == "a1"

    archive["turns"][0]["scoring_attempt_id"] = "a2"
    with pytest.raises(AgentEvaluationError, match="首个 completed"):
        attempts_for_unit(plan_unit, archive)


def test_legacy_record_without_optional_points_remains_scorable():
    record = copy.deepcopy(_qa_payload()["records"][0])
    record["scoring"].pop("optional_points", None)

    selected_fields = _semantic_fields(record, None, None)
    assert selected_fields["optional_total"] == 0


def _judge_points(record, answer):
    scoring = record["scoring"]
    sample = {
        "answer": answer,
        "required_points": scoring["required_points"],
        "optional_points": scoring.get("optional_points", []),
        "expected_actions": scoring["expected_actions"],
        "expected_condition": scoring.get("expected_condition"),
        "visible_evidence": [],
        "standard_evidence": scoring["evidence"],
        "claims": [],
        "citations": [],
        "forbidden_conclusions": scoring.get("forbidden_conclusions", []),
    }
    result = OfflineSemanticJudge().judge(sample)
    return result, result["points"]


def test_offline_semantic_judge_covers_required_development_examples():
    records = {item["id"]: item for item in _qa_payload()["records"]}
    _, first = _judge_points(
        records["qa-dev-01-r1"],
        "Self-RAG 结合检索与自我反思，提高回答质量与事实性。",
    )
    assert sum(point["status"] == "covered" for point in first) == 1
    _, second = _judge_points(
        records["qa-dev-01-r1"],
        "Self-RAG 结合检索与自我反思，提高回答质量与事实性；"
        "模型根据需要自主决定是否检索。",
    )
    assert sum(point["status"] == "covered" for point in second) == 2
    _, third = _judge_points(
        records["qa-dev-01-r1"],
        "Self-RAG 结合检索与自我反思，提高回答质量与事实性；"
        "模型根据需要自主决定是否检索；"
        "模型使用反思标记评价检索到的段落和自身生成的内容。",
    )
    assert sum(point["status"] == "covered" for point in third) == 3

    _, issue = _judge_points(
        records["qa-dev-06-r1"],
        "SWE-bench 的任务来自真实 GitHub issue 和对应的 pull request；"
        "模型根据问题描述编辑给定代码库来解决问题。",
    )
    assert sum(
        point["status"] == "covered" and point["kind"] == "required"
        for point in issue
    ) == 2
    assert sum(
        point["status"] == "covered" and point["kind"] == "optional"
        for point in issue
    ) == 0

    _, osworld = _judge_points(
        records["qa-dev-12-r1"],
        "OSWorld 的主体任务总数为 369；另有 43 个 Windows 任务用于分析；"
        "单应用任务有 268 个。",
    )
    assert sum(point["status"] == "covered" for point in osworld) == 3


def test_full_third_answer_without_valid_citation_can_be_3_of_3_but_fails():
    payload = _qa_payload()
    record = next(
        item for item in payload["records"] if item["id"] == "qa-dev-01-r1"
    )
    chunk = lookup_chunk(
        record["scoring"]["evidence"][0]["chunk_ids"][0]
    )
    if "chunk" in chunk:
        chunk = chunk["chunk"]
    answer = (
        "Self-RAG 结合检索与自我反思，提高回答质量与事实性；"
        "模型根据需要自主决定是否检索；"
        "模型使用反思标记评价检索到的段落和自身生成的内容。"
    )
    attempt = {
        "attempt_id": "a1",
        "status": "ok",
        "action": "answer",
        "answer": answer,
        "claims": [{"text": answer, "chunk_ids": [chunk["chunk_id"]]}],
        "citations": [],
        "tool_calls": [{"name": "search_papers"}],
        "model_requests": [
            {"visible_evidence_ids": [chunk["chunk_id"]]}
        ],
        "evidence": [
            {
                "chunk_id": chunk["chunk_id"],
                "paper_id": chunk["paper_id"],
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "line_start": chunk["line_start"],
                "line_end": chunk["line_end"],
                "text": chunk["text"],
                "corpus_version": "corpus",
                "chunking_version": "chunks",
            }
        ],
        "budget": {
            "model_calls": 2,
            "search_calls": 1,
            "tool_calls": 1,
        },
        "termination_events": [],
    }
    resource = {
        "corpus_sha256": "corpus",
        "chunks_sha256": "chunks",
        "chunk_config_sha256": None,
    }
    sample = build_review_sample(
        record=record,
        attempt=attempt,
        history=[],
        review_id="blind-test",
    )
    review = call_judge(OfflineSemanticJudge(), sample)
    assert review["status"] == "reviewed"
    plan_unit = {
        "unit_id": record["id"],
        "record_id": record["id"],
        "config_id": "slot",
        "internal_session_id": "s01",
        "turn_id": "t01",
        "round": 1,
        "agent_config": {
            "max_model_calls": 6,
            "max_searches": 2,
            "max_tool_calls": 5,
            "max_input_tokens": 16000,
        },
        "attempts": [],
    }
    archive = {
        "turns": [
            {
                "turn_id": "t01",
                "scoring_attempt_id": "a1",
                "attempts": [attempt],
            }
        ]
    }
    row = evaluate_unit(
        plan_unit=plan_unit,
        record=record,
        archive=archive,
        review=review,
        resource_identity=resource,
        raw_paths={
            "session": "raw/slot/sessions/s01.json",
            "trace": "raw/slot/traces/s01.jsonl",
        },
    )

    assert row["required_covered"] == 3
    assert row["required_total"] == 3
    assert row["citation_ok"] is False
    assert row["strict_success"] is False


def test_review_output_must_audit_all_answer_statements_and_missing_fields():
    sample = {
        "answer": "事实一。事实二。",
        "required_points": ["要点"],
        "optional_points": [],
        "visible_evidence": [],
        "standard_evidence": [],
        "citations": [],
        "forbidden_conclusions": [],
    }
    raw = {
        "ready": True,
        "statement_audit_complete": True,
        "points": [
            {
                "text": "要点",
                "kind": "required",
                "status": "covered",
                "reason": "已覆盖",
            }
        ],
        "claims": [
            {
                "text": "事实一",
                "status": "unsupported",
                "evidence_chunk_ids": [],
                "citation_chunk_ids": [],
                "reason": "无证据",
            }
        ],
        "forbidden_conclusions": [],
    }

    pending = validate_review_decision(raw, sample)
    assert pending["status"] == "pending"
    assert "完整回答" in pending["reasons"][0]

    raw["claims"].append(
        {
            "text": "事实二",
            "status": "unsupported",
            "evidence_chunk_ids": [],
            "citation_chunk_ids": [],
            "reason": "无证据",
        }
    )
    assert validate_review_decision(raw, sample)["status"] == "reviewed"
    raw.pop("statement_audit_complete")
    assert validate_review_decision(raw, sample)["status"] == "pending"
