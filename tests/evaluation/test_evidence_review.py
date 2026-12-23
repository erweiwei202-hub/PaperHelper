import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest


RULE_VERSION = "evidence-review-v1"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        keys = set(value)
        for item in value.values():
            keys.update(all_keys(item))
        return keys
    if isinstance(value, list):
        keys: set[str] = set()
        for item in value:
            keys.update(all_keys(item))
        return keys
    return set()


def make_pair(
    chunk_id: str,
    text: str,
    *,
    paper_id: str = "paper-a",
    initial_facets: list[str] | None = None,
) -> dict:
    return {
        "paper_id": paper_id,
        "title": f"{paper_id} title",
        "section": "1 Introduction",
        "section_heading_line": 1,
        "line_start": 10,
        "line_end": 12,
        "char_start": 0,
        "char_end": len(text),
        "source_path": f"reference/corpus/papers/text/{paper_id}.txt",
        "text": text,
        "text_sha256": text_sha256(text),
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
        "initial_positive": bool(initial_facets),
        "initial_facets": list(initial_facets or []),
    }


def make_question(
    question_id: str,
    split: str,
    pairs: dict[str, dict],
    *,
    question: str | None = None,
    facets: dict[str, str] | None = None,
    version: int = 1,
) -> dict:
    facet_map = facets or {"F1": "要点一", "F2": "要点二"}
    question_text = question or f"{question_id} 的问题是什么？"
    snapshot = {
        "id": question_id,
        "type": "mechanism",
        "question": question_text,
        "facets": facet_map,
        "paper_ids": ["paper-a"],
        "paper_hint": "explicit",
        "version": version,
    }
    return {
        "question_id": question_id,
        "split": split,
        "question": question_text,
        "question_version": version,
        "question_snapshot": snapshot,
        "candidate_rows": len(pairs),
        "deduplicated_candidates": len(pairs),
        "initial_positive_count": sum(
            1 for pair in pairs.values() if pair.get("initial_positive")
        ),
        "initial_positives_outside_pool": 0,
        "pairs": pairs,
    }


def build_fixture(
    tmp_path: Path,
    *,
    dev_questions: dict[str, dict] | None = None,
    val_questions: dict[str, dict] | None = None,
    pool_version: str = "pool-v1",
    annotations: dict | None = None,
    legacy_decisions: list[dict] | None = None,
) -> dict:
    root = tmp_path / "source"
    dev_questions = dev_questions or {
        "DEV-001": make_question(
            "DEV-001",
            "dev",
            {
                "A": make_pair("A", "alpha answer supports F1"),
                "B": make_pair("B", "beta passage has no target evidence"),
                "C": make_pair("C", "gamma answer supports F2"),
            },
        )
    }
    val_questions = val_questions or {}
    questions = {**dev_questions, **val_questions}
    write_json(
        root / "pool" / "pool.json",
        {
            "schema_version": 1,
            "source_runs": [
                {
                    "run_id": "run-hidden",
                    "run_dir": "runs/retrieval/run-hidden",
                    "protocol": "P1",
                    "method": "bm25",
                }
            ],
            "questions": questions,
            "pool_version": pool_version,
        },
    )
    chunk_records: list[dict] = []
    for question_id, question in questions.items():
        question_dir = root / "questions" / question["split"]
        write_json(
            question_dir / f"{question_id}.json",
            {
                "id": question_id,
                "split": question["split"],
                "type": question["question_snapshot"]["type"],
                "question": question["question_snapshot"]["question"],
                "standalone_query": question["question_snapshot"]["question"],
                "facets": question["question_snapshot"]["facets"],
                "version": question["question_version"],
            },
        )
        for chunk_id, pair in question["pairs"].items():
            chunk_records.append(
                {
                    "chunk_id": chunk_id,
                    "paper_id": pair["paper_id"],
                    "title": pair["title"],
                    "section": pair["section"],
                    "section_heading_line": pair["section_heading_line"],
                    "line_start": pair["line_start"],
                    "line_end": pair["line_end"],
                    "char_start": pair["char_start"],
                    "char_end": pair["char_end"],
                    "text": pair["text"],
                    "text_sha256": pair["text_sha256"],
                }
            )
    chunks_path = root / "chunks.jsonl"
    chunks_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False) + "\n" for item in chunk_records
        ),
        encoding="utf-8",
        newline="\n",
    )

    annotation_payload = annotations or {
        "schema_version": 1,
        "annotation_version": 2,
        "pool_version": pool_version,
        "questions": {
            question_id: {
                "reviewed_pool": {
                    chunk_id: [] for chunk_id in question["pairs"]
                },
                "reviewed_provenance": {
                    chunk_id: {
                        "final": {
                            "facets": [],
                            "source": "ai_agent_screen_accepted_empty",
                            "rationale": "保留高置信 AI 初筛，未纳入本次逐项复核范围",
                        }
                    }
                    for chunk_id in question["pairs"]
                },
            }
            for question_id, question in questions.items()
        },
    }
    write_json(root / "current_annotations.json", annotation_payload)
    if legacy_decisions is not None:
        write_json(
            root / "agent_review_decisions.json",
            {
                "schema_version": 1,
                "reviewer_id": "legacy-ai",
                "human_review_claimed": False,
                "reviewed_pairs": len(legacy_decisions),
                "decisions": legacy_decisions,
            },
        )
    return {
        "root": root,
        "pool_root": root,
        "question_root": root / "questions",
        "chunks_path": chunks_path,
        "annotations_path": root / "current_annotations.json",
        "legacy_decisions_path": root / "agent_review_decisions.json",
    }


def blind_item(view: dict, text_fragment: str) -> dict:
    for item in view["items"]:
        if text_fragment in item["text"]:
            return item
    raise AssertionError(f"盲审视图未找到文本片段：{text_fragment}")


def decision_from_blind(
    question_id: str,
    item: dict,
    *,
    status: str | None = None,
    facets: list[str] | None = None,
    quotes: list[dict] | None = None,
    rationale: str = "块内原句直接说明该要点。",
    **extra: object,
) -> dict:
    facets = list(facets or [])
    if status is None:
        status = "supported" if facets else "reviewed_no_support"
    payload = {
        "question_id": question_id,
        "review_item_id": item["review_item_id"],
        "status": status,
        "facets": facets,
        "quotes": quotes or [],
        "rationale": rationale,
        "reviewer_id": "ai-test",
        "model": "test-model",
        "prompt_version": RULE_VERSION,
    }
    payload.update(extra)
    return payload


def test_blind_view_hides_methods_ranks_scores_prior_labels_and_chunk_ids(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        evidence_item_id,
        export_blind_view,
        initialize_review,
    )

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {
                    "A": make_pair(
                        "A",
                        "alpha answer supports F1",
                        initial_facets=["F1"],
                    ),
                    "B": make_pair("B", "beta passage has no target evidence"),
                },
            )
        },
    )
    output = tmp_path / "review"
    summary = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
        reviewer_id="ai-test",
    )

    assert summary["total_pairs"] == 2
    assert summary["pending_pairs"] == 2
    assert summary["review_version"] == 1

    view = export_blind_view(output, "dev", question_id="DEV-001")
    assert len(view["items"]) == 2
    assert view["question"] == {
        "question_id": "DEV-001",
        "type": "mechanism",
        "question": "DEV-001 的问题是什么？",
        "facets": {"F1": "要点一", "F2": "要点二"},
        "version": 1,
    }
    keys = all_keys(view)
    banned_keys = {
        "chunk_id",
        "sources",
        "method",
        "protocol",
        "run_id",
        "run_dir",
        "rank",
        "score",
        "initial_facets",
        "initial_positive",
        "review_status",
        "final_facets",
        "legacy",
        "prior_labels",
        "standard_mapping",
    }
    assert not (keys & banned_keys)
    encoded = json.dumps(view, ensure_ascii=False)
    assert "bm25" not in encoded
    assert "run-hidden" not in encoded
    assert "9.99" not in encoded
    assert "alpha answer supports F1" in encoded
    assert all(item["review_item_id"].startswith("er-") for item in view["items"])
    assert evidence_item_id("DEV-001", "A") == evidence_item_id("DEV-001", "A")
    assert "A" not in evidence_item_id("DEV-001", "A").split("-")[-1]
    assert [item["review_item_id"] for item in view["items"]] == sorted(
        item["review_item_id"] for item in view["items"]
    )


def test_legacy_audit_rejects_screen_records_and_reuses_only_compliant_records(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        BLIND_HIDDEN_FIELDS,
        apply_reusable_legacy_reviews,
        audit_legacy_annotations,
        export_blind_view,
        initialize_review,
    )

    qid = "DEV-001"
    a_text = "alpha answer supports F1"
    b_text = "beta passage has no target evidence"
    c_text = "gamma answer supports F2"
    question = make_question(
        qid,
        "dev",
        {
            "A": make_pair("A", a_text),
            "B": make_pair("B", b_text),
            "C": make_pair("C", c_text),
        },
    )
    annotations = {
        "schema_version": 1,
        "annotation_version": 2,
        "pool_version": "pool-v1",
        "questions": {
            qid: {
                "reviewed_pool": {"A": [], "B": [], "C": ["F2"]},
                "reviewed_provenance": {
                    "A": {
                        "final": {
                            "facets": [],
                            "source": "ai_agent_screen_accepted_empty",
                            "rationale": "保留高置信 AI 初筛，未纳入本次逐项复核范围",
                        }
                    },
                    "B": {
                        "final": {
                            "facets": [],
                            "source": "ai_agent_adjudicated_empty",
                            "rationale": "逐项复核语义灰区题块，只有文本直接支持要点时才保留支持。",
                        }
                    },
                    "C": {
                        "final": {
                            "facets": ["F2"],
                            "source": "ai_agent_adjudicated",
                            "rationale": "块内 gamma 句直接支持 F2。",
                        }
                    },
                },
            }
        },
    }
    legacy_decisions = [
        {
            "question_id": qid,
            "chunk_id": "B",
            "facets": [],
            "rationale": "逐项复核语义灰区题块，只有文本直接支持要点时才保留支持。",
        },
        {
            "question_id": qid,
            "chunk_id": "C",
            "facets": ["F2"],
            "rationale": "块内原句 gamma answer supports F2 直接支持 F2。",
            "rule_version": RULE_VERSION,
            "blind_review": {
                "visible_fields_only": True,
                "hidden_fields": list(BLIND_HIDDEN_FIELDS),
            },
            "quotes": [{"facet": "F2", "quote": "gamma answer supports F2"}],
            "text_sha256": text_sha256(c_text),
            "reviewer_id": "legacy-ai",
            "model": "legacy-model",
            "reviewed_at": "2026-12-22T00:00:00+00:00",
        },
    ]
    fixture = build_fixture(
        tmp_path,
        dev_questions={qid: question},
        annotations=annotations,
        legacy_decisions=legacy_decisions,
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )

    audit = audit_legacy_annotations(
        fixture["pool_root"], output_root=output, split="dev"
    )
    assert audit["summary"]["total_pairs"] == 3
    assert audit["summary"]["legacy_screen_accepted"] == 1
    assert audit["summary"]["legacy_adjudicated"] == 2
    assert audit["summary"]["reusable"] == 1
    assert audit["summary"]["new_review_required"] == 2
    by_chunk = {item["chunk_id"]: item for item in audit["items"]}
    assert by_chunk["A"]["reusable"] is False
    assert "screen_accepted_not_item_review" in by_chunk["A"]["failure_codes"]
    assert by_chunk["B"]["reusable"] is False
    assert "missing_rule_version" in by_chunk["B"]["failure_codes"]
    assert "missing_blind_attestation" in by_chunk["B"]["failure_codes"]
    assert "missing_quotes" in by_chunk["B"]["failure_codes"]
    assert "template_rationale" in by_chunk["B"]["failure_codes"]
    assert by_chunk["C"]["reusable"] is True
    assert by_chunk["C"]["failure_codes"] == []

    reused = apply_reusable_legacy_reviews(
        output, "dev", pool_root=fixture["pool_root"]
    )
    assert reused["reused"] == 1
    current = read_json(output / "splits" / "dev" / "current_review.json")
    pairs = current["questions"][qid]["pairs"]
    assert pairs["A"]["status"] == "pending"
    assert pairs["B"]["status"] == "pending"
    assert pairs["C"]["status"] == "supported"
    assert pairs["C"]["facets"] == ["F2"]
    assert pairs["C"]["review_source"] == "reused_legacy"

    pending_view = export_blind_view(output, "dev", pending_only=True)
    assert {item["text"] for item in pending_view["items"]} == {a_text, b_text}


def test_import_decisions_is_idempotent_checkpointed_and_validates_quotes(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    fixture = build_fixture(tmp_path)
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    view = export_blind_view(output, "dev", question_id="DEV-001")
    item_a = blind_item(view, "alpha answer")
    item_b = blind_item(view, "beta passage")
    item_c = blind_item(view, "gamma answer")
    decisions_ab = [
        decision_from_blind(
            "DEV-001",
            item_a,
            status="supported",
            facets=["F1"],
            quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
            rationale="块内 alpha 句直接说明支持 F1。",
        ),
        decision_from_blind(
            "DEV-001",
            item_b,
            status="reviewed_no_support",
            rationale="块内只提到 beta，没有回答题目要求的两项支持关系。",
        ),
    ]

    first = import_review_decisions(output, "dev", decisions_ab)
    assert first["processed"] == 2
    assert first["changed"] == 2
    assert first["counts"]["supported_pairs"] == 1
    assert first["counts"]["reviewed_no_support_pairs"] == 1
    assert first["counts"]["pending_pairs"] == 1
    version_after_first = first["review_version"]
    state_after_first = read_json(
        output / "splits" / "dev" / "review_state.json"
    )
    history_len = len(
        state_after_first["questions"]["DEV-001"]["pairs"]["A"]["history"]
    )

    repeated = import_review_decisions(output, "dev", decisions_ab)
    assert repeated["changed"] == 0
    assert repeated["unchanged"] == 2
    assert repeated["review_version"] == version_after_first
    state_after_repeat = read_json(
        output / "splits" / "dev" / "review_state.json"
    )
    assert (
        len(state_after_repeat["questions"]["DEV-001"]["pairs"]["A"]["history"])
        == history_len
    )

    duplicate_batch = import_review_decisions(
        output, "dev", [decisions_ab[0], deepcopy(decisions_ab[0])]
    )
    assert duplicate_batch["processed"] == 1
    assert duplicate_batch["duplicate_ignored"] == 1
    assert duplicate_batch["changed"] == 0

    resumed = import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                "DEV-001",
                item_c,
                status="supported",
                facets=["F2"],
                quotes=[{"facet": "F2", "quote": "gamma answer supports F2"}],
                rationale="块内 gamma 句直接支持 F2。",
            )
        ],
    )
    assert resumed["changed"] == 1
    assert resumed["counts"]["pending_pairs"] == 0
    assert resumed["counts"]["completed_review_pairs"] == 3
    assert resumed["counts"]["completed_review_coverage"] == 1.0

    with pytest.raises(ValueError, match="短引|引用"):
        import_review_decisions(
            output,
            "dev",
            [
                decision_from_blind(
                    "DEV-001",
                    item_a,
                    status="supported",
                    facets=["F1"],
                    quotes=[],
                )
            ],
        )
    with pytest.raises(ValueError, match="块内不可见"):
        import_review_decisions(
            output,
            "dev",
            [
                decision_from_blind(
                    "DEV-001",
                    item_a,
                    status="supported",
                    facets=["F1"],
                    quotes=[{"facet": "F1", "quote": "这句话不在块内"}],
                )
            ],
        )
    with pytest.raises(ValueError, match="未知要点"):
        import_review_decisions(
            output,
            "dev",
            [
                decision_from_blind(
                    "DEV-001",
                    item_a,
                    status="supported",
                    facets=["F9"],
                    quotes=[{"facet": "F9", "quote": "alpha answer"}],
                )
            ],
        )


def test_conflicting_update_requires_reread_adjudication_and_unresolved_is_kept(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    fixture = build_fixture(tmp_path)
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    view = export_blind_view(output, "dev", question_id="DEV-001")
    item_a = blind_item(view, "alpha answer")
    item_b = blind_item(view, "beta passage")
    item_c = blind_item(view, "gamma answer")
    initial = [
        decision_from_blind(
            "DEV-001",
            item_a,
            status="supported",
            facets=["F1"],
            quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
            rationale="先读原句后可支持 F1。",
        ),
        decision_from_blind(
            "DEV-001",
            item_b,
            status="unresolved",
            rationale="块内只出现 beta，无法确认与目标要点的关系，保留待判定。",
        ),
        decision_from_blind(
            "DEV-001",
            item_c,
            status="reviewed_no_support",
            rationale="块内只提 gamma，未回答题目要求。",
        ),
    ]
    summary = import_review_decisions(output, "dev", initial)
    assert summary["counts"]["unresolved_pairs"] == 1
    assert summary["counts"]["completed_review_pairs"] == 2
    assert summary["counts"]["pending_pairs"] == 0

    conflicting = decision_from_blind(
        "DEV-001",
        item_a,
        status="reviewed_no_support",
        rationale="再次核对后认为块内没有支持关系。",
    )
    with pytest.raises(ValueError, match="再读原文"):
        import_review_decisions(output, "dev", [conflicting])

    resolved = deepcopy(conflicting)
    resolved["adjudication"] = {
        "reread_original_text": True,
        "rationale": "重读 alpha 原句，确认其中并未出现题目所问关系，改判为空集。",
    }
    resolved["conflict"] = "legacy_and_previous_ai_disagree"
    result = import_review_decisions(output, "dev", [resolved])
    assert result["changed"] == 1
    assert result["counts"]["supported_pairs"] == 0
    assert result["counts"]["reviewed_no_support_pairs"] == 2
    assert result["counts"]["unresolved_pairs"] == 1
    assert result["counts"]["resolved_conflict_pairs"] == 1
    current = read_json(output / "splits" / "dev" / "current_review.json")
    pair_a = current["questions"]["DEV-001"]["pairs"]["A"]
    assert pair_a["adjudication"]["reread_original_text"] is True
    assert pair_a["conflict"] == "legacy_and_previous_ai_disagree"
    state = read_json(output / "splits" / "dev" / "review_state.json")
    history = state["questions"]["DEV-001"]["pairs"]["A"]["history"]
    assert any(event["event"] == "review_updated" for event in history)


def test_incremental_candidate_preserves_reviews_and_updates_denominator(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {
                    "A": make_pair("A", "alpha answer supports F1"),
                    "B": make_pair("B", "beta passage has no target evidence"),
                },
            )
        },
    )
    output = tmp_path / "review"
    first_init = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    view = export_blind_view(output, "dev")
    decisions = [
        decision_from_blind(
            "DEV-001",
            blind_item(view, "alpha answer"),
            status="supported",
            facets=["F1"],
            quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
        ),
        decision_from_blind(
            "DEV-001",
            blind_item(view, "beta passage"),
            status="reviewed_no_support",
            rationale="块内只提 beta，未回答问题。",
        ),
    ]
    reviewed = import_review_decisions(output, "dev", decisions)
    assert reviewed["counts"]["completed_review_pairs"] == 2
    assert reviewed["counts"]["completed_review_coverage"] == 1.0

    pool_path = fixture["pool_root"] / "pool" / "pool.json"
    pool = read_json(pool_path)
    pool["pool_version"] = "pool-v2"
    pool["questions"]["DEV-001"]["pairs"]["C"] = make_pair(
        "C", "gamma answer supports F2"
    )
    pool["questions"]["DEV-001"]["candidate_rows"] = 3
    pool["questions"]["DEV-001"]["deduplicated_candidates"] = 3
    write_json(pool_path, pool)
    annotations = read_json(fixture["annotations_path"])
    annotations["pool_version"] = "pool-v2"
    write_json(fixture["annotations_path"], annotations)
    chunks_path = fixture["chunks_path"]
    chunks_path.write_text(
        chunks_path.read_text(encoding="utf-8")
        + json.dumps(
            {
                "chunk_id": "C",
                "paper_id": "paper-a",
                "title": "paper-a title",
                "section": "1 Introduction",
                "section_heading_line": 1,
                "line_start": 10,
                "line_end": 12,
                "char_start": 0,
                "char_end": 25,
                "text": "gamma answer supports F2",
                "text_sha256": text_sha256("gamma answer supports F2"),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    synced = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    assert first_init["review_version"] < synced["review_version"]
    assert synced["total_pairs"] == 3
    assert synced["supported_pairs"] == 1
    assert synced["reviewed_no_support_pairs"] == 1
    assert synced["pending_pairs"] == 1
    assert synced["candidate_added_pairs"] == 1
    assert synced["stale_pairs"] == 0

    new_view = export_blind_view(output, "dev", pending_only=True)
    assert [entry["text"] for entry in new_view["items"]] == [
        "gamma answer supports F2"
    ]
    completed = import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                "DEV-001",
                new_view["items"][0],
                status="supported",
                facets=["F2"],
                quotes=[{"facet": "F2", "quote": "gamma answer supports F2"}],
            )
        ],
    )
    assert completed["counts"]["total_pairs"] == 3
    assert completed["counts"]["completed_review_pairs"] == 3
    assert completed["counts"]["pending_pairs"] == 0

    repeat_sync = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    assert repeat_sync["review_version"] == completed["review_version"]
    assert repeat_sync["state_changed"] is False
    assert repeat_sync["total_pairs"] == 3


def test_version_change_marks_stale_and_preserves_old_immutable_version(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
        load_review_version,
    )

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {"A": make_pair("A", "alpha version one")},
            )
        },
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    view = export_blind_view(output, "dev")
    reviewed = import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                "DEV-001",
                view["items"][0],
                status="supported",
                facets=["F1"],
                quotes=[{"facet": "F1", "quote": "alpha version one"}],
                rationale="块内 alpha 句支持 F1。",
            )
        ],
    )
    old_version = reviewed["review_version"]
    old_snapshot = load_review_version(output, "dev", old_version)
    assert old_snapshot["questions"]["DEV-001"]["pairs"]["A"]["status"] == "supported"

    pool_path = fixture["pool_root"] / "pool" / "pool.json"
    pool = read_json(pool_path)
    pool["pool_version"] = "pool-v2"
    pool["questions"]["DEV-001"]["pairs"]["A"]["text"] = "alpha version two"
    pool["questions"]["DEV-001"]["pairs"]["A"]["text_sha256"] = text_sha256(
        "alpha version two"
    )
    write_json(pool_path, pool)
    annotations = read_json(fixture["annotations_path"])
    annotations["pool_version"] = "pool-v2"
    write_json(fixture["annotations_path"], annotations)
    chunks_path = fixture["chunks_path"]
    chunk_payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunk_payload["text"] = "alpha version two"
    chunk_payload["text_sha256"] = text_sha256("alpha version two")
    chunks_path.write_text(
        json.dumps(chunk_payload, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    stale = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    assert stale["stale_pairs"] == 1
    assert stale["supported_pairs"] == 0
    assert stale["pending_pairs"] == 0
    assert stale["review_version"] > old_version
    assert (
        load_review_version(output, "dev", old_version)
        == old_snapshot
    )
    current = read_json(output / "splits" / "dev" / "current_review.json")
    pair = current["questions"]["DEV-001"]["pairs"]["A"]
    assert pair["status"] == "stale"
    assert pair["stale_reason"]["code"] == "text_or_source_changed"
    assert pair["last_review"]["facets"] == ["F1"]

    pending_view = export_blind_view(output, "dev", pending_only=True)
    assert len(pending_view["items"]) == 1
    new_review = import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                "DEV-001",
                pending_view["items"][0],
                status="supported",
                facets=["F1"],
                quotes=[{"facet": "F1", "quote": "alpha version two"}],
                rationale="新块正文 alpha version two 仍支持 F1。",
            )
        ],
    )
    assert new_review["counts"]["stale_pairs"] == 0
    assert new_review["counts"]["supported_pairs"] == 1

    pool = read_json(pool_path)
    pool["questions"]["DEV-001"]["pairs"]["A"]["text"] = "尚未换版本号的正文"
    pool["questions"]["DEV-001"]["pairs"]["A"]["text_sha256"] = text_sha256(
        "尚未换版本号的正文"
    )
    write_json(pool_path, pool)
    chunk_payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunk_payload["text"] = "尚未换版本号的正文"
    chunk_payload["text_sha256"] = text_sha256("尚未换版本号的正文")
    chunks_path.write_text(
        json.dumps(chunk_payload, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="未更新 pool_version|未改变.*版本"):
        initialize_review(
            fixture["pool_root"],
            output,
            split="dev",
            question_root=fixture["question_root"],
            chunks=fixture["chunks_path"],
        )


def test_dev_and_val_splits_have_independent_state_counts_and_views(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {"A": make_pair("A", "dev alpha answer")},
            )
        },
        val_questions={
            "VAL-001": make_question(
                "VAL-001",
                "val",
                {"V": make_pair("V", "val beta answer")},
            )
        },
    )
    output = tmp_path / "review"
    dev_init = initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    val_init = initialize_review(
        fixture["pool_root"],
        output,
        split="val",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    assert dev_init["total_pairs"] == 1
    assert val_init["total_pairs"] == 1
    assert (output / "splits" / "dev" / "review_state.json").is_file()
    assert (output / "splits" / "val" / "review_state.json").is_file()

    dev_view = export_blind_view(output, "dev")
    val_view = export_blind_view(output, "val")
    assert "DEV-001" in json.dumps(dev_view, ensure_ascii=False)
    assert "VAL-001" not in json.dumps(dev_view, ensure_ascii=False)
    assert "VAL-001" in json.dumps(val_view, ensure_ascii=False)
    assert "DEV-001" not in json.dumps(val_view, ensure_ascii=False)

    import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                "DEV-001",
                dev_view["items"][0],
                status="supported",
                facets=["F1"],
                quotes=[{"facet": "F1", "quote": "dev alpha answer"}],
            )
        ],
    )
    val_current = read_json(output / "splits" / "val" / "current_review.json")
    dev_current = read_json(output / "splits" / "dev" / "current_review.json")
    assert val_current["counts"]["pending_pairs"] == 1
    assert val_current["counts"]["supported_pairs"] == 0
    assert dev_current["counts"]["supported_pairs"] == 1
    manifest = read_json(output / "manifest.json")
    assert set(manifest["splits"]) == {"dev", "val"}


def test_equivalent_proposals_are_versioned_sidecars_and_compare_confirmed_cases(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        add_equivalent_evidence_proposals,
        audit_legacy_annotations,
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    qid = "DEV-001"
    question = make_question(
        qid,
        "dev",
        {
            "A": make_pair("A", "alpha answer supports F1"),
            "B": make_pair("B", "beta answer supports F2"),
            "C": make_pair("C", "gamma passage is unrelated"),
        },
    )
    fixture = build_fixture(tmp_path, dev_questions={qid: question})
    original_annotation_bytes = fixture["annotations_path"].read_bytes()
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    audit_legacy_annotations(
        fixture["pool_root"], output_root=output, split="dev"
    )
    view = export_blind_view(output, "dev")
    import_review_decisions(
        output,
        "dev",
        [
            decision_from_blind(
                qid,
                blind_item(view, "alpha answer"),
                status="supported",
                facets=["F1"],
                quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
            ),
            decision_from_blind(
                qid,
                blind_item(view, "beta answer"),
                status="supported",
                facets=["F2"],
                quotes=[{"facet": "F2", "quote": "beta answer supports F2"}],
            ),
            decision_from_blind(
                qid,
                blind_item(view, "gamma passage"),
                status="reviewed_no_support",
                rationale="块内 gamma 与目标要点无关。",
            ),
        ],
    )
    proposals = [
        {
            "question_id": qid,
            "chunk_id": "A",
            "proposed_facets": ["F1"],
            "quote": "alpha answer supports F1",
            "rationale": "原句直接说明 alpha 支持 F1，属新发现等价证据。",
        },
        {
            "question_id": qid,
            "chunk_id": "B",
            "proposed_facets": ["F2"],
            "quote": "beta answer supports F2",
            "rationale": "原句直接说明 beta 支持 F2，与已确认判例一致。",
        },
    ]
    confirmed_cases = [
        {
            "question_id": qid,
            "chunk_id": "B",
            "confirmed_facets": ["F2"],
            "source": "T15 已确认判例",
        },
        {
            "question_id": qid,
            "chunk_id": "C",
            "confirmed_facets": ["F1"],
            "source": "测试用差异判例",
        },
    ]
    first = add_equivalent_evidence_proposals(
        output,
        "dev",
        proposals,
        reviewer_id="ai-test",
        confirmed_cases=confirmed_cases,
    )
    assert first["version"] == 1
    assert first["changed"] == 2
    sidecar = read_json(
        output / "splits" / "dev" / "equivalent_evidence_proposals.json"
    )
    assert sidecar["base_pool_version"] == "pool-v1"
    assert sidecar["base_annotation_version"] == 2
    assert sidecar["proposals"][0]["base_v2_facets"] == []
    assert sidecar["proposals"][0]["quote_sha256"] == text_sha256(
        "alpha answer supports F1"
    )
    assert sidecar["proposals"][0]["source_review_version"] >= 2
    differences = read_json(
        output / "splits" / "dev" / "confirmed_case_differences.json"
    )
    assert differences["summary"]["confirmed_cases"] == 2
    assert differences["summary"]["matches"] == 1
    assert differences["summary"]["differences"] == 1
    by_chunk = {item["chunk_id"]: item for item in differences["confirmed_cases"]}
    assert by_chunk["B"]["same"] is True
    assert by_chunk["B"]["proposal_status"] == "proposed_match"
    assert by_chunk["C"]["same"] is False
    assert by_chunk["C"]["difference"] == "t16_review_does_not_support"
    differences_path = output / "splits" / "dev" / "confirmed_case_differences.json"
    differences_bytes = differences_path.read_bytes()

    repeated = add_equivalent_evidence_proposals(
        output,
        "dev",
        proposals,
        reviewer_id="ai-test",
        confirmed_cases=confirmed_cases,
    )
    assert repeated["version"] == 1
    assert repeated["changed"] == 0
    assert differences_path.read_bytes() == differences_bytes
    repeated_differences = read_json(differences_path)
    assert all(
        item["proposal_version"] == 1
        for item in repeated_differences["extra_proposals"]
    )
    assert fixture["annotations_path"].read_bytes() == original_annotation_bytes

    updated = deepcopy(proposals)
    updated[0]["proposed_facets"] = ["F1", "F2"]
    updated[0]["rationale"] = "更新后的提案，补充 F2 判断。"
    second = add_equivalent_evidence_proposals(
        output, "dev", updated[:1], reviewer_id="ai-test"
    )
    assert second["version"] == 2
    assert (output / "splits" / "dev" / "proposal_versions" / "equivalence-v0001.json").is_file()
    assert (output / "splits" / "dev" / "proposal_versions" / "equivalence-v0002.json").is_file()
    assert fixture["annotations_path"].read_bytes() == original_annotation_bytes


def test_report_counts_reuse_new_review_changes_equivalent_cases_conflicts_and_unresolved(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        BLIND_HIDDEN_FIELDS,
        add_equivalent_evidence_proposals,
        apply_reusable_legacy_reviews,
        audit_legacy_annotations,
        export_blind_view,
        import_review_decisions,
        initialize_review,
        write_review_report,
    )

    qid = "DEV-001"
    texts = {
        "L": "legacy compliant answer supports F1",
        "P": "positive newly found answer supports F1",
        "N": "negative corrected passage mentions unrelated facts",
        "U": "unresolved passage may or may not help",
    }
    question = make_question(
        qid,
        "dev",
        {chunk_id: make_pair(chunk_id, text) for chunk_id, text in texts.items()},
    )
    annotations = {
        "schema_version": 1,
        "annotation_version": 2,
        "pool_version": "pool-v1",
        "questions": {
            qid: {
                "reviewed_pool": {
                    "L": ["F1"],
                    "P": [],
                    "N": ["F1"],
                    "U": [],
                },
                "reviewed_provenance": {
                    "L": {
                        "final": {
                            "facets": ["F1"],
                            "source": "ai_agent_adjudicated",
                            "rationale": "legacy 原句直接支持 F1。",
                        }
                    },
                    "P": {
                        "final": {
                            "facets": [],
                            "source": "ai_agent_screen_accepted_empty",
                            "rationale": "保留高置信 AI 初筛，未纳入本次逐项复核范围",
                        }
                    },
                    "N": {
                        "final": {
                            "facets": ["F1"],
                            "source": "ai_agent_adjudicated",
                            "rationale": "逐项复核语义灰区题块，只有文本直接支持要点时才保留支持。",
                        }
                    },
                    "U": {
                        "final": {
                            "facets": [],
                            "source": "ai_agent_screen_accepted_empty",
                            "rationale": "保留高置信 AI 初筛，未纳入本次逐项复核范围",
                        }
                    },
                },
            }
        },
    }
    legacy_decisions = [
        {
            "question_id": qid,
            "chunk_id": "L",
            "facets": ["F1"],
            "rationale": "legacy 原句 legacy compliant answer supports F1 直接支持 F1。",
            "rule_version": RULE_VERSION,
            "blind_review": {
                "visible_fields_only": True,
                "hidden_fields": list(BLIND_HIDDEN_FIELDS),
            },
            "quotes": [
                {"facet": "F1", "quote": "legacy compliant answer supports F1"}
            ],
            "text_sha256": text_sha256(texts["L"]),
            "reviewer_id": "legacy-ai",
            "model": "legacy-model",
        },
        {
            "question_id": qid,
            "chunk_id": "N",
            "facets": ["F1"],
            "rationale": "逐项复核语义灰区题块，只有文本直接支持要点时才保留支持。",
        },
    ]
    fixture = build_fixture(
        tmp_path,
        dev_questions={qid: question},
        annotations=annotations,
        legacy_decisions=legacy_decisions,
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    audit = audit_legacy_annotations(
        fixture["pool_root"], output_root=output, split="dev"
    )
    assert audit["summary"]["reusable"] == 1
    apply_reusable_legacy_reviews(
        output, "dev", pool_root=fixture["pool_root"]
    )
    view = export_blind_view(output, "dev", pending_only=True)
    by_text = {item["text"]: item for item in view["items"]}
    decisions = [
        decision_from_blind(
            qid,
            by_text[texts["P"]],
            status="supported",
            facets=["F1"],
            quotes=[
                {"facet": "F1", "quote": "positive newly found answer supports F1"}
            ],
            rationale="P 原句直接支持 F1，v2 空集应改判。",
            conflict={"type": "v2_disagreement", "legacy_facets": []},
            adjudication={
                "reread_original_text": True,
                "rationale": "重读 P 原句，确认直接支持 F1，改判为支持。",
            },
        ),
        decision_from_blind(
            qid,
            by_text[texts["N"]],
            status="reviewed_no_support",
            rationale="N 只提到无关事实，不包含支持 F1 的关系。",
            conflict={"type": "v2_disagreement", "legacy_facets": ["F1"]},
            adjudication={
                "reread_original_text": True,
                "rationale": "重读 N 全块，只出现无关事实，改判为空集。",
            },
        ),
        decision_from_blind(
            qid,
            by_text[texts["U"]],
            status="unresolved",
            rationale="U 的上下文不足以判断是否支持 F1，保留待判定。",
        ),
    ]
    imported = import_review_decisions(output, "dev", decisions)
    assert imported["counts"]["resolved_conflict_pairs"] == 2
    add_equivalent_evidence_proposals(
        output,
        "dev",
        [
            {
                "question_id": qid,
                "chunk_id": "P",
                "proposed_facets": ["F1"],
                "quote": "positive newly found answer supports F1",
                "rationale": "P 为 v2 未标注的新等价证据。",
            }
        ],
        reviewer_id="ai-test",
        confirmed_cases=[
            {
                "question_id": qid,
                "chunk_id": "P",
                "confirmed_facets": ["F1"],
                "source": "测试判例",
            }
        ],
    )
    report = write_review_report(output, "dev")
    summary = report["summary"]
    assert summary["total_pairs"] == 4
    assert summary["reused_legacy_pairs"] == 1
    assert summary["new_review_pairs"] == 3
    assert summary["supported_pairs"] == 2
    assert summary["reviewed_no_support_pairs"] == 1
    assert summary["unresolved_pairs"] == 1
    assert summary["pending_pairs"] == 0
    assert summary["changed_from_v2_pairs"] == 2
    assert summary["resolved_conflict_pairs"] == 2
    assert summary["equivalent_evidence_proposals"] == 1
    assert summary["confirmed_case_matches"] == 1
    assert summary["confirmed_case_differences"] == 0
    assert summary["actual_human_reviewed_pairs"] == 0
    assert report["human_review_claimed"] is False
    assert report["coverage"]["completed_review_pairs"] == 3
    assert report["coverage"]["completed_review_coverage"] == 0.75
    assert report["coverage"]["item_review_record_coverage"] == 1.0
    assert report["samples"]["changed"]
    assert report["samples"]["unresolved"]
    assert report["samples"]["equivalent_evidence_proposals"]
    assert (output / "splits" / "dev" / "report.json").is_file()
    markdown = (output / "splits" / "dev" / "report.md").read_text(
        encoding="utf-8"
    )
    assert "实际人工复核" in markdown
    assert "596" not in markdown
    assert "DEV-001" in markdown


def test_evidence_review_cli_runs_public_flow(tmp_path: Path) -> None:
    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {
                    "A": make_pair("A", "alpha answer supports F1"),
                    "B": make_pair("B", "beta passage has no target evidence"),
                },
            )
        },
    )
    output = tmp_path / "cli-review"

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "myagent", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    initialized = run_cli(
        "evidence-review",
        "init",
        "--pool-root",
        str(fixture["pool_root"]),
        "--question-root",
        str(fixture["question_root"]),
        "--chunks",
        str(fixture["chunks_path"]),
        "--output-root",
        str(output),
        "--split",
        "dev",
        "--reviewer-id",
        "cli-ai",
    )
    assert initialized.returncode == 0, initialized.stderr
    blind_path = tmp_path / "blind.json"
    viewed = run_cli(
        "evidence-review",
        "view",
        "--output-root",
        str(output),
        "--split",
        "dev",
        "--question",
        "DEV-001",
        "--output",
        str(blind_path),
    )
    assert viewed.returncode == 0, viewed.stderr
    view = read_json(blind_path)
    assert len(view["items"]) == 2
    assert "chunk_id" not in all_keys(view)

    decisions_path = tmp_path / "decisions.json"
    write_json(
        decisions_path,
        [
            decision_from_blind(
                "DEV-001",
                blind_item(view, "alpha answer"),
                status="supported",
                facets=["F1"],
                quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
            ),
            decision_from_blind(
                "DEV-001",
                blind_item(view, "beta passage"),
                status="reviewed_no_support",
                rationale="块内只有 beta，未回答问题。",
            ),
        ],
    )
    audited = run_cli(
        "evidence-review",
        "audit-legacy",
        "--pool-root",
        str(fixture["pool_root"]),
        "--output-root",
        str(output),
        "--split",
        "dev",
    )
    assert audited.returncode == 0, audited.stderr
    imported = run_cli(
        "evidence-review",
        "import",
        "--output-root",
        str(output),
        "--split",
        "dev",
        "--input",
        str(decisions_path),
        "--reviewer-id",
        "cli-ai",
        "--model",
        "cli-model",
    )
    assert imported.returncode == 0, imported.stderr

    proposals_path = tmp_path / "proposals.json"
    write_json(
        proposals_path,
        [
            {
                "question_id": "DEV-001",
                "chunk_id": "A",
                "proposed_facets": ["F1"],
                "quote": "alpha answer supports F1",
                "rationale": "CLI 测试用等价证据提案。",
            }
        ],
    )
    confirmed_path = tmp_path / "confirmed.json"
    write_json(
        confirmed_path,
        [
            {
                "question_id": "DEV-001",
                "chunk_id": "A",
                "confirmed_facets": ["F1"],
                "source": "CLI 测试判例",
            }
        ],
    )
    proposed = run_cli(
        "evidence-review",
        "propose",
        "--output-root",
        str(output),
        "--split",
        "dev",
        "--input",
        str(proposals_path),
        "--confirmed-cases",
        str(confirmed_path),
        "--reviewer-id",
        "cli-ai",
    )
    assert proposed.returncode == 0, proposed.stderr
    reported = run_cli(
        "evidence-review",
        "report",
        "--output-root",
        str(output),
        "--split",
        "dev",
    )
    assert reported.returncode == 0, reported.stderr
    report = read_json(output / "splits" / "dev" / "report.json")
    assert report["summary"]["completed_review_pairs"] == 2
    assert report["summary"]["new_review_pairs"] == 2
    assert report["summary"]["equivalent_evidence_proposals"] == 1
    assert report["summary"]["actual_human_reviewed_pairs"] == 0
    resumed = run_cli(
        "evidence-review",
        "resume",
        "--output-root",
        str(output),
        "--split",
        "dev",
    )
    assert resumed.returncode == 0, resumed.stderr
    assert "待审 0" in resumed.stdout


def test_blind_view_question_ids_filter_exports_disjoint_batches(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import export_blind_view, initialize_review

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {
                    "A": make_pair("A", "alpha answer supports F1"),
                    "B": make_pair("B", "beta passage has no target evidence"),
                },
            ),
            "DEV-002": make_question(
                "DEV-002",
                "dev",
                {
                    "C": make_pair("C", "gamma answer supports F2"),
                },
            ),
        },
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )

    first = export_blind_view(output, "dev", question_ids=["DEV-001"])
    second = export_blind_view(output, "dev", question_ids=["DEV-002"])
    assert [item["question_id"] for item in first["questions"]] == ["DEV-001"]
    assert [item["question_id"] for item in second["questions"]] == ["DEV-002"]
    assert len(first["items"]) == 2
    assert len(second["items"]) == 1
    first_ids = {item["review_item_id"] for item in first["items"]}
    second_ids = {item["review_item_id"] for item in second["items"]}
    assert not (first_ids & second_ids)
    assert set(first["by_question"]) == {"DEV-001"}
    assert set(second["by_question"]) == {"DEV-002"}
    with pytest.raises(ValueError):
        export_blind_view(output, "dev", question_ids=["DEV-999"])


def test_import_dry_run_validates_and_reports_without_writing_state(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
    )

    fixture = build_fixture(tmp_path)
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    state_path = output / "splits" / "dev" / "review_state.json"
    before = state_path.read_bytes()
    view = export_blind_view(output, "dev", question_id="DEV-001")
    item_a = blind_item(view, "alpha answer")
    decisions = [
        decision_from_blind(
            "DEV-001",
            item_a,
            status="supported",
            facets=["F1"],
            quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
            rationale="块内 alpha 句直接说明支持 F1。",
        )
    ]

    dry = import_review_decisions(output, "dev", decisions, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["changed"] == 1
    assert dry["counts"]["supported_pairs"] == 1
    assert dry["counts"]["pending_pairs"] == 2
    assert state_path.read_bytes() == before

    bad = [dict(decisions[0], quotes=[{"facet": "F1", "quote": "not in chunk"}])]
    with pytest.raises(ValueError):
        import_review_decisions(output, "dev", bad, dry_run=True)
    assert state_path.read_bytes() == before

    real = import_review_decisions(output, "dev", decisions)
    assert real["dry_run"] is False
    assert real["changed"] == 1
    assert state_path.read_bytes() != before


def test_export_blind_batches_splits_questions_and_writes_format_example(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import export_blind_batches, initialize_review

    fixture = build_fixture(
        tmp_path,
        dev_questions={
            "DEV-001": make_question(
                "DEV-001",
                "dev",
                {"A": make_pair("A", "alpha answer supports F1")},
            ),
            "DEV-002": make_question(
                "DEV-002",
                "dev",
                {
                    "B": make_pair("B", "beta passage has no evidence"),
                    "C": make_pair("C", "gamma answer supports F2"),
                },
            ),
        },
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    batches_dir = tmp_path / "batches"
    result = export_blind_batches(
        output, "dev", output_dir=batches_dir, batch_count=2
    )
    assert result["batch_count"] == 2
    assert result["question_count"] == 2
    assert result["item_count"] == 3
    first = read_json(batches_dir / "batch-1" / "batch.json")
    second = read_json(batches_dir / "batch-2" / "batch.json")
    assert first["question_ids"] == ["DEV-001"]
    assert second["question_ids"] == ["DEV-002"]
    assert first["by_question"]["DEV-001"]["items"][0]["text"] == (
        "alpha answer supports F1"
    )
    assert (batches_dir / "batch-1" / "questions" / "DEV-001.json").is_file()
    assert (batches_dir / "batch-2" / "questions" / "DEV-002.json").is_file()
    assert (batches_dir / "README.md").is_file()
    assert "禁止直接导入" in (batches_dir / "README.md").read_text(
        encoding="utf-8"
    )
    example = read_json(batches_dir / "decision-format-example.json")
    assert example[0]["review_item_id"].startswith("EXAMPLE-")
    assert {item["status"] for item in example} == {
        "supported",
        "reviewed_no_support",
    }
    assert not (all_keys(first) & {"chunk_id", "sources", "rank", "score"})
    with pytest.raises(ValueError):
        export_blind_batches(
            output, "dev", output_dir=batches_dir, batch_count=3
        )


def test_report_compares_formal_review_to_source_annotation_baseline(
    tmp_path: Path,
) -> None:
    from myagent.evidence_review import (
        export_blind_view,
        import_review_decisions,
        initialize_review,
        write_review_report,
    )

    fixture = build_fixture(
        tmp_path,
        annotations={
            "schema_version": 1,
            "annotation_version": 1,
            "pool_version": "pool-v1",
            "questions": {
                "DEV-001": {
                    "reviewed_pool": {"A": [], "B": [], "C": []},
                    "reviewed_provenance": {},
                    "pending": [],
                    "disputed": [],
                }
            },
        },
    )
    output = tmp_path / "review"
    initialize_review(
        fixture["pool_root"],
        output,
        split="dev",
        question_root=fixture["question_root"],
        chunks=fixture["chunks_path"],
    )
    view = export_blind_view(output, "dev")
    item = blind_item(view, "alpha answer")
    decision = decision_from_blind(
        "DEV-001",
        item,
        status="supported",
        facets=["F1"],
        quotes=[{"facet": "F1", "quote": "alpha answer supports F1"}],
        rationale="块内 alpha 句直接支持 F1。",
    )
    import_review_decisions(output, "dev", [decision])

    report = write_review_report(output, "dev")
    assert (
        report["source_versions"]["change_comparison_source"]
        == "source_annotation"
    )
    assert report["summary"]["changed_from_v2_pairs"] == 1
    assert report["changed_from_v2"][0]["v2_facets"] == []
    assert report["changed_from_v2"][0]["t16_facets"] == ["F1"]
    markdown = (
        output / "splits" / "dev" / "report.md"
    ).read_text(encoding="utf-8")
    assert "相对初始证据基线改判" in markdown
