import json
import subprocess
import sys
from pathlib import Path

import pytest


def write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class FakeRetriever:
    def __init__(
        self,
        answers: dict[str, object],
        *,
        method: str = "fake",
        fingerprint: dict[str, object] | None = None,
        on_call=None,
    ) -> None:
        self.method = method
        self.answers = answers
        self.fingerprint_value = fingerprint or {
            "index": "fake-index-v1",
            "config": "fake-config-v1",
        }
        self.on_call = on_call
        self.calls: list[tuple[str, int]] = []

    def fingerprint(self) -> dict[str, object]:
        return dict(self.fingerprint_value)

    def retrieve(self, query: str, limit: int) -> object:
        self.calls.append((query, limit))
        if self.on_call is not None:
            self.on_call(len(self.calls), query)
        value = self.answers.get(query, [])
        if isinstance(value, Exception):
            raise value
        return value


def dev_questions() -> list[dict[str, object]]:
    return [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "记忆机制是什么？",
            "english_keywords": "memory",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {"c-1": 2, "c-3": 0},
        },
        {
            "id": "Q-2",
            "split": "dev",
            "query": "反思标记是什么？",
            "keywords": ["reflection", "tokens"],
            "gold_chunk_ids": ["c-1"],
            "pool_grades": [
                {"chunk_id": "c-1", "grade": 2},
                {"chunk_id": "c-2", "grade": 1},
                {"chunk_id": "c-3", "grade": 0},
            ],
        },
        {
            "id": "Q-3",
            "split": "dev",
            "query": "没有匹配的问题",
            "keywords": "nohit",
            "ground_truth_chunk_ids": ["c-1"],
        },
        {
            "id": "Q-val",
            "split": "val",
            "query": "验证题",
            "keywords": "memory",
            "ground_truth_chunk_ids": ["c-1"],
        },
    ]


def run_in_process(
    tmp_path: Path,
    questions: list[dict[str, object]],
    retriever: FakeRetriever,
    *,
    groups: tuple[str, ...] = ("A", "B"),
    run_name: str = "run",
    limit: int | None = None,
    question_ids: list[str] | None = None,
) -> tuple[dict[str, object], Path]:
    from myagent.evaluation.retrieval import run_retrieval_evaluation

    questions_path = write_jsonl(tmp_path / "questions.jsonl", questions)
    run_dir = tmp_path / run_name
    summary = run_retrieval_evaluation(
        questions_path=questions_path,
        split="dev",
        run_dir=run_dir,
        methods=("fake",),
        groups=groups,
        retrievers={"fake": retriever},
        limit=limit,
        question_ids=question_ids,
    )
    return summary, run_dir


def pilot_questions() -> list[dict[str, object]]:
    return [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "题一",
            "english_keywords": "alpha",
            "ground_truth_chunk_ids": ["c-1"],
        },
        {
            "id": "Q-2",
            "split": "dev",
            "query": "题二",
            "english_keywords": "beta",
            "ground_truth_chunk_ids": ["c-2"],
        },
        {
            "id": "Q-3",
            "split": "dev",
            "query": "题三",
            "english_keywords": "gamma",
            "ground_truth_chunk_ids": ["c-3"],
        },
        {
            "id": "Q-4",
            "split": "dev",
            "query": "题四",
            "english_keywords": "delta",
            "ground_truth_chunk_ids": ["c-4"],
        },
        {
            "id": "Q-val",
            "split": "val",
            "query": "验证题不参与开发试跑",
            "english_keywords": "secret",
            "ground_truth_chunk_ids": ["c-9"],
        },
    ]


def pilot_answers() -> dict[str, object]:
    return {
        "题一": [{"chunk_id": "c-1", "score": 1.0}],
        "题一 alpha": [{"chunk_id": "c-1", "score": 2.0}],
        "题二": [{"chunk_id": "c-3", "score": 0.5}],
        "题二 beta": [{"chunk_id": "c-2", "score": 2.0}],
        "题三": [],
        "题三 gamma": [],
        "题四": [],
        "题四 delta": [],
    }


def test_pilot_limit_selects_subset_and_reports_remaining_dev_ids(
    tmp_path: Path,
) -> None:
    retriever = FakeRetriever(pilot_answers())
    summary, run_dir = run_in_process(
        tmp_path, pilot_questions(), retriever, limit=2
    )

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert [row["question_id"] for row in predictions] == [
        "Q-1",
        "Q-2",
        "Q-1",
        "Q-2",
    ]
    assert all(row["question_id"] != "Q-val" for row in predictions)
    assert len(retriever.calls) == 4

    selection = summary["selection"]
    assert selection == {
        "mode": "limit",
        "limit": 2,
        "requested_question_ids": None,
        "split_question_count": 4,
        "selected_question_count": 2,
        "selected_question_ids": ["Q-1", "Q-2"],
        "deferred_split_question_ids": ["Q-3", "Q-4"],
    }
    assert summary["planned_questions"] == 2
    assert summary["planned_question_ids"] == ["Q-1", "Q-2"]
    assert summary["completed_question_ids"] == ["Q-1", "Q-2"]
    assert summary["remaining_question_ids"] == []
    assert summary["methods"]["fake"]["groups"]["A"]["planned_denominator"] == 2
    assert summary["methods"]["fake"]["paired"]["gained_ids"] == ["Q-2"]

    manifest = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["selection"] == selection
    assert manifest["planned_question_ids"] == ["Q-1", "Q-2"]
    assert manifest["progress"] == {
        "selected_question_count": 2,
        "completed_question_count": 2,
        "completed_question_ids": ["Q-1", "Q-2"],
        "remaining_question_ids": [],
    }


def test_question_ids_subset_and_validation_never_selects_val(
    tmp_path: Path,
) -> None:
    retriever = FakeRetriever(pilot_answers())
    summary, run_dir = run_in_process(
        tmp_path,
        pilot_questions(),
        retriever,
        question_ids=["Q-2"],
        run_name="q2",
    )
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert [row["question_id"] for row in predictions] == ["Q-2", "Q-2"]
    selection = summary["selection"]
    assert selection["mode"] == "question_ids"
    assert selection["requested_question_ids"] == ["Q-2"]
    assert selection["selected_question_ids"] == ["Q-2"]
    assert selection["deferred_split_question_ids"] == ["Q-1", "Q-3", "Q-4"]
    assert summary["completed_question_ids"] == ["Q-2"]
    assert summary["remaining_question_ids"] == []

    with pytest.raises(ValueError, match="不在当前"):
        run_in_process(
            tmp_path,
            pilot_questions(),
            FakeRetriever({}),
            question_ids=["Q-val"],
            run_name="bad-val",
        )
    assert not (tmp_path / "bad-val" / "predictions.jsonl").exists()

    with pytest.raises(ValueError, match="重复"):
        run_in_process(
            tmp_path,
            pilot_questions(),
            FakeRetriever({}),
            question_ids=["Q-1", "Q-1"],
            run_name="bad-dup",
        )

    with pytest.raises(ValueError, match="不能同时"):
        run_in_process(
            tmp_path,
            pilot_questions(),
            FakeRetriever({}),
            limit=1,
            question_ids=["Q-1"],
            run_name="bad-both",
        )

    with pytest.raises(ValueError, match="limit"):
        run_in_process(
            tmp_path,
            pilot_questions(),
            FakeRetriever({}),
            limit=0,
            run_name="bad-limit",
        )


def test_subset_selection_shares_version_and_resumes_to_full_run(
    tmp_path: Path,
) -> None:
    pilot = FakeRetriever(pilot_answers())
    pilot_summary, run_dir = run_in_process(
        tmp_path, pilot_questions(), pilot, limit=2
    )

    resumed_retriever = FakeRetriever(pilot_answers())
    resumed_summary, resumed_dir = run_in_process(
        tmp_path,
        pilot_questions(),
        resumed_retriever,
        run_name=run_dir.name,
    )
    assert resumed_dir == run_dir

    full_version = resumed_summary["methods"]["fake"]["version"]
    assert pilot_summary["methods"]["fake"]["version"] == full_version
    assert len(resumed_retriever.calls) == 4
    assert len(read_jsonl(run_dir / "predictions.jsonl")) == 8
    assert resumed_summary["planned_questions"] == 4
    assert resumed_summary["completed_question_ids"] == [
        "Q-1",
        "Q-2",
        "Q-3",
        "Q-4",
    ]
    manifest = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["versions"]["fake"]["version"] == full_version
    assert manifest["resume"]["existing_records"] == 4
    assert manifest["resume"]["reused"] == 4
    assert manifest["resume"]["executed"] == 4

    explicit_retriever = FakeRetriever(pilot_answers())
    explicit_summary, _ = run_in_process(
        tmp_path,
        pilot_questions(),
        explicit_retriever,
        question_ids=["Q-2"],
        run_name="explicit-run",
    )
    assert explicit_summary["methods"]["fake"]["version"] == full_version


def test_interrupted_run_manifest_records_completed_and_remaining_ids(
    tmp_path: Path,
) -> None:
    questions = pilot_questions()[:2]

    def interrupt_on_fourth(call: int, _query: str) -> None:
        if call == 4:
            raise KeyboardInterrupt

    interrupted = FakeRetriever(pilot_answers(), on_call=interrupt_on_fourth)
    with pytest.raises(KeyboardInterrupt):
        run_in_process(tmp_path, questions, interrupted)

    manifest_path = tmp_path / "run" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["progress"] == {
        "selected_question_count": 2,
        "completed_question_count": 1,
        "completed_question_ids": ["Q-1"],
        "remaining_question_ids": ["Q-2"],
    }

    resumed = FakeRetriever(pilot_answers())
    summary, _ = run_in_process(tmp_path, questions, resumed)
    assert resumed.calls == [("题二 beta", 5)]
    assert summary["completed_question_ids"] == ["Q-1", "Q-2"]
    assert summary["remaining_question_ids"] == []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["resume"]["reused"] == 3
    assert manifest["resume"]["executed"] == 1


def test_cli_limit_pilot_reports_remaining_ids(tmp_path: Path) -> None:
    paths = _write_toy_bm25_corpus(tmp_path)
    chunk_by_paper = paths["chunk_by_paper"]
    questions = write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "Q-1",
                "split": "dev",
                "query": "记忆机制是什么？",
                "english_keywords": "memory",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
            },
            {
                "id": "Q-2",
                "split": "dev",
                "query": "反思标记是什么？",
                "english_keywords": "reflection tokens",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-c"]],
            },
            {
                "id": "Q-val",
                "split": "val",
                "query": "验证题",
                "english_keywords": "memory",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
            },
        ],
    )
    run_dir = tmp_path / "pilot"
    args = _eval_cli_args(questions, run_dir, paths) + ["--limit", "1"]
    result = subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "试跑范围：1/2" in result.stdout
    assert "本划分未覆盖题号：Q-2" in result.stdout
    assert "本次剩余题号：无" in result.stdout
    assert "Q-val" not in result.stdout
    summary = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["selection"]["selected_question_ids"] == ["Q-1"]
    assert summary["selection"]["deferred_split_question_ids"] == ["Q-2"]
    assert len(read_jsonl(run_dir / "predictions.jsonl")) == 2

    explicit_dir = tmp_path / "explicit"
    explicit_args = _eval_cli_args(
        questions, explicit_dir, paths
    ) + ["--question-ids", "Q-2"]
    explicit = subprocess.run(
        [sys.executable, "-m", "myagent", *explicit_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert explicit.returncode == 0, explicit.stderr
    explicit_summary = json.loads(
        (explicit_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert explicit_summary["selection"]["mode"] == "question_ids"
    assert explicit_summary["selection"]["selected_question_ids"] == ["Q-2"]
    assert len(read_jsonl(explicit_dir / "predictions.jsonl")) == 2


def test_evaluation_saves_predictions_then_scores_and_summarizes_pairs(
    tmp_path: Path,
) -> None:
    retriever = FakeRetriever(
        {
            "记忆机制是什么？ memory": [
                {"chunk_id": "c-1", "score": 2.5},
                {"chunk_id": "c-3", "score": 0.5},
            ],
            "反思标记是什么？ reflection tokens": [
                {"chunk_id": "c-2", "score": 1.5}
            ],
        }
    )
    summary, run_dir = run_in_process(tmp_path, dev_questions(), retriever)

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 6
    assert [row["question_id"] for row in predictions] == [
        "Q-1",
        "Q-2",
        "Q-3",
        "Q-1",
        "Q-2",
        "Q-3",
    ]
    assert [row["group"] for row in predictions] == ["A"] * 3 + ["B"] * 3
    for row in predictions:
        assert row["method"] == "fake"
        assert row["split"] == "dev"
        assert row["version"].startswith("fake-")
        assert row["error"] is None
        assert "hit_at_5" not in row
        assert "recall_at_5" not in row
        assert "ndcg_at_5" not in row
        assert "gold_chunk_ids" not in row

    by_key = {
        (row["group"], row["question_id"]): row for row in predictions
    }
    assert by_key[("A", "Q-1")]["query"] == "记忆机制是什么？"
    assert by_key[("A", "Q-1")]["status"] == "empty"
    assert by_key[("A", "Q-1")]["hits"] == []
    assert by_key[("B", "Q-1")]["query"] == "记忆机制是什么？ memory"
    assert by_key[("B", "Q-1")]["status"] == "ok"
    assert [hit["chunk_id"] for hit in by_key[("B", "Q-1")]["hits"]] == [
        "c-1",
        "c-3",
    ]
    assert [hit["rank"] for hit in by_key[("B", "Q-1")]["hits"]] == [1, 2]
    assert by_key[("B", "Q-1")]["hits"][0]["score"] == 2.5
    assert by_key[("B", "Q-3")]["status"] == "empty"
    assert not any(row["question_id"] == "Q-val" for row in predictions)

    scores = read_jsonl(run_dir / "scores.jsonl")
    assert len(scores) == 6
    scores_by_key = {
        (row["group"], row["question_id"]): row for row in scores
    }
    assert scores_by_key[("B", "Q-1")]["hit_at_5"] == 1.0
    assert scores_by_key[("B", "Q-1")]["recall_at_5"] == 1.0
    assert scores_by_key[("B", "Q-1")]["ndcg_at_5"] == 1.0
    assert scores_by_key[("A", "Q-1")]["hit_at_5"] == 0.0
    assert scores_by_key[("A", "Q-1")]["recall_at_5"] == 0.0
    assert scores_by_key[("A", "Q-1")]["ndcg_at_5"] == 0.0
    assert scores_by_key[("B", "Q-2")]["hit_at_5"] == 0.0
    assert scores_by_key[("B", "Q-2")]["recall_at_5"] == 0.5
    assert scores_by_key[("B", "Q-2")]["ndcg_at_5"] == pytest.approx(
        0.27541155237618664, rel=0, abs=1e-15
    )
    assert scores_by_key[("A", "Q-3")]["recall_at_5"] is None
    assert scores_by_key[("A", "Q-3")]["ndcg_at_5"] is None
    assert scores_by_key[("A", "Q-3")]["graded_metrics_available"] is False

    method_summary = summary["methods"]["fake"]
    group_a = method_summary["groups"]["A"]
    group_b = method_summary["groups"]["B"]
    assert group_a["planned_denominator"] == 3
    assert group_a["valid_denominator"] == 3
    assert group_a["error_count"] == 0
    assert group_a["empty_result_count"] == 3
    assert group_a["hit_count"] == 0
    assert group_a["hit_at_5_valid"] == 0.0
    assert group_a["hit_at_5_planned"] == 0.0
    assert group_a["graded"]["covered_planned"] == 2
    assert group_a["graded"]["covered_valid"] == 2
    assert group_a["graded"]["recall_at_5_valid"] == 0.0
    assert group_a["graded"]["ndcg_at_5_valid"] == 0.0

    assert group_b["planned_denominator"] == 3
    assert group_b["valid_denominator"] == 3
    assert group_b["empty_result_count"] == 1
    assert group_b["empty_result_ids"] == ["Q-3"]
    assert group_b["hit_count"] == 1
    assert group_b["hit_at_5_valid"] == pytest.approx(1 / 3)
    assert group_b["hit_at_5_planned"] == pytest.approx(1 / 3)
    assert group_b["graded"]["covered_planned"] == 2
    assert group_b["graded"]["covered_valid"] == 2
    assert group_b["graded"]["ungraded_planned_count"] == 1
    assert group_b["graded"]["empty_relevant_pool_count"] == 0
    assert group_b["graded"]["recall_at_5_valid"] == 0.75
    assert group_b["graded"]["ndcg_at_5_valid"] == pytest.approx(
        (1.0 + 0.27541155237618664) / 2, rel=0, abs=1e-15
    )

    paired = method_summary["paired"]
    assert paired["planned_denominator"] == 3
    assert paired["paired_valid_denominator"] == 3
    assert paired["gained_ids"] == ["Q-1"]
    assert paired["lost_ids"] == []
    assert paired["both_miss_ids"] == ["Q-2", "Q-3"]
    assert paired["incomparable_ids"] == []
    assert paired["hit_at_5_delta_valid_pp"] == pytest.approx(
        100 / 3, rel=0, abs=1e-12
    )
    assert paired["hit_at_5_delta_planned_pp"] == pytest.approx(
        100 / 3, rel=0, abs=1e-12
    )
    assert paired["graded"]["paired_valid_denominator"] == 2
    assert paired["graded"]["recall_at_5_delta"] == 0.75
    assert paired["graded"]["ndcg_at_5_delta"] == pytest.approx(
        (1.0 + 0.27541155237618664) / 2, rel=0, abs=1e-15
    )
    paired_questions = {row["question_id"]: row for row in paired["questions"]}
    assert paired_questions["Q-1"]["hit_delta"] == 1.0
    assert paired_questions["Q-2"]["hit_delta"] == 0.0
    assert paired_questions["Q-1"]["valid_pair"] is True

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "dev"
    assert manifest["planned_question_ids"] == ["Q-1", "Q-2", "Q-3"]
    assert manifest["versions"]["fake"]["version"] == group_b["version"]
    assert manifest["versions"]["fake"]["fingerprint"] == {
        "config": "fake-config-v1",
        "index": "fake-index-v1",
    }


def test_runtime_errors_are_separated_and_resume_does_not_recount(
    tmp_path: Path,
) -> None:
    questions = [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "题一",
            "english_keywords": "alpha",
            "ground_truth_chunk_ids": ["c-1"],
        },
        {
            "id": "Q-2",
            "split": "dev",
            "query": "题二",
            "english_keywords": "beta",
            "ground_truth_chunk_ids": ["c-1"],
        },
    ]
    retriever = FakeRetriever(
        {
            "题一 alpha": RuntimeError("检索器崩溃"),
            "题一": [{"chunk_id": "c-1", "score": 1.0}],
            "题二": [{"chunk_id": "c-1", "score": 2.0}],
            "题二 beta": [{"chunk_id": "c-1", "score": 3.0}],
        }
    )
    summary, run_dir = run_in_process(tmp_path, questions, retriever)

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 4
    error_record = next(
        row
        for row in predictions
        if row["group"] == "B" and row["question_id"] == "Q-1"
    )
    assert error_record["status"] == "error"
    assert error_record["hits"] == []
    assert error_record["error"] == {
        "type": "RuntimeError",
        "message": "检索器崩溃",
    }

    method_summary = summary["methods"]["fake"]
    group_b = method_summary["groups"]["B"]
    assert group_b["planned_denominator"] == 2
    assert group_b["valid_denominator"] == 1
    assert group_b["error_count"] == 1
    assert group_b["error_ids"] == ["Q-1"]
    assert group_b["errors"][0]["message"] == "检索器崩溃"
    assert group_b["hit_count"] == 1
    assert group_b["hit_at_5_valid"] == 1.0
    assert group_b["hit_at_5_planned"] == 0.5
    paired = method_summary["paired"]
    assert paired["paired_valid_denominator"] == 1
    assert paired["incomparable_ids"] == ["Q-1"]
    assert paired["incomparable"][0]["status_b"] == "error"

    scores = read_jsonl(run_dir / "scores.jsonl")
    error_score = next(
        row
        for row in scores
        if row["group"] == "B" and row["question_id"] == "Q-1"
    )
    assert error_score["valid"] is False
    assert error_score["hit_at_5"] is None
    assert error_score["error"]["type"] == "RuntimeError"

    calls_before = len(retriever.calls)
    summary_again, _ = run_in_process(tmp_path, questions, retriever, run_name="run")
    assert len(retriever.calls) == calls_before
    assert len(read_jsonl(run_dir / "predictions.jsonl")) == 4
    assert summary_again["methods"]["fake"]["groups"]["B"] == group_b
    assert summary_again["methods"]["fake"]["paired"] == paired


def test_interrupted_run_resumes_from_saved_predictions_and_compacts_duplicates(
    tmp_path: Path,
) -> None:
    questions = [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "题一",
            "english_keywords": "alpha",
            "ground_truth_chunk_ids": ["c-1"],
        },
        {
            "id": "Q-2",
            "split": "dev",
            "query": "题二",
            "english_keywords": "beta",
            "ground_truth_chunk_ids": ["c-1"],
        },
    ]
    answers = {
        "题一": [{"chunk_id": "c-1", "score": 1.0}],
        "题一 alpha": [],
        "题二": [],
        "题二 beta": [{"chunk_id": "c-1", "score": 2.0}],
    }

    def interrupt_on_third(_call: int, _query: str) -> None:
        if _call == 3:
            raise KeyboardInterrupt

    interrupted = FakeRetriever(answers, on_call=interrupt_on_third)
    with pytest.raises(KeyboardInterrupt):
        run_in_process(tmp_path, questions, interrupted)

    predictions_path = tmp_path / "run" / "predictions.jsonl"
    partial = read_jsonl(predictions_path)
    assert len(partial) == 2
    with predictions_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"version": "half-written')

    resumed = FakeRetriever(answers)
    summary, run_dir = run_in_process(tmp_path, questions, resumed)
    assert len(resumed.calls) == 2
    final_predictions = read_jsonl(predictions_path)
    assert len(final_predictions) == 4
    keys = [
        (row["version"], row["group"], row["question_id"])
        for row in final_predictions
    ]
    assert len(set(keys)) == 4
    assert summary["methods"]["fake"]["groups"]["A"]["valid_denominator"] == 2
    assert summary["methods"]["fake"]["groups"]["B"]["valid_denominator"] == 2

    with predictions_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(partial[0], ensure_ascii=False, sort_keys=True) + "\n"
        )
    assert len(read_jsonl(predictions_path)) == 5

    third = FakeRetriever(answers)
    summary_third, _ = run_in_process(tmp_path, questions, third)
    assert third.calls == []
    compacted = read_jsonl(predictions_path)
    assert len(compacted) == 4
    assert summary_third["methods"]["fake"]["groups"]["A"][
        "valid_denominator"
    ] == 2


def test_predictions_are_persisted_before_gold_answers_are_scored(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.retrieval import run_retrieval_evaluation

    questions = [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "题一",
            "english_keywords": "alpha",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {"c-1": 9},
        }
    ]
    questions_path = write_jsonl(tmp_path / "questions.jsonl", questions)
    run_dir = tmp_path / "run"
    retriever = FakeRetriever(
        {
            "题一": [{"chunk_id": "c-1", "score": 1.0}],
            "题一 alpha": [],
        }
    )

    with pytest.raises(ValueError, match="等级"):
        run_retrieval_evaluation(
            questions_path=questions_path,
            split="dev",
            run_dir=run_dir,
            methods=("fake",),
            groups=("A", "B"),
            retrievers={"fake": retriever},
        )

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 2
    assert {row["group"] for row in predictions} == {"A", "B"}
    assert not (run_dir / "scores.jsonl").exists()
    assert not (run_dir / "summary.json").exists()


def test_gold_changes_rescore_saved_predictions_without_reretrieval(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.retrieval import run_retrieval_evaluation

    questions_path = write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "Q-1",
                "split": "dev",
                "query": "题一",
                "english_keywords": "alpha",
                "ground_truth_chunk_ids": ["c-1"],
            }
        ],
    )
    retriever = FakeRetriever(
        {
            "题一": [{"chunk_id": "c-1", "score": 1.0}],
            "题一 alpha": [{"chunk_id": "c-1", "score": 2.0}],
        }
    )
    run_dir = tmp_path / "run"
    first = run_retrieval_evaluation(
        questions_path=questions_path,
        split="dev",
        run_dir=run_dir,
        methods=("fake",),
        groups=("A", "B"),
        retrievers={"fake": retriever},
    )
    assert first["methods"]["fake"]["groups"]["A"]["hit_count"] == 1
    calls_before = len(retriever.calls)
    prediction_bytes = (run_dir / "predictions.jsonl").read_bytes()

    write_jsonl(
        questions_path,
        [
            {
                "id": "Q-1",
                "split": "dev",
                "query": "题一",
                "english_keywords": "alpha",
                "ground_truth_chunk_ids": ["c-2"],
            }
        ],
    )
    second = run_retrieval_evaluation(
        questions_path=questions_path,
        split="dev",
        run_dir=run_dir,
        methods=("fake",),
        groups=("A", "B"),
        retrievers={"fake": retriever},
    )
    assert len(retriever.calls) == calls_before
    assert (run_dir / "predictions.jsonl").read_bytes() == prediction_bytes
    assert second["methods"]["fake"]["version"] == first["methods"]["fake"]["version"]
    assert second["methods"]["fake"]["groups"]["A"]["hit_count"] == 0
    assert second["methods"]["fake"]["groups"]["B"]["hit_count"] == 0


def test_degenerate_graded_pools_and_duplicate_predictions_are_reported(
    tmp_path: Path,
) -> None:
    questions = [
        {
            "id": "Q-1",
            "split": "dev",
            "query": "题一",
            "english_keywords": "alpha",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {"c-1": 2, "c-3": 0},
        },
        {
            "id": "Q-2",
            "split": "dev",
            "query": "题二",
            "english_keywords": "beta",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {},
        },
        {
            "id": "Q-3",
            "split": "dev",
            "query": "题三",
            "english_keywords": "gamma",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {"c-1": 0},
        },
        {
            "id": "Q-4",
            "split": "dev",
            "query": "题四",
            "english_keywords": "delta",
            "ground_truth_chunk_ids": ["c-1"],
            "graded_pool": {"c-1": 1},
            "pool_fully_graded": False,
        },
    ]
    retriever = FakeRetriever(
        {
            "题一": [
                {"chunk_id": "c-1", "score": 3.0},
                {"chunk_id": "c-1", "score": 2.0},
                {"chunk_id": "c-3", "score": 1.0},
            ],
            "题四": [],
        }
    )
    summary, run_dir = run_in_process(
        tmp_path, questions, retriever, groups=("A",)
    )
    scores = {
        row["question_id"]: row for row in read_jsonl(run_dir / "scores.jsonl")
    }
    assert scores["Q-1"]["duplicate_prediction_ids"] == ["c-1"]
    assert scores["Q-1"]["hit_at_5"] == 1.0
    assert scores["Q-1"]["recall_at_5"] == 1.0
    assert scores["Q-1"]["ndcg_at_5"] == 1.0
    assert scores["Q-2"]["graded_metrics_available"] is True
    assert scores["Q-2"]["empty_relevant_pool"] is True
    assert scores["Q-2"]["zero_ideal_dcg"] is True
    assert scores["Q-2"]["recall_at_5"] == 0.0
    assert scores["Q-2"]["ndcg_at_5"] == 0.0
    assert scores["Q-3"]["empty_relevant_pool"] is True
    assert scores["Q-3"]["zero_ideal_dcg"] is True
    assert scores["Q-4"]["graded_metrics_available"] is False
    assert scores["Q-4"]["recall_at_5"] is None
    assert scores["Q-4"]["ndcg_at_5"] is None

    group = summary["methods"]["fake"]["groups"]["A"]
    assert summary["methods"]["fake"]["paired"] is None
    assert group["graded"]["covered_planned"] == 3
    assert group["graded"]["covered_valid"] == 3
    assert group["graded"]["ungraded_planned_count"] == 1
    assert group["graded"]["empty_relevant_pool_count"] == 2
    assert group["graded"]["empty_relevant_pool_ids"] == ["Q-2", "Q-3"]
    assert group["graded"]["zero_ideal_dcg_ids"] == ["Q-2", "Q-3"]
    assert group["graded"]["recall_at_5_valid"] == pytest.approx(1 / 3)
    assert group["graded"]["ndcg_at_5_valid"] == pytest.approx(1 / 3)


def test_question_and_query_adapters_accept_aliases_and_derived_split(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.retrieval import (
        load_annotations,
        load_prediction_tasks,
    )

    questions_path = write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "Q-1",
                "paper_id": "toy-a",
                "query": "问题里的中文",
                "terms": ["memory", "buffer"],
                "gold_ids": ["c-1"],
                "pool_grades": [{"chunk_id": "c-1", "grade": 2}],
            },
            {
                "question_id": "Q-2",
                "ground_truth_chunk_ids": ["toy-b:0001:abc"],
                "query": "验证题",
                "keywords": "alpha",
                "graded_pool": {"toy-b:0001:abc": 1},
                "pool_fully_graded": False,
            },
        ],
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "seed": 20261117,
                "dev": ["toy-a"],
                "val": ["toy-b"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    queries_path = write_jsonl(
        tmp_path / "queries.jsonl",
        [
            {
                "id": "Q-1",
                "query_a": "冻结的中文问法",
                "english_keywords": "frozen terms",
            },
            {"id": "Q-2", "query_a": "验证题", "terms": "beta"},
        ],
    )

    dev_tasks = load_prediction_tasks(
        questions_path,
        split="dev",
        queries_path=queries_path,
        split_path=split_path,
    )
    assert len(dev_tasks) == 1
    assert dev_tasks[0].question_id == "Q-1"
    assert dev_tasks[0].paper_id == "toy-a"
    assert dev_tasks[0].query_a == "冻结的中文问法"
    assert dev_tasks[0].query_b == "冻结的中文问法 frozen terms"

    val_tasks = load_prediction_tasks(
        questions_path,
        split="val",
        queries_path=queries_path,
        split_path=split_path,
    )
    assert len(val_tasks) == 1
    assert val_tasks[0].question_id == "Q-2"
    assert val_tasks[0].paper_id == "toy-b"
    assert val_tasks[0].query_a == "验证题"
    assert val_tasks[0].query_b == "验证题 beta"

    annotations = load_annotations(questions_path, ["Q-1", "Q-2"])
    assert annotations["Q-1"].gold_chunk_ids == ("c-1",)
    assert annotations["Q-1"].graded_pool == {"c-1": 2}
    assert annotations["Q-2"].gold_chunk_ids == ("toy-b:0001:abc",)
    assert annotations["Q-2"].graded_pool is None
    assert annotations["Q-2"].pool_fully_graded is False


def test_t08_nested_queries_adapter_reads_frozen_ab_fields(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.retrieval import load_prediction_tasks

    questions_path = write_jsonl(
        tmp_path / "R.jsonl",
        [
            {
                "schema_version": 1,
                "id": "R-001",
                "paper_id": "agentbench",
                "split": "val",
                "query": "AgentBench 的核心贡献是什么？",
                "queries": {
                    "A_zh_original": "AgentBench 的核心贡献是什么？",
                    "B_zh_plus_en_keywords": (
                        "AgentBench 的核心贡献是什么？ "
                        "AgentBench core contribution"
                    ),
                    "english_keywords": "AgentBench core contribution",
                },
                "ground_truth_chunk_ids": ["agentbench:1-introduction:x"],
            }
        ],
    )
    tasks = load_prediction_tasks(
        questions_path, split="val", split_path=None
    )
    assert len(tasks) == 1
    assert tasks[0].query_a == "AgentBench 的核心贡献是什么？"
    assert tasks[0].query_b == (
        "AgentBench 的核心贡献是什么？ AgentBench core contribution"
    )

    queries_path = write_jsonl(
        tmp_path / "queries.jsonl",
        [{"id": "R-001", "keywords": "frozen override"}],
    )
    overridden = load_prediction_tasks(
        questions_path,
        split="val",
        queries_path=queries_path,
        split_path=None,
    )
    assert overridden[0].query_a == "AgentBench 的核心贡献是什么？"
    assert overridden[0].query_b == (
        "AgentBench 的核心贡献是什么？ frozen override"
    )


def _write_toy_bm25_corpus(tmp_path: Path) -> dict[str, object]:
    from myagent.retrieval.bm25 import build_bm25_index
    from myagent.corpus.chunk_store import build_chunk_store

    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    papers = {
        "toy-a": ("Doc A", "episodic memory memory\n"),
        "toy-b": ("Doc B", "episodic memory buffer\n"),
        "toy-c": ("Doc C", "reflection tokens\n"),
    }
    metadata_path.write_text(
        "\n".join(
            json.dumps({"paper_id": paper_id, "title": title}, ensure_ascii=False)
            for paper_id, (title, _) in papers.items()
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for paper_id, (_, text) in papers.items():
        (text_dir / f"{paper_id}.txt").write_text(
            text, encoding="utf-8", newline="\n"
        )
    chunk_config_path = tmp_path / "chunking.json"
    chunk_config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_1000_200",
                "method": "window",
                "window_size": 1000,
                "overlap": 200,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    chunks_manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=chunk_config_path,
        chunks_path=chunks_path,
        manifest_path=chunks_manifest_path,
    )
    config_path = tmp_path / "bm25.json"
    config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    manifest_path = tmp_path / "index" / "bm25_manifest.json"
    build_bm25_index(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
    )
    chunks = read_jsonl(chunks_path)
    chunk_by_paper = {row["paper_id"]: row["chunk_id"] for row in chunks}
    return {
        "chunks": chunks_path,
        "chunks_manifest": chunks_manifest_path,
        "chunk_config": chunk_config_path,
        "metadata": metadata_path,
        "text_dir": text_dir,
        "config": config_path,
        "index": index_path,
        "index_manifest": manifest_path,
        "chunk_by_paper": chunk_by_paper,
    }


def _eval_cli_args(questions: Path, run_dir: Path, paths: dict[str, object]) -> list[str]:
    return [
        "eval",
        "retrieval",
        "--split",
        "dev",
        "--methods",
        "bm25",
        "--groups",
        "A,B",
        "--questions",
        str(questions),
        "--run-dir",
        str(run_dir),
        "--config",
        str(paths["config"]),
        "--index",
        str(paths["index"]),
        "--index-manifest",
        str(paths["index_manifest"]),
        "--chunks",
        str(paths["chunks"]),
        "--chunks-manifest",
        str(paths["chunks_manifest"]),
        "--chunk-config",
        str(paths["chunk_config"]),
        "--metadata",
        str(paths["metadata"]),
        "--text-dir",
        str(paths["text_dir"]),
    ]


def test_cli_runs_toy_bm25_evaluation_and_resumes(tmp_path: Path) -> None:
    paths = _write_toy_bm25_corpus(tmp_path)
    chunk_by_paper = paths["chunk_by_paper"]
    questions = write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "Q-1",
                "split": "dev",
                "query": "记忆机制是什么？",
                "english_keywords": "memory",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
                "graded_pool": {
                    chunk_by_paper["toy-a"]: 2,
                    chunk_by_paper["toy-b"]: 1,
                    chunk_by_paper["toy-c"]: 0,
                },
            },
            {
                "id": "Q-2",
                "split": "dev",
                "query": "反思标记是什么？",
                "english_keywords": "reflection tokens",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-c"]],
                "graded_pool": {chunk_by_paper["toy-c"]: 1},
            },
            {
                "id": "Q-3",
                "split": "dev",
                "query": "完全无关的问题",
                "english_keywords": "zzz_no_match",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
            },
            {
                "id": "Q-val",
                "split": "val",
                "query": "验证题",
                "english_keywords": "memory",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
            },
        ],
    )
    run_dir = tmp_path / "run"
    args = _eval_cli_args(questions, run_dir, paths)
    result = subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "bm25" in result.stdout
    assert "A" in result.stdout and "B" in result.stdout
    assert "空结果" in result.stdout
    assert "异常" in result.stdout
    assert "配对" in result.stdout
    assert "好转" in result.stdout and "Q-1" in result.stdout
    assert "66.67" in result.stdout

    predictions = read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 6
    by_key = {(row["group"], row["question_id"]): row for row in predictions}
    assert by_key[("A", "Q-1")]["query"] == "记忆机制是什么？"
    assert by_key[("B", "Q-1")]["query"] == "记忆机制是什么？ memory"
    assert [hit["chunk_id"] for hit in by_key[("B", "Q-1")]["hits"]] == [
        chunk_by_paper["toy-a"],
        chunk_by_paper["toy-b"],
    ]
    assert by_key[("A", "Q-1")]["status"] == "empty"
    assert by_key[("B", "Q-3")]["status"] == "empty"
    assert by_key[("B", "Q-1")]["hits"][0]["score"] > 0

    scores = read_jsonl(run_dir / "scores.jsonl")
    score_by_key = {(row["group"], row["question_id"]): row for row in scores}
    assert score_by_key[("B", "Q-1")]["hit_at_5"] == 1.0
    assert score_by_key[("B", "Q-1")]["recall_at_5"] == 1.0
    assert score_by_key[("B", "Q-1")]["ndcg_at_5"] == 1.0
    assert score_by_key[("B", "Q-2")]["hit_at_5"] == 1.0

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    group_b = summary["methods"]["bm25"]["groups"]["B"]
    assert group_b["planned_denominator"] == 3
    assert group_b["valid_denominator"] == 3
    assert group_b["empty_result_count"] == 1
    assert group_b["hit_count"] == 2
    assert group_b["graded"]["covered_valid"] == 2
    assert group_b["graded"]["recall_at_5_valid"] == 1.0
    paired = summary["methods"]["bm25"]["paired"]
    assert paired["gained_ids"] == ["Q-1", "Q-2"]
    assert paired["both_miss_ids"] == ["Q-3"]

    prediction_bytes = (run_dir / "predictions.jsonl").read_bytes()
    summary_bytes = (run_dir / "summary.json").read_bytes()
    resumed = subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert (run_dir / "predictions.jsonl").read_bytes() == prediction_bytes
    assert (run_dir / "summary.json").read_bytes() == summary_bytes


def test_cli_reports_na_when_all_predictions_error(tmp_path: Path) -> None:
    paths = _write_toy_bm25_corpus(tmp_path)
    chunk_by_paper = paths["chunk_by_paper"]
    questions = write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {
                "id": "Q-1",
                "split": "dev",
                "query": "记忆机制是什么？",
                "english_keywords": "memory",
                "ground_truth_chunk_ids": [chunk_by_paper["toy-a"]],
            }
        ],
    )
    missing_index = tmp_path / "missing.sqlite"
    args = _eval_cli_args(questions, tmp_path / "run", paths)
    args[args.index("--index") + 1] = str(missing_index)
    result = subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "N/A" in result.stdout
    summary = json.loads(
        (tmp_path / "run" / "summary.json").read_text(encoding="utf-8")
    )
    group_a = summary["methods"]["bm25"]["groups"]["A"]
    assert group_a["valid_denominator"] == 0
    assert group_a["planned_denominator"] == 1
    assert group_a["error_count"] == 1
    assert group_a["hit_at_5_valid"] is None
    assert group_a["hit_at_5_planned"] == 0.0


def test_retrieval_toy_cli_reports_five_hand_calculated_cases(
    tmp_path: Path,
) -> None:
    output = tmp_path / "t10_toy_metrics.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "myagent",
            "eval",
            "retrieval-toy",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "首位命中" in result.stdout
    assert "第五位命中" in result.stdout
    assert "多段相关" in result.stdout
    assert "空结果" in result.stdout
    assert "重复 ID" in result.stdout
    assert "20.00%" in result.stdout

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["relevant_pool_size"] == 10
    assert report["ideal_dcg_at_5"] == pytest.approx(
        4.948459118879392, rel=0, abs=1e-15
    )
    cases = {case["name"]: case for case in report["cases"]}
    assert list(cases) == [
        "首位命中",
        "第五位命中",
        "多段相关",
        "空结果",
        "重复 ID",
    ]
    assert cases["多段相关"]["gold_ids"] == ["rel-1"]
    assert cases["多段相关"]["metrics"]["hit_at_5"] == 1.0
    assert cases["多段相关"]["metrics"]["recall_at_5"] == 0.2
    assert cases["多段相关"]["metrics"]["ndcg_at_5"] == pytest.approx(
        0.7337495705923308, rel=0, abs=1e-15
    )
    assert cases["空结果"]["metrics"]["hit_at_5"] == 0.0
    assert cases["空结果"]["metrics"]["empty_predictions"] is True
    assert cases["重复 ID"]["metrics"]["ndcg_at_5"] == pytest.approx(
        cases["首位命中"]["metrics"]["ndcg_at_5"], rel=0, abs=1e-15
    )
