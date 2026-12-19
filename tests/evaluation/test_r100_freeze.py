import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from myagent.evaluation.datasets.r import (
    DEFAULT_R_CANDIDATE_PATH,
    DEFAULT_R_FROZEN_PATH,
    DEFAULT_R100_QUERIES_PATH,
    DEFAULT_R_FREEZE_REPORT_PATH,
    RValidationError,
    validate_r_dataset,
)
from myagent.evaluation.datasets.r.core import _PaperTextIndex


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
        newline="\n",
    )
    return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()


def validate_project_dataset(
    dataset_path: Path,
    *,
    report_path: Path | None = None,
    stage: str = "frozen",
) -> dict:
    return validate_r_dataset(
        dataset_path=dataset_path,
        report_path=report_path,
        stage=stage,
    )


def test_locator_handles_mixed_line_hyphens_and_legacy_fallback() -> None:
    raw_text = (
        "Abstract\n"
        "\n"
        "We conduct a compara-\n"
        "tive analysis of GPT-\n"
        "4’s behavior and SELF-\n"
        "RAG.\n"
    )
    index = _PaperTextIndex("toy", raw_text)
    quote = (
        "We conduct a comparative analysis of GPT-4’s behavior and SELF-RAG."
    )
    located = index.locate(quote)
    assert located["match_mode"] == "hyphen_repair"
    assert located["occurrences_in_source"] == 1
    assert located["positions"][0]["line_start"] == 3
    assert located["positions"][0]["line_end"] == 6

    legacy = index.locate("SELFRAG")
    assert legacy["match_mode"] == "hyphen_repair"
    assert legacy["occurrences_in_source"] == 1


def test_anytool_mixed_hyphen_quote_and_r024_revision_locate_in_project() -> None:
    simulation_dir = PROJECT_ROOT / "data" / "t09_simulation"
    draft = json.loads(
        (simulation_dir / "draft-anytool.json").read_text(encoding="utf-8")
    )
    raw_text = (
        PROJECT_ROOT
        / "reference"
        / "corpus"
        / "papers"
        / "text"
        / "anytool.txt"
    ).read_text(encoding="utf-8")
    located = _PaperTextIndex("anytool", raw_text).locate(
        draft["support_quote"]
    )
    assert located["match_mode"] == "hyphen_repair"
    assert located["occurrences_in_source"] == 1

    revisions = json.loads(
        (PROJECT_ROOT / "data" / "t09_reference_revisions.json").read_text(
            encoding="utf-8"
        )
    )
    r024 = next(
        item for item in revisions["revisions"] if item["id"] == "R-024"
    )
    quote = next(
        change["after"]
        for change in r024["changes"]
        if change["field"] == "support_quote"
    )
    assert "SELF-RAG" in quote
    selfrag_text = (
        PROJECT_ROOT
        / "reference"
        / "corpus"
        / "papers"
        / "text"
        / "selfrag.txt"
    ).read_text(encoding="utf-8")
    located_r024 = _PaperTextIndex("selfrag", selfrag_text).locate(quote)
    assert located_r024["match_mode"] == "hyphen_repair"
    assert located_r024["occurrences_in_source"] == 1


def test_freeze_r_dataset_builds_90_plus_10_with_provenance_and_revisions(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import freeze_r_dataset

    output_path = tmp_path / "R100.jsonl"
    queries_path = tmp_path / "t09_r100_queries.jsonl"
    report_path = tmp_path / "t09_r100_freeze_report.json"

    report = freeze_r_dataset(
        output_path=output_path,
        queries_path=queries_path,
        report_path=report_path,
    )

    assert report_path.is_file()
    assert queries_path.is_file()
    records = load_jsonl(output_path)
    assert len(records) == 100
    by_id = {record["id"]: record for record in records}
    assert len(by_id) == 100

    summary = report["summary"]
    assert summary["record_count"] == 100
    assert summary["reference_count"] == 90
    assert summary["handwritten_count"] == 10
    assert summary["split_record_counts"] == {"dev": 50, "val": 50}
    assert summary["dev_record_kind_counts"] == {
        "reference": 40,
        "handwritten": 10,
    }
    assert summary["val_record_kind_counts"] == {
        "reference": 50,
        "handwritten": 0,
    }
    assert summary["handwritten_origin_counts"] == {
        "learner": 1,
        "simulated_human_writer_agent": 9,
    }
    assert summary["human_reviewed_count"] == 2

    dropped = {
        "R-010",
        "R-015",
        "R-025",
        "R-035",
        "R-055",
        "R-060",
        "R-065",
        "R-069",
        "R-079",
        "R-100",
    }
    assert set(summary["dropped_reference_ids"]) == dropped
    assert dropped.isdisjoint(by_id)

    expected_handwritten = {
        "R-H01": ("selfrefine", "learner"),
        "R-H02": ("agentboard", "simulated_human_writer_agent"),
        "R-H03": ("anytool", "simulated_human_writer_agent"),
        "R-H04": ("osworld", "simulated_human_writer_agent"),
        "R-H05": ("promptbench", "simulated_human_writer_agent"),
        "R-H06": ("rap", "simulated_human_writer_agent"),
        "R-H07": ("reflexion", "simulated_human_writer_agent"),
        "R-H08": ("selfrag", "simulated_human_writer_agent"),
        "R-H09": ("swebench", "simulated_human_writer_agent"),
        "R-H10": ("webarena", "simulated_human_writer_agent"),
    }
    assert report["handwritten_id_map"] == {
        paper_id: record_id
        for record_id, (paper_id, _) in expected_handwritten.items()
    }
    for record_id, (paper_id, origin) in expected_handwritten.items():
        record = by_id[record_id]
        assert record["paper_id"] == paper_id
        assert record["split"] == "dev"
        assert record["source"]["record_kind"] == "handwritten"
        assert record["source"]["handwritten_origin"] == origin
        assert record["source"]["simulation"] is (
            origin == "simulated_human_writer_agent"
        )
        assert record["review"]["learner_handwritten"] is (
            origin == "learner"
        )
        if origin == "learner":
            assert record["review"]["human_reviewed"] is True
            assert record["review"]["reviewer"] == "learner"
            assert record["review"]["status"] == "learner_written_and_reviewed"
        else:
            assert record["review"]["human_reviewed"] is False
            assert (
                record["review"]["reviewer"]
                == "simulated_human_reviewer_agent"
            )
            assert record["review"]["simulation"] is True
            assert record["source"]["simulated_writer_agent"] == (
                "simulated_human_writer_agent"
            )
            assert record["source"]["simulated_reviewer_agent"] == (
                "simulated_human_reviewer_agent"
            )

    r_h01 = by_id["R-H01"]
    assert r_h01["queries"]["english_keywords"].startswith("Self-Refine")
    assert r_h01["queries"]["keywords_human_reviewed"] is False
    assert r_h01["queries"]["keywords_review_status"] == (
        "model_proposed_pending_learner_review"
    )
    assert any(
        revision["field"] == "queries.english_keywords"
        for revision in r_h01["revisions"]
    )

    r068 = by_id["R-068"]
    assert r068["query"] == "Self-Refine 中反馈质量对结果有什么影响？"
    assert r068["reference_answer"].startswith("具体、可操作的反馈很重要")
    assert r068["support_quote"].startswith("We find that the model tends")
    assert r068["review"]["human_reviewed"] is True
    assert r068["review"]["reviewer"] == "learner"
    assert r068["review"]["status"] == (
        "learner_reviewed_with_t09_edits_pending_learner_review"
    )
    assert "support_quote" in r068["review"]["post_review_edits"]
    assert any(
        revision["field"] == "support_quote"
        for revision in r068["revisions"]
    )

    # 歧义裁决：联合多块与单块选择均落到 ground_truth_chunk_ids 和裁决记录。
    r003 = by_id["R-003"]
    assert r003["mapping"]["overall_status"] == "cross_block"
    assert len(r003["ground_truth_chunk_ids"]) == 2
    assert r003["mapping"]["resolution"]["decision"] == "keep_joint"
    assert r003["mapping"]["resolution"]["resolved_ground_truth_chunk_ids"] == (
        r003["ground_truth_chunk_ids"]
    )

    r008 = by_id["R-008"]
    assert r008["mapping"]["overall_status"] == "cross_block"
    assert len(r008["ground_truth_chunk_ids"]) == 2
    assert r008["mapping"]["resolution"]["decision"] == "keep_joint"
    assert "abstract and high-level" in r008["support_quote"]

    r029 = by_id["R-029"]
    assert r029["ground_truth_chunk_ids"] == [
        "lats:unknown:l860-910:c34400-35400:d541c8ab100c"
    ]
    assert r029["mapping"]["resolution"]["decision"] == "keep_single"

    r046 = by_id["R-046"]
    assert r046["support_quote"].startswith("introduce SWE-agent:")
    assert r046["ground_truth_chunk_ids"] == [
        "sweagent:unknown:l24-40:c800-1800:6c1b125fdf22"
    ]
    assert r046["mapping"]["overall_status"] == "unique"
    assert r046["mapping"]["resolution"]["base_mapping_status"] == (
        "cross_block"
    )

    r080 = by_id["R-080"]
    assert "combine external tools" in r080["support_quote"]
    assert r080["ground_truth_chunk_ids"] == [
        "rap:unknown:l1291-1327:c39200-40200:b7d6605c3649"
    ]
    assert r080["mapping"]["overall_status"] == "unique"
    assert r080["mapping"]["resolution"]["base_mapping_status"] == "multiple"

    r024 = by_id["R-024"]
    assert "SELF-RAG" in r024["support_quote"]
    assert "Llama2-chat" in r024["reference_answer"]
    assert "Alpaca" in r024["reference_answer"]

    r097 = by_id["R-097"]
    assert "多少种" in r097["query"]
    assert "附录 B.4.2" in r097["reference_answer"]
    assert "6 prominent prompt engineering methods" in r097["support_quote"]

    # 关键词：冻结版全部 5～10 词，保留/修改/提议逐题记录。
    assert summary["keyword_summary"]["all_within_5_to_10"] is True
    assert summary["keyword_summary"]["applied_revise_count"] == 19
    assert summary["keyword_summary"]["applied_pass_count"] == 71
    assert summary["keyword_summary"]["r_h01_proposed_count"] == 1
    assert summary["keyword_summary"]["simulated_handwritten_pass_count"] == 9
    for record in records:
        queries = record["queries"]
        keywords = queries["english_keywords"]
        assert 5 <= len(keywords.split()) <= 10
        assert queries["B_zh_plus_en_keywords"] == (
            f"{queries['A_zh_original']} {keywords}"
        )
        review = queries["keywords_review"]
        assert review["after"] == keywords
        if review["decision"] == "pass":
            assert review["before"] == keywords
        elif review["decision"] == "revise":
            assert review["before"] != keywords
        else:
            assert review["decision"] == "proposed"
            assert not review["before"]

    # 报告保留 A/B 查询、输入/产物哈希和索引指纹。
    queries = load_jsonl(queries_path)
    assert len(queries) == 100
    assert {row["id"] for row in queries} == set(by_id)
    first_query = next(row for row in queries if row["id"] == "R-097")
    assert first_query["query_b"] == (
        f"{by_id['R-097']['query']} "
        f"{by_id['R-097']['queries']['english_keywords']}"
    )
    assert report["outputs"]["dataset"]["sha256"] == sha256_file(output_path)
    assert report["outputs"]["queries"]["sha256"] == sha256_file(
        queries_path
    )
    assert report["outputs"]["dataset"]["record_count"] == 100
    assert report["index_fingerprint"]["chunks"]["chunk_count"] == 2858
    assert report["index_fingerprint"]["chunks"]["sha256"] == (
        "98b783b58a2d8ab81e2efd260823c5e4cdd9b3a36c8d675580bb7befe80fc12c"
    )
    assert report["index_fingerprint"]["bm25"]["index_fingerprint_sha256"] == (
        "d08c654b7d23e475a4381aa374cea3999ff8faa73532269ebcecbb4bb586656c"
    )
    assert report["ambiguity_decisions_applied"]["keep"] == 4
    assert report["ambiguity_decisions_applied"]["drop"] == 3
    assert report["reference_revision_count"] == 9
    assert report["review_status_counts"] == {
        "learner_reviewed_with_t09_edits_pending_learner_review": 1,
        "learner_written_and_reviewed": 1,
        "simulated_human_reviewer_revision_applied_pending_learner_review": 8,
        "simulated_human_reviewer_approved_pending_learner_review": 11,
        "model_assisted_pending_human_review": 79,
    }


def test_frozen_r100_validation_and_t10_adapter(tmp_path: Path) -> None:
    from myagent.evaluation.retrieval import load_prediction_tasks

    assert DEFAULT_R_FROZEN_PATH.is_file()
    report_path = tmp_path / "frozen_validation.json"
    report = validate_r_dataset(
        dataset_path=DEFAULT_R_FROZEN_PATH,
        report_path=report_path,
        stage="frozen",
    )
    assert report["status"] == "passed"
    assert report["summary"]["stage"] == "frozen"
    assert report["summary"]["record_count"] == 100
    assert report["summary"]["record_kind_counts"] == {
        "reference": 90,
        "handwritten": 10,
    }
    assert report["summary"]["split_record_counts"] == {
        "dev": 50,
        "val": 50,
    }
    assert report["summary"]["multi_evidence_item_count"] == 3
    assert report["summary"]["multi_evidence_item_ids"] == [
        "R-003",
        "R-008",
        "R-086",
    ]
    assert report["summary"]["independent_evidence_item_count"] == 1
    assert report["summary"]["independent_evidence_item_ids"] == ["R-086"]
    assert report["summary"]["human_reviewed_count"] == 2
    assert report["summary"]["keywords_out_of_range_count"] == 0
    assert report["checks"]["frozen_composition"]["passed"] is True
    assert report["checks"]["keyword_range"]["passed"] is True
    assert report["checks"]["mapping_resolution"]["passed"] is True
    assert report["checks"]["review_honesty"]["passed"] is True
    assert "独立证据 1 道：R-086" in report["checks"][
        "multi_evidence_items"
    ]["detail"]
    assert "联合证据 2 道：R-003、R-008" in report["checks"][
        "multi_evidence_items"
    ]["detail"]
    assert report_path.is_file()

    # T08 候选数据仍可用候选模式校验。
    candidate_report = validate_r_dataset(
        dataset_path=DEFAULT_R_CANDIDATE_PATH,
        report_path=tmp_path / "candidate_validation.json",
        stage="candidate",
    )
    assert candidate_report["status"] == "passed"
    assert candidate_report["summary"]["stage"] == "candidate"
    assert candidate_report["summary"]["record_count"] == 100

    # T10 评测入口可以只读适配冻结 R100 的 A/B 查询。
    dev_tasks = load_prediction_tasks(
        DEFAULT_R_FROZEN_PATH, split="dev"
    )
    assert len(dev_tasks) == 50
    ids = {task.question_id for task in dev_tasks}
    assert "R-H01" in ids
    assert "R-H02" in ids
    assert all(task.query_a and task.query_b for task in dev_tasks)
    with_queries = load_prediction_tasks(
        DEFAULT_R_FROZEN_PATH,
        split="dev",
        queries_path=DEFAULT_R100_QUERIES_PATH,
    )
    assert len(with_queries) == 50
    assert all(task.query_a and task.query_b for task in with_queries)
    assert DEFAULT_R100_QUERIES_PATH.is_file()
    assert DEFAULT_R_FREEZE_REPORT_PATH.is_file()


def test_freeze_rejects_reference_reviews_covering_fewer_than_ten_dev_papers(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import freeze_r_dataset

    simulation_dir = tmp_path / "simulation"
    shutil.copytree(PROJECT_ROOT / "data" / "t09_simulation", simulation_dir)
    split = json.loads(
        (PROJECT_ROOT / "data" / "split.json").read_text(encoding="utf-8")
    )
    candidate_records = load_jsonl(DEFAULT_R_CANDIDATE_PATH)
    by_paper: dict[str, list[dict]] = {}
    for record in candidate_records:
        by_paper.setdefault(record["paper_id"], []).append(record)
    short_reviews = []
    for paper_id in split["dev"][:5]:
        for record in by_paper[paper_id][:2]:
            short_reviews.append(
                {
                    "paper_id": paper_id,
                    "r_id": record["id"],
                    "decision": "pass",
                    "notes": "测试用：只覆盖 5 篇开发论文各 2 题。",
                }
            )
    assert len(short_reviews) == 10
    review_path = simulation_dir / "reference-keyword-review.json"
    review_payload = json.loads(review_path.read_text(encoding="utf-8"))
    review_payload["per_paper_reviews"] = short_reviews
    review_path.write_text(
        json.dumps(review_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError, match="10 篇不同开发论文"):
        freeze_r_dataset(
            simulation_dir=simulation_dir,
            output_path=tmp_path / "R100.jsonl",
            queries_path=tmp_path / "queries.jsonl",
            report_path=tmp_path / "report.json",
        )
    assert not (tmp_path / "R100.jsonl").exists()


def test_freeze_adds_reproducible_independent_evidence_to_validation_question(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import freeze_r_dataset

    output_path = tmp_path / "R100.jsonl"
    report = freeze_r_dataset(
        output_path=output_path,
        queries_path=tmp_path / "queries.jsonl",
        report_path=tmp_path / "report.json",
    )
    records = {record["id"]: record for record in load_jsonl(output_path)}
    r086 = records["R-086"]
    if r086["split"] != "val":
        raise AssertionError("独立证据验收题应位于验证集，避免改变开发集成绩")

    expected_chunks = [
        "longmemeval:unknown:l1-24:c0-1000:4f953a4cb4c1",
        "longmemeval:1-introduction:l70-81:c4000-5000:8596f5ad7a10",
    ]
    assert r086["ground_truth_chunk_ids"] == expected_chunks
    assert len(r086["evidence"]) == 2
    assert [
        evidence["candidate_new_chunk_ids"]
        for evidence in r086["evidence"]
    ] == [[expected_chunks[0]], [expected_chunks[1]]]
    assert all(
        evidence["evidence_role"] == "independent_support"
        and evidence["mapping_status"] == "unique"
        for evidence in r086["evidence"]
    )
    added = r086["evidence"][1]
    assert added["old_chunk_id"] is None
    assert added["annotator"] == "simulated_human_reviewer_agent"
    assert added["simulation"] is True
    assert added["human_reviewed"] is False
    assert added["pending_learner_review"] is True
    assert added["source_artifact"].endswith(
        "independent-evidence-additions.json"
    )
    assert added["rationale"]

    assert r086["review"]["status"] == (
        "simulated_human_reviewer_approved_pending_learner_review"
    )
    assert r086["review"]["human_reviewed"] is False
    assert r086["review"]["reviewer"] == "simulated_human_reviewer_agent"
    assert r086["review"]["simulation"] is True
    assert "independent_evidence" in r086["review"]["pending_learner_review"]
    independent_review = r086["review"]["independent_evidence_review"]
    assert independent_review["reviewer"] == "simulated_human_reviewer_agent"
    assert independent_review["simulation"] is True
    assert independent_review["human_reviewed"] is False
    assert independent_review["pending_learner_review"] is True
    assert independent_review["added_evidence_chunk_ids"] == [
        expected_chunks[1]
    ]

    evidence_revisions = [
        revision
        for revision in r086["revisions"]
        if revision["field"] == "evidence"
    ]
    assert len(evidence_revisions) == 1
    revision = evidence_revisions[0]
    assert revision["action"] == "add_independent_evidence"
    assert revision["before"] == [expected_chunks[0]]
    assert revision["after"] == expected_chunks
    assert revision["simulation_basis"] is True
    assert revision["basis"]["role"] == "simulated_human_reviewer_agent"

    for joint_id in ("R-003", "R-008"):
        joint_record = records[joint_id]
        assert all(
            evidence.get("evidence_role") == "joint_required"
            for evidence in joint_record["evidence"]
        )

    assert report["summary"]["independent_evidence_ids"] == ["R-086"]
    assert report["summary"]["independent_evidence_addition_count"] == 1
    evidence_source = report["inputs"]["simulation"][
        "independent_evidence_additions"
    ]
    assert evidence_source["path"].endswith(
        "independent-evidence-additions.json"
    )
    assert evidence_source["sha256"] == sha256_file(
        PROJECT_ROOT
        / "data"
        / "t09_simulation"
        / "independent-evidence-additions.json"
    )


def test_frozen_validation_rejects_non_selectable_or_fake_human_independent_evidence(
    tmp_path: Path,
) -> None:
    records = load_jsonl(DEFAULT_R_FROZEN_PATH)
    target = next(record for record in records if record["id"] == "R-086")
    duplicate = json.loads(
        json.dumps(target["evidence"][0], ensure_ascii=False)
    )
    duplicate["evidence_index"] = 1
    duplicate["human_reviewed"] = True
    duplicate["pending_learner_review"] = False
    target["evidence"][1] = duplicate
    bad_path = write_jsonl(
        tmp_path / "R100_non_independent.jsonl", records
    )

    with pytest.raises(RValidationError) as caught:
        validate_project_dataset(
            bad_path,
            report_path=tmp_path / "non_independent_report.json",
            stage="frozen",
        )
    errors = caught.value.errors
    independent_errors = [
        error
        for error in errors
        if error["category"] == "multi_evidence_items"
    ]
    assert independent_errors
    assert any(
        "不同" in error["message"] or "重叠" in error["message"]
        for error in independent_errors
    )
    assert any(
        error["category"] == "review_honesty"
        and "human_reviewed" in error["path"]
        for error in errors
    )


def test_frozen_validation_rejects_bad_chunk_id_with_exact_location(
    tmp_path: Path,
) -> None:
    records = load_jsonl(DEFAULT_R_FROZEN_PATH)
    target_index = next(
        index for index, record in enumerate(records) if record["id"] == "R-002"
    )
    bad_chunk_id = "agentbench:9999:deadbeef0000"
    records[target_index]["ground_truth_chunk_ids"] = [bad_chunk_id]
    bad_path = write_jsonl(tmp_path / "R100_bad_id.jsonl", records)
    report_path = tmp_path / "bad_id_report.json"

    with pytest.raises(RValidationError) as caught:
        validate_project_dataset(
            bad_path, report_path=report_path, stage="frozen"
        )
    bad_errors = [
        error
        for error in caught.value.errors
        if error["path"] == "ground_truth_chunk_ids[0]"
    ]
    assert bad_errors
    assert bad_errors[0]["line"] == target_index + 1
    assert bad_errors[0]["id"] == "R-002"
    assert "不存在于当前块库" in bad_errors[0]["message"]
    assert bad_chunk_id in bad_errors[0]["message"]
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == (
        "failed"
    )

    result = run_cli(
        "validate",
        "R",
        "--stage",
        "frozen",
        "--dataset",
        str(bad_path),
        "--report",
        str(tmp_path / "cli_bad_id_report.json"),
    )
    assert result.returncode != 0
    output = result.stdout + result.stderr
    for fragment in (
        "第 " + str(target_index + 1) + " 行",
        "R-002",
        "ground_truth_chunk_ids[0]",
        bad_chunk_id,
    ):
        assert fragment in output


def test_frozen_validation_rejects_fake_human_claims_and_bad_keywords(
    tmp_path: Path,
) -> None:
    records = load_jsonl(DEFAULT_R_FROZEN_PATH)
    by_id = {record["id"]: record for record in records}
    simulated = by_id["R-H02"]
    simulated["review"]["human_reviewed"] = True
    simulated["review"]["reviewer"] = "learner"
    simulated["review"]["learner_handwritten"] = True
    simulated["queries"]["keywords_human_reviewed"] = True

    reference = by_id["R-059"]
    reference["review"]["human_reviewed"] = True

    r_h01 = by_id["R-H01"]
    r_h01["queries"]["english_keywords"] = "Self-Refine Math Reasoning"
    r_h01["queries"]["B_zh_plus_en_keywords"] = (
        f"{r_h01['query']} Self-Refine Math Reasoning"
    )
    r_h01["queries"]["keywords_review"]["after"] = (
        "Self-Refine Math Reasoning"
    )
    r_h01["queries"]["keywords_token_count"] = 3
    for revision in r_h01["revisions"]:
        if revision["field"] == "queries.english_keywords":
            revision["after"] = "Self-Refine Math Reasoning"

    bad_path = write_jsonl(tmp_path / "R100_fake_human.jsonl", records)
    with pytest.raises(RValidationError) as caught:
        validate_project_dataset(
            bad_path,
            report_path=tmp_path / "fake_human_report.json",
            stage="frozen",
        )
    errors = caught.value.errors
    honesty_errors = [
        error for error in errors if error["category"] == "review_honesty"
    ]
    assert honesty_errors
    honesty_text = "\n".join(error["message"] for error in honesty_errors)
    assert "冒充" in honesty_text or "虚假" in honesty_text
    assert any(
        error["id"] == "R-H02" and "human_reviewed" in error["path"]
        for error in honesty_errors
    )
    assert any(
        error["id"] == "R-059" and "human_reviewed" in error["path"]
        for error in honesty_errors
    )
    assert any(
        error["id"] == "R-H02"
        and error["path"] == "queries.keywords_human_reviewed"
        for error in errors
        if error["category"] == "review_honesty"
    )
    keyword_errors = [
        error for error in errors if error["category"] == "keyword_range"
    ]
    assert keyword_errors
    assert any(
        error["id"] == "R-H01" and "5～10" in error["message"]
        for error in keyword_errors
    )


def test_frozen_validation_rejects_duplicate_questions_bad_ids_and_quota(
    tmp_path: Path,
) -> None:
    records = load_jsonl(DEFAULT_R_FROZEN_PATH)
    by_id = {record["id"]: record for record in records}
    duplicate_source = by_id["R-001"]
    duplicate_target = next(
        record for record in records if record["id"] == "R-002"
    )
    duplicate_target["query"] = duplicate_source["query"]

    bad_id_target = by_id["R-H02"]
    bad_id_target["id"] = "BAD-ID"
    bad_id_target["source"]["source_id"] = "BAD-ID"

    removed = next(record for record in records if record["id"] == "R-H03")
    records.remove(removed)

    bad_path = write_jsonl(tmp_path / "R100_bad_structure.jsonl", records)
    with pytest.raises(RValidationError) as caught:
        validate_project_dataset(
            bad_path,
            report_path=tmp_path / "bad_structure_report.json",
            stage="frozen",
        )
    errors = caught.value.errors
    assert any(
        error["category"] == "normalized_duplicate_questions"
        and error["id"] == "R-002"
        for error in errors
    )
    assert any(
        error["category"] == "record_id_format"
        and error["id"] == "BAD-ID"
        for error in errors
    )
    quota_errors = [
        error for error in errors if error["category"] == "five_per_paper_quota"
    ]
    assert any(
        "anytool" in error["path"] and "4 题" in error["message"]
        for error in quota_errors
    )
    composition_errors = [
        error for error in errors if error["category"] == "frozen_composition"
    ]
    assert composition_errors


def test_freeze_rejects_simulation_claiming_real_human(tmp_path: Path) -> None:
    from myagent.evaluation.datasets.r import freeze_r_dataset

    simulation_dir = tmp_path / "simulation"
    shutil.copytree(PROJECT_ROOT / "data" / "t09_simulation", simulation_dir)
    draft_path = simulation_dir / "draft-anytool.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    draft["source_role"] = "learner"
    draft["simulation"] = False
    draft_path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError) as caught:
        freeze_r_dataset(
            simulation_dir=simulation_dir,
            output_path=tmp_path / "R100.jsonl",
            queries_path=tmp_path / "queries.jsonl",
            report_path=tmp_path / "report.json",
        )
    assert "模拟" in str(caught.value)
    assert "真实" in str(caught.value) or "learner" in str(caught.value)


def test_freeze_cli_is_reproducible_and_default_validate_uses_r100(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "R100.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    report_path = tmp_path / "freeze_report.json"
    result = run_cli(
        "freeze",
        "R",
        "--output",
        str(output_path),
        "--queries",
        str(queries_path),
        "--report",
        str(report_path),
    )
    assert result.returncode == 0, result.stderr
    assert "R100 冻结完成" in result.stdout
    assert output_path.read_text(encoding="utf-8") == (
        DEFAULT_R_FROZEN_PATH.read_text(encoding="utf-8")
    )
    assert queries_path.read_text(encoding="utf-8") == (
        DEFAULT_R100_QUERIES_PATH.read_text(encoding="utf-8")
    )
    regenerated_report = json.loads(report_path.read_text(encoding="utf-8"))
    committed_report = json.loads(
        DEFAULT_R_FREEZE_REPORT_PATH.read_text(encoding="utf-8")
    )
    for key in (
        "summary",
        "handwritten_id_map",
        "ambiguity_decisions_applied",
        "review_status_counts",
        "index_fingerprint",
    ):
        assert regenerated_report[key] == committed_report[key]

    default_validate = run_cli(
        "validate",
        "R",
        "--report",
        str(tmp_path / "default_validation.json"),
    )
    assert default_validate.returncode == 0, default_validate.stderr
    assert "R100 冻结题库校验通过：100 题" in default_validate.stdout
    assert "参考题 90 / 手写题 10" in default_validate.stdout
    assert "真实学习者 1 / 模拟人类写题代理 9" in default_validate.stdout
    assert "多证据题：3 道（R-003、R-008、R-086）" in default_validate.stdout
    assert "独立多证据：1 道（R-086）" in default_validate.stdout

    candidate_validate = run_cli(
        "validate",
        "R",
        "--stage",
        "candidate",
        "--dataset",
        str(DEFAULT_R_CANDIDATE_PATH),
        "--report",
        str(tmp_path / "candidate_validation.json"),
    )
    assert candidate_validate.returncode == 0, candidate_validate.stderr
    assert "R 题库校验通过：100 题" in candidate_validate.stdout
    assert "多证据题：0 道" in candidate_validate.stdout
