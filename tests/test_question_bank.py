import json
import shutil
import subprocess
import sys

import pytest

from myagent.corpus import PROJECT_ROOT
from myagent.question_bank import (
    QuestionBankError,
    freeze_split,
    load_frozen_split,
    load_split_questions,
    validate_questions,
    validate_split,
)


def _question(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_current_bank_has_balanced_120_questions(bank_text_dir):
    dev = validate_split("dev", text_dir=bank_text_dir)
    val = validate_split("val", text_dir=bank_text_dir)

    assert dev["question_count"] == val["question_count"] == 60
    assert dev["type_counts"] == val["type_counts"] == {
        "cross_paper": 10,
        "experimental_result": 10,
        "fact_lookup": 10,
        "mechanism": 10,
        "multi_evidence": 10,
        "semantic_paraphrase": 10,
    }
    assert dev["hint_counts"]["implicit"] == val["hint_counts"]["implicit"] == 12
    assert dev["all_evidence_mapped"] is True
    assert val["all_evidence_mapped"] is True
    assert dev["all_coverage_cases_verified"] is True
    assert val["all_coverage_cases_verified"] is True
    assert set(dev["question_ids"]).isdisjoint(val["question_ids"])
    assert set(dev["paper_ids"]).isdisjoint(val["paper_ids"])


def test_dev_loader_reads_only_dev_directory(tmp_path):
    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    source = PROJECT_ROOT / "data/retrieval/dev/DEV-001.json"
    shutil.copyfile(source, dev_root / source.name)

    questions = load_split_questions("dev", question_root=tmp_path)

    assert [item["id"] for item in questions] == ["DEV-001"]
    with pytest.raises(QuestionBankError, match="划分"):
        load_split_questions("holdout", question_root=tmp_path)


def test_validation_rejects_cross_split_paper_and_bad_quote(bank_text_dir):
    source = PROJECT_ROOT / "data/retrieval/dev/DEV-001.json"
    question = _question(source)
    question["paper_ids"] = ["agentbench"]
    question["evidence"][0]["paper_id"] = "agentbench"

    with pytest.raises(QuestionBankError, match="划分"):
        validate_questions(
            "dev",
            [question],
            expected_count=None,
            expected_per_type=None,
            text_dir=bank_text_dir,
        )

    bad_quote = _question(source)
    bad_quote["evidence"][0]["quote"] = "这段文字不在论文原文中"
    with pytest.raises(QuestionBankError, match="摘录"):
        validate_questions(
            "dev",
            [bad_quote],
            expected_count=None,
            expected_per_type=None,
            text_dir=bank_text_dir,
        )


def test_validate_questions_validates_each_question_once(
    monkeypatch, bank_text_dir
):
    import myagent.question_bank as question_bank

    source = PROJECT_ROOT / "data/retrieval/dev/DEV-001.json"
    question = _question(source)
    calls = 0
    original = question_bank._validate_question

    def counting_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(question_bank, "_validate_question", counting_validate)

    result = validate_questions(
        "dev",
        [question],
        expected_count=None,
        expected_per_type=None,
        text_dir=bank_text_dir,
    )

    assert calls == 1
    assert result["all_evidence_mapped"] is True
    assert result["all_coverage_cases_verified"] is True


def test_freeze_is_immutable_and_round_trips(tmp_path, bank_text_dir):
    frozen_root = tmp_path / "frozen"
    first = freeze_split(
        "dev",
        version="test-v1",
        frozen_root=frozen_root,
        text_dir=bank_text_dir,
    )
    loaded = load_frozen_split("test-v1", "dev", frozen_root=frozen_root)
    original = load_split_questions("dev")

    assert first["question_count"] == 60
    assert [item["id"] for item in loaded] == [item["id"] for item in original]
    assert first["frozen_sha256"]

    snapshot = frozen_root / "test-v1" / "dev.jsonl"
    snapshot.write_text(
        snapshot.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(QuestionBankError, match="校验"):
        load_frozen_split("test-v1", "dev", frozen_root=frozen_root)


def test_question_cli_freeze_uses_custom_report_root(
    tmp_path, capsys, val_v2_text_dir
):
    from myagent.cli import main

    frozen_root = tmp_path / "frozen"
    report_root = tmp_path / "reports"
    code = main(
        [
            "questions",
            "freeze",
            "--split",
            "val",
            "--version",
            "cli-v2",
            "--question-root",
            str(PROJECT_ROOT / "data" / "retrieval" / "val-v2"),
            "--text-dir",
            str(val_v2_text_dir),
            "--frozen-root",
            str(frozen_root),
            "--report-root",
            str(report_root),
        ]
    )
    assert code == 0
    assert (frozen_root / "cli-v2" / "val.jsonl").is_file()
    assert (frozen_root / "cli-v2" / "val.manifest.json").is_file()
    assert (report_root / "val-quality.json").is_file()
    assert "已冻结 cli-v2/val" in capsys.readouterr().out


def test_question_cli_validates_split(bank_text_dir):
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "myagent",
            "questions",
            "validate",
            "--split",
            "val",
            "--text-dir",
            str(bank_text_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, result.stderr
    assert "VAL" in result.stdout
    assert "60" in result.stdout
