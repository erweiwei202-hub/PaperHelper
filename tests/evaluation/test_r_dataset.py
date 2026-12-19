import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from myagent.corpus.chunk_store import make_chunk_id
from myagent.corpus.chunking import clean_document


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        ),
        encoding="utf-8",
        newline="\n",
    )
    return path


def sha256_text_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def load_dataset(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_dataset(path: Path, records: list[dict]) -> Path:
    return write_jsonl(path, records)


def make_chunk_record(
    paper_id: str,
    title: str,
    document,
    index: int,
    char_start: int,
    char_end: int,
) -> dict:
    text = document.text[char_start:char_end]
    line_numbers = [
        line_number
        for char, line_number in zip(
            text, document.provenance[char_start:char_end]
        )
        if not char.isspace()
    ]
    section = "Unknown"
    chunk_id = make_chunk_id(
        paper_id,
        section=section,
        line_start=min(line_numbers),
        line_end=max(line_numbers),
        char_start=char_start,
        char_end=char_end,
        text=text,
    )
    return {
        "chunk_id": chunk_id,
        "chunk_index": index,
        "paper_id": paper_id,
        "title": title,
        "section": section,
        "section_heading_line": None,
        "section_candidates": [section],
        "line_start": min(line_numbers),
        "line_end": max(line_numbers),
        "char_start": char_start,
        "char_end": char_end,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def write_chunk_files(
    root: Path,
    paper_texts: dict[str, str],
    chunks_by_paper: dict[str, list[dict]],
) -> tuple[Path, Path, Path, Path, Path]:
    metadata_path = write_jsonl(
        root / "papers_meta.jsonl",
        [
            {"paper_id": paper_id, "title": f"{paper_id} title"}
            for paper_id in sorted(paper_texts)
        ],
    )
    text_dir = root / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    for paper_id, raw_text in paper_texts.items():
        (text_dir / f"{paper_id}.txt").write_text(
            raw_text, encoding="utf-8", newline="\n"
        )
    chunks = [
        record
        for paper_id in sorted(chunks_by_paper)
        for record in chunks_by_paper[paper_id]
    ]
    chunks_path = write_jsonl(root / "corpus" / "chunks.jsonl", chunks)
    manifest_path = write_json(
        root / "corpus" / "manifest.json",
        {
            "schema_version": 1,
            "task": "D02 T06",
            "policy": {"policy_id": "toy_policy"},
            "corpus": {"fingerprint_sha256": "0" * 64},
            "store": {
                "chunks_sha256": sha256_text_file(chunks_path),
                "chunk_count": len(chunks),
            },
        },
    )
    return metadata_path, text_dir, chunks_path, manifest_path, (
        write_json(
            root / "split.json",
            {
                "schema_version": 1,
                "seed": 20261117,
                "dev": sorted(paper_texts),
                "val": [],
            },
        )
    )


def make_source_record(
    record_id: str,
    paper_id: str,
    query: str,
    quote: str,
    old_chunk_id: str,
) -> dict:
    return {
        "annotation_status": (
            "model_assisted_source_span_checked_pending_human_review"
        ),
        "ground_truth_chunk_ids": [old_chunk_id],
        "id": record_id,
        "provenance": "synthetic_grounded_in_real_corpus",
        "query": query,
        "reference_answer": f"{paper_id} 的参考答案。",
        "support_quote": quote,
        "synthetic": True,
    }


def test_map_r_dataset_preserves_fields_and_prepares_pending_paired_queries(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import map_r_dataset

    raw_text = (
        "Abstract\n"
        "\n"
        "Alpha exactquote beta gamma delta in the first paragraph.\n"
    )
    document = clean_document("toy", raw_text)
    quote = "Alpha exactquote beta gamma delta in the first paragraph."
    chunks = {
        "toy": [
            make_chunk_record(
                "toy",
                "toy title",
                document,
                0,
                0,
                len(document.text),
            )
        ]
    }
    (
        metadata_path,
        text_dir,
        chunks_path,
        manifest_path,
        split_path,
    ) = write_chunk_files(tmp_path, {"toy": raw_text}, chunks)
    old_chunk_id = "toy:0001:aaaaaaaaaaaa"
    old_chunks_path = write_jsonl(
        tmp_path / "old_chunks.jsonl",
        [{"chunk_id": old_chunk_id, "paper_id": "toy", "text": quote}],
    )
    source_path = write_jsonl(
        tmp_path / "R.jsonl",
        [
            make_source_record(
                "R-001",
                "toy",
                "Toy 的核心贡献是什么？",
                quote,
                old_chunk_id,
            )
        ],
    )
    keywords_path = write_json(
        tmp_path / "keywords.json",
        {
            "schema_version": 1,
            "status": "model_proposed_pending_learner_review",
            "human_reviewed": False,
            "proposals": {"R-001": "toy exactquote alpha beta gamma"},
        },
    )
    output_path = tmp_path / "out" / "R.jsonl"
    report_path = tmp_path / "out" / "mapping_report.json"

    report = map_r_dataset(
        source_path=source_path,
        old_chunks_path=old_chunks_path,
        chunks_path=chunks_path,
        chunks_manifest_path=manifest_path,
        split_path=split_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        keyword_proposals_path=keywords_path,
        output_path=output_path,
        report_path=report_path,
    )

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["id"] == "R-001"
    assert record["paper_id"] == "toy"
    assert record["split"] == "dev"
    assert record["source"]["source_id"] == "R-001"
    assert record["source"]["old_ground_truth_chunk_ids"] == [old_chunk_id]
    assert record["source"]["provenance"] == "synthetic_grounded_in_real_corpus"
    assert record["source"]["annotation_status"].endswith(
        "pending_human_review"
    )
    expected_new_id = chunks["toy"][0]["chunk_id"]
    assert record["ground_truth_chunk_ids"] == [expected_new_id]
    evidence = record["evidence"][0]
    assert evidence["old_chunk_id"] == old_chunk_id
    assert evidence["mapping_status"] == "unique"
    assert evidence["match_mode"] == "exact"
    assert evidence["candidate_new_chunk_ids"] == [expected_new_id]
    assert record["queries"]["A_zh_original"] == "Toy 的核心贡献是什么？"
    assert record["queries"]["english_keywords"] == (
        "toy exactquote alpha beta gamma"
    )
    assert record["queries"]["B_zh_plus_en_keywords"] == (
        "Toy 的核心贡献是什么？ toy exactquote alpha beta gamma"
    )
    assert record["queries"]["keywords_review_status"] == (
        "model_proposed_pending_learner_review"
    )
    assert record["queries"]["keywords_human_reviewed"] is False
    assert record["review"]["status"] == (
        "model_assisted_pending_human_review"
    )
    assert record["review"]["human_reviewed"] is False
    assert record["review"]["learner_handwritten"] is False
    assert record["mapping"]["revision"] == 1
    assert report["summary"]["mapping_statuses"] == {
        "unique": 1,
        "multiple": 0,
        "cross_block": 0,
        "unlocated": 0,
    }
    assert report["summary"]["quote_match_modes"] == {
        "exact": 1,
        "hyphen_repair": 0,
        "unlocated": 0,
    }
    assert report_path.is_file()


def test_map_r_dataset_classifies_hyphen_repair_multiple_cross_block_and_unlocated(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import map_r_dataset

    exact_quote = "Alpha exactquote beta gamma delta in the first paragraph."
    hyphen_quote = (
        "A split line has longformword omega delta in the second paragraph."
    )
    duplicate_quote = (
        "Duplicate quote region appears inside one paragraph only."
    )
    cross_quote = (
        "Cross boundary sentence starts before cut and ends after overlap gap."
    )
    unlocated_quote = "This quote never appears anywhere in the paper text."
    raw_text = (
        "Abstract\n"
        "\n"
        f"{exact_quote}\n"
        "\n"
        "A split line has long-\n"
        "formword omega delta in the second paragraph.\n"
        "\n"
        f"{duplicate_quote}\n"
        "\n"
        f"{cross_quote}\n"
        "\n"
        "Unrelated closing paragraph.\n"
    )
    document = clean_document("toy", raw_text)
    assert hyphen_quote in document.text

    chunks: list[dict] = []
    index = 0
    for paragraph in document.paragraphs:
        if paragraph.text == cross_quote:
            quote_start = document.text.index(cross_quote)
            quote_end = quote_start + len(cross_quote)
            chunks.append(
                make_chunk_record(
                    "toy",
                    "toy title",
                    document,
                    index,
                    paragraph.char_start,
                    quote_start + 10,
                )
            )
            index += 1
            chunks.append(
                make_chunk_record(
                    "toy",
                    "toy title",
                    document,
                    index,
                    quote_start + 5,
                    paragraph.char_end,
                )
            )
            index += 1
            continue
        chunks.append(
            make_chunk_record(
                "toy",
                "toy title",
                document,
                index,
                paragraph.char_start,
                paragraph.char_end,
            )
        )
        index += 1
        if paragraph.text == duplicate_quote:
            quote_start = document.text.index(duplicate_quote)
            quote_end = quote_start + len(duplicate_quote)
            chunks.append(
                make_chunk_record(
                    "toy",
                    "toy title",
                    document,
                    index,
                    quote_start - 2,
                    quote_end,
                )
            )
            index += 1

    (
        metadata_path,
        text_dir,
        chunks_path,
        manifest_path,
        split_path,
    ) = write_chunk_files(tmp_path, {"toy": raw_text}, {"toy": chunks})
    quotes = [
        exact_quote,
        hyphen_quote,
        duplicate_quote,
        cross_quote,
        unlocated_quote,
    ]
    old_records = []
    source_records = []
    keyword_proposals = {}
    for number, quote in enumerate(quotes, start=1):
        record_id = f"R-{number:03d}"
        old_chunk_id = f"toy:{number:04d}:aaaaaaaaaaaa"
        old_records.append(
            {"chunk_id": old_chunk_id, "paper_id": "toy", "text": quote}
        )
        source_records.append(
            make_source_record(
                record_id,
                "toy",
                f"Toy 问题 {number}？",
                quote,
                old_chunk_id,
            )
        )
        keyword_proposals[record_id] = f"toy keyword{number}"
    old_chunks_path = write_jsonl(
        tmp_path / "old_chunks.jsonl", old_records
    )
    source_path = write_jsonl(tmp_path / "R.jsonl", source_records)
    keywords_path = write_json(
        tmp_path / "keywords.json",
        {
            "schema_version": 1,
            "status": "model_proposed_pending_learner_review",
            "human_reviewed": False,
            "proposals": keyword_proposals,
        },
    )
    output_path = tmp_path / "out" / "R.jsonl"
    report_path = tmp_path / "out" / "mapping_report.json"

    report = map_r_dataset(
        source_path=source_path,
        old_chunks_path=old_chunks_path,
        chunks_path=chunks_path,
        chunks_manifest_path=manifest_path,
        split_path=split_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        keyword_proposals_path=keywords_path,
        output_path=output_path,
        report_path=report_path,
    )

    mapped = {
        record["id"]: record
        for record in (
            json.loads(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    assert mapped["R-001"]["evidence"][0]["mapping_status"] == "unique"
    assert mapped["R-001"]["evidence"][0]["match_mode"] == "exact"
    assert len(mapped["R-001"]["ground_truth_chunk_ids"]) == 1

    hyphen_evidence = mapped["R-002"]["evidence"][0]
    assert hyphen_evidence["mapping_status"] == "unique"
    assert hyphen_evidence["match_mode"] == "hyphen_repair"
    assert len(mapped["R-002"]["ground_truth_chunk_ids"]) == 1

    duplicate_evidence = mapped["R-003"]["evidence"][0]
    assert duplicate_evidence["mapping_status"] == "multiple"
    assert len(duplicate_evidence["candidate_new_chunk_ids"]) == 2
    assert mapped["R-003"]["ground_truth_chunk_ids"] == []
    assert mapped["R-003"]["mapping"]["overall_status"] == "multiple"

    cross_evidence = mapped["R-004"]["evidence"][0]
    assert cross_evidence["mapping_status"] == "cross_block"
    assert cross_evidence["candidate_new_chunk_ids"] == []
    assert len(cross_evidence["overlap_new_chunk_ids"]) == 2
    assert mapped["R-004"]["ground_truth_chunk_ids"] == []

    unlocated_evidence = mapped["R-005"]["evidence"][0]
    assert unlocated_evidence["mapping_status"] == "unlocated"
    assert unlocated_evidence["match_mode"] == "unlocated"
    assert mapped["R-005"]["ground_truth_chunk_ids"] == []

    assert report["summary"]["mapping_statuses"] == {
        "unique": 2,
        "multiple": 1,
        "cross_block": 1,
        "unlocated": 1,
    }
    assert report["summary"]["quote_match_modes"] == {
        "exact": 3,
        "hyphen_repair": 1,
        "unlocated": 1,
    }
    assert report["summary"]["standard_evidence_records"] == 2
    assert report["summary"]["multi_evidence_item_count"] == 0
    assert [item["id"] for item in report["ambiguous_items"]] == [
        "R-003",
        "R-004",
        "R-005",
    ]


def build_valid_r_workspace(root: Path) -> dict[str, Path]:
    from myagent.corpus import split_paper_ids
    from myagent.evaluation.datasets.r import map_r_dataset

    paper_ids = [f"paper{index:02d}" for index in range(20)]
    paper_texts: dict[str, str] = {}
    chunks_by_paper: dict[str, list[dict]] = {}
    quotes_by_paper: dict[str, list[str]] = {}
    for paper_id in paper_ids:
        quotes = [
            f"{paper_id} unique fact number {number} supports the answer."
            for number in range(1, 6)
        ]
        quotes_by_paper[paper_id] = quotes
        raw_text = (
            "Abstract\n\n" + "\n\n".join(quotes) + "\n"
        )
        document = clean_document(paper_id, raw_text)
        paper_texts[paper_id] = raw_text
        boundary = document.paragraphs[3].char_end
        chunks_by_paper[paper_id] = [
            make_chunk_record(
                paper_id,
                f"{paper_id} title",
                document,
                0,
                0,
                boundary,
            ),
            make_chunk_record(
                paper_id,
                f"{paper_id} title",
                document,
                1,
                boundary + 1,
                len(document.text),
            ),
        ]
    (
        metadata_path,
        text_dir,
        chunks_path,
        manifest_path,
        _,
    ) = write_chunk_files(root, paper_texts, chunks_by_paper)
    split = split_paper_ids(paper_ids)
    split_path = write_json(root / "split.json", split)
    paper_split = {paper_id: "dev" for paper_id in split["dev"]}
    paper_split.update({paper_id: "val" for paper_id in split["val"]})

    old_records = []
    source_records = []
    keyword_proposals = {}
    record_number = 0
    for paper_id in paper_ids:
        for number, quote in enumerate(quotes_by_paper[paper_id], start=1):
            record_number += 1
            record_id = f"R-{record_number:03d}"
            old_chunk_id = (
                f"{paper_id}:{number:04d}:"
                f"{hashlib.sha256(quote.encode('utf-8')).hexdigest()[:12]}"
            )
            old_records.append(
                {
                    "chunk_id": old_chunk_id,
                    "paper_id": paper_id,
                    "text": quote,
                }
            )
            source_records.append(
                make_source_record(
                    record_id,
                    paper_id,
                    f"{paper_id} 的第 {number} 个问题是什么？",
                    quote,
                    old_chunk_id,
                )
            )
            keyword_proposals[record_id] = f"{paper_id} fact {number}"
    old_chunks_path = write_jsonl(root / "old_chunks.jsonl", old_records)
    source_path = write_jsonl(root / "source_R.jsonl", source_records)
    keywords_path = write_json(
        root / "keywords.json",
        {
            "schema_version": 1,
            "status": "model_proposed_pending_learner_review",
            "human_reviewed": False,
            "proposals": keyword_proposals,
        },
    )
    output_path = root / "data" / "R.jsonl"
    mapping_report_path = root / "data" / "mapping_report.json"
    map_r_dataset(
        source_path=source_path,
        old_chunks_path=old_chunks_path,
        chunks_path=chunks_path,
        chunks_manifest_path=manifest_path,
        split_path=split_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        keyword_proposals_path=keywords_path,
        output_path=output_path,
        report_path=mapping_report_path,
    )
    return {
        "metadata": metadata_path,
        "text_dir": text_dir,
        "chunks": chunks_path,
        "chunks_manifest": manifest_path,
        "split": split_path,
        "old_chunks": old_chunks_path,
        "dataset": output_path,
        "mapping_report": mapping_report_path,
        "validation_report": root / "data" / "validation_report.json",
    }


def test_validate_r_dataset_passes_and_reports_required_counts(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import validate_r_dataset

    workspace = build_valid_r_workspace(tmp_path)

    report = validate_r_dataset(
        dataset_path=workspace["dataset"],
        chunks_path=workspace["chunks"],
        chunks_manifest_path=workspace["chunks_manifest"],
        split_path=workspace["split"],
        metadata_path=workspace["metadata"],
        text_dir=workspace["text_dir"],
        old_chunks_path=workspace["old_chunks"],
        report_path=workspace["validation_report"],
    )

    assert report["status"] == "passed"
    assert report["summary"]["record_count"] == 100
    assert report["summary"]["paper_count"] == 20
    assert report["summary"]["split_record_counts"] == {
        "dev": 50,
        "val": 50,
    }
    assert report["summary"]["per_paper_record_counts"] == {
        paper_id: 5 for paper_id in report["summary"]["per_paper_record_counts"]
    }
    assert report["summary"]["multi_evidence_item_count"] == 0
    assert report["summary"]["mapping_statuses"]["unique"] == 100
    for check_name in (
        "unique_ids",
        "normalized_duplicate_questions",
        "paper_ownership",
        "chunk_existence",
        "quote_source_consistency",
        "five_per_paper_quota",
        "split_50_50",
        "split_disjoint",
        "multi_evidence_items",
    ):
        assert report["checks"][check_name]["passed"] is True
    assert report["errors"] == []
    assert workspace["validation_report"].is_file()


def validate_workspace(
    workspace: dict[str, Path],
    dataset_path: Path,
    *,
    report_path: Path | None = None,
    split_path: Path | None = None,
):
    from myagent.evaluation.datasets.r import validate_r_dataset

    return validate_r_dataset(
        dataset_path=dataset_path,
        chunks_path=workspace["chunks"],
        chunks_manifest_path=workspace["chunks_manifest"],
        split_path=split_path or workspace["split"],
        metadata_path=workspace["metadata"],
        text_dir=workspace["text_dir"],
        old_chunks_path=workspace["old_chunks"],
        report_path=report_path or workspace["validation_report"],
    )


def test_validate_r_cli_reports_bad_chunk_id_with_exact_location(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import RValidationError

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    bad_chunk_id = "paper00:9999:deadbeef0000"
    records[1]["ground_truth_chunk_ids"] = [bad_chunk_id]
    bad_path = write_dataset(tmp_path / "R_bad_id.jsonl", records)
    report_path = tmp_path / "bad_id_report.json"

    with pytest.raises(RValidationError) as caught:
        validate_workspace(
            workspace, bad_path, report_path=report_path
        )

    bad_errors = [
        error
        for error in caught.value.errors
        if error["path"] == "ground_truth_chunk_ids[0]"
    ]
    assert bad_errors
    assert bad_errors[0]["line"] == 2
    assert bad_errors[0]["id"] == "R-002"
    assert "不存在于当前块库" in bad_errors[0]["message"]
    assert bad_chunk_id in bad_errors[0]["message"]
    assert "R_bad_id.jsonl 第 2 行（R-002） ground_truth_chunk_ids[0]" in (
        bad_errors[0]["location"]
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == (
        "failed"
    )

    result = run_cli(
        "validate",
        "R",
        "--dataset",
        str(bad_path),
        "--chunks",
        str(workspace["chunks"]),
        "--chunks-manifest",
        str(workspace["chunks_manifest"]),
        "--split",
        str(workspace["split"]),
        "--metadata",
        str(workspace["metadata"]),
        "--text-dir",
        str(workspace["text_dir"]),
        "--old-chunks",
        str(workspace["old_chunks"]),
        "--report",
        str(report_path),
    )
    assert result.returncode != 0
    output = result.stdout + result.stderr
    for fragment in (
        "R_bad_id.jsonl",
        "第 2 行",
        "R-002",
        "ground_truth_chunk_ids[0]",
        bad_chunk_id,
    ):
        assert fragment in output


def test_validate_r_rejects_duplicate_id_and_normalized_duplicate_question(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import RValidationError

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    fullwidth_question = "".join(
        chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char
        for char in records[0]["query"].upper()
    )
    records[1]["query"] = f"  {fullwidth_question}  "
    records[2]["id"] = records[0]["id"]
    records[2]["source"]["source_id"] = records[0]["id"]
    bad_path = write_dataset(tmp_path / "R_duplicate.jsonl", records)

    with pytest.raises(RValidationError) as caught:
        validate_workspace(workspace, bad_path)

    duplicate_id_errors = [
        error for error in caught.value.errors if error["path"] == "id"
    ]
    assert duplicate_id_errors
    assert duplicate_id_errors[0]["line"] == 3
    assert duplicate_id_errors[0]["id"] == "R-001"
    assert "题号重复" in duplicate_id_errors[0]["message"]
    assert "第 1 行" in duplicate_id_errors[0]["message"]

    duplicate_question_errors = [
        error
        for error in caught.value.errors
        if error["category"] == "normalized_duplicate_questions"
    ]
    assert duplicate_question_errors
    assert duplicate_question_errors[0]["line"] == 2
    assert duplicate_question_errors[0]["id"] == "R-002"
    assert "R-001" in duplicate_question_errors[0]["message"]


def test_validate_r_rejects_wrong_paper_owner_for_new_chunk(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import RValidationError

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    chunks = load_dataset(workspace["chunks"])
    other_paper_chunk = next(
        chunk
        for chunk in chunks
        if chunk["paper_id"] != records[0]["paper_id"]
    )
    records[0]["ground_truth_chunk_ids"] = [
        other_paper_chunk["chunk_id"]
    ]
    bad_path = write_dataset(tmp_path / "R_wrong_paper.jsonl", records)

    with pytest.raises(RValidationError) as caught:
        validate_workspace(workspace, bad_path)

    ownership_errors = [
        error
        for error in caught.value.errors
        if error["category"] == "paper_ownership"
        and error["path"] == "ground_truth_chunk_ids[0]"
    ]
    assert ownership_errors
    assert ownership_errors[0]["line"] == 1
    assert "属于论文" in ownership_errors[0]["message"]
    assert other_paper_chunk["paper_id"] in ownership_errors[0]["message"]


def test_validate_r_rejects_tampered_quote_and_false_human_review_flags(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import RValidationError

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    records[0]["support_quote"] = "TAMPERED QUOTE NOT IN SOURCE"
    records[0]["evidence"][0]["support_quote"] = (
        "TAMPERED QUOTE NOT IN SOURCE"
    )
    records[0]["review"]["human_reviewed"] = True
    records[0]["queries"]["keywords_human_reviewed"] = True
    bad_path = write_dataset(tmp_path / "R_tampered_quote.jsonl", records)

    with pytest.raises(RValidationError) as caught:
        validate_workspace(workspace, bad_path)

    errors = caught.value.errors
    assert any(
        error["path"] == "evidence[0].support_quote"
        and error["line"] == 1
        and error["id"] == "R-001"
        and "不在旧证据" in error["message"]
        for error in errors
    )
    assert any(
        error["path"] == "evidence[0].mapping_status"
        and error["line"] == 1
        for error in errors
    )
    assert any(
        error["path"] == "review.human_reviewed"
        and error["line"] == 1
        for error in errors
    )
    assert any(
        error["path"] == "queries.keywords_human_reviewed"
        and error["line"] == 1
        for error in errors
    )


def test_validate_r_rejects_quota_and_split_violations(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import RValidationError

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    missing_record = records.pop()
    short_path = write_dataset(tmp_path / "R_short.jsonl", records)

    with pytest.raises(RValidationError) as caught:
        validate_workspace(workspace, short_path)

    quota_errors = [
        error
        for error in caught.value.errors
        if error["category"] == "five_per_paper_quota"
    ]
    assert quota_errors
    assert any(
        missing_record["paper_id"] in error["path"]
        and "4 题" in error["message"]
        for error in quota_errors
    )
    assert any(
        error["category"] == "split_50_50"
        and error["path"] == "records"
        for error in caught.value.errors
    )

    records = load_dataset(workspace["dataset"])
    split = json.loads(workspace["split"].read_text(encoding="utf-8"))
    dev_paper = split["dev"][0]
    dev_index = next(
        index
        for index, record in enumerate(records)
        if record["paper_id"] == dev_paper
    )
    records[dev_index]["split"] = "val"
    mismatch_path = write_dataset(tmp_path / "R_wrong_split.jsonl", records)
    with pytest.raises(RValidationError) as caught_split:
        validate_workspace(workspace, mismatch_path)
    assert any(
        error["category"] == "paper_ownership"
        and error["path"] == "split"
        and error["line"] == dev_index + 1
        for error in caught_split.value.errors
    )

    split["dev"] = [*split["dev"], split["val"][0]]
    bad_split_path = write_json(tmp_path / "bad_split.json", split)
    with pytest.raises(RValidationError) as caught_disjoint:
        validate_workspace(
            workspace,
            workspace["dataset"],
            split_path=bad_split_path,
        )
    assert any(
        error["category"] == "split_disjoint"
        for error in caught_disjoint.value.errors
    )
    assert any(
        error["category"] == "split_50_50"
        for error in caught_disjoint.value.errors
    )


def test_validate_r_accepts_and_counts_multi_evidence_item(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import validate_r_dataset

    workspace = build_valid_r_workspace(tmp_path)
    records = load_dataset(workspace["dataset"])
    first = records[0]
    second = records[3]
    assert first["paper_id"] == second["paper_id"]
    assert first["ground_truth_chunk_ids"] != second["ground_truth_chunk_ids"]
    extra_evidence = json.loads(
        json.dumps(second["evidence"][0], ensure_ascii=False)
    )
    extra_evidence["evidence_index"] = 1
    first["evidence"].append(extra_evidence)
    first["source"]["old_ground_truth_chunk_ids"].append(
        second["source"]["old_ground_truth_chunk_ids"][0]
    )
    first["ground_truth_chunk_ids"] = [
        *first["ground_truth_chunk_ids"],
        *second["ground_truth_chunk_ids"],
    ]
    multi_path = write_dataset(tmp_path / "R_multi.jsonl", records)

    report = validate_r_dataset(
        dataset_path=multi_path,
        chunks_path=workspace["chunks"],
        chunks_manifest_path=workspace["chunks_manifest"],
        split_path=workspace["split"],
        metadata_path=workspace["metadata"],
        text_dir=workspace["text_dir"],
        old_chunks_path=workspace["old_chunks"],
        report_path=workspace["validation_report"],
    )

    assert report["status"] == "passed"
    assert report["summary"]["multi_evidence_item_count"] == 1
    assert report["checks"]["multi_evidence_items"]["passed"] is True


def test_project_r_mapping_is_reproducible_and_committed_candidate_passes(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.datasets.r import (
        DEFAULT_R_CANDIDATE_PATH,
        DEFAULT_R_VALIDATION_REPORT_PATH,
    )

    output_path = tmp_path / "R.jsonl"
    report_path = tmp_path / "mapping_report.json"
    map_result = run_cli(
        "map",
        "R",
        "--output",
        str(output_path),
        "--report",
        str(report_path),
    )
    assert map_result.returncode == 0, map_result.stderr
    assert "R 题库映射完成：100 题" in map_result.stdout
    assert "unique=93" in map_result.stdout
    report = json.loads(report_path.read_text(encoding="utf-8"))

    committed_text = DEFAULT_R_CANDIDATE_PATH.read_text(encoding="utf-8")
    regenerated_text = output_path.read_text(encoding="utf-8")
    assert regenerated_text == committed_text

    summary = report["summary"]
    assert summary["record_count"] == 100
    assert summary["paper_count"] == 20
    assert summary["split_record_counts"] == {"dev": 50, "val": 50}
    assert summary["quote_match_modes"] == {
        "exact": 77,
        "hyphen_repair": 23,
        "unlocated": 0,
    }
    assert summary["mapping_statuses"] == {
        "unique": 93,
        "multiple": 3,
        "cross_block": 4,
        "unlocated": 0,
    }
    assert summary["standard_evidence_records"] == 93
    assert summary["ambiguous_record_count"] == 7
    assert summary["multi_evidence_item_count"] == 0
    assert summary["review_status_counts"] == {
        "model_assisted_pending_human_review": 100
    }
    assert summary["keywords_review_status_counts"] == {
        "model_proposed_pending_learner_review": 100
    }
    assert report["mapping_statuses_by_split"] == {
        "dev": {
            "unique": 46,
            "multiple": 2,
            "cross_block": 2,
            "unlocated": 0,
        },
        "val": {
            "unique": 47,
            "multiple": 1,
            "cross_block": 2,
            "unlocated": 0,
        },
    }
    assert [item["id"] for item in report["ambiguous_items"]] == [
        "R-003",
        "R-015",
        "R-029",
        "R-046",
        "R-069",
        "R-079",
        "R-080",
    ]
    assert report["inputs"]["current_chunks"]["chunk_count"] == 2858
    assert report["inputs"]["current_chunks"]["sha256"] == (
        "98b783b58a2d8ab81e2efd260823c5e4cdd9b3a36c8d675580bb7befe80fc12c"
    )

    records = {record["id"]: record for record in load_dataset(output_path)}
    assert records["R-022"]["queries"]["A_zh_original"] == (
        "Self-RAG 在推理时如何决定是否需要检索？"
    )
    assert records["R-022"]["ground_truth_chunk_ids"] == [
        "selfrag:3-1-problem-formalization-and-overview:l264-275:c12000-13000:3f2d039ccb1e"
    ]
    assert records["R-022"]["evidence"][0]["source_line_start"] == 268
    assert records["R-022"]["evidence"][0]["source_line_end"] == 271
    assert records["R-084"]["evidence"][0]["match_mode"] == "exact"
    assert records["R-029"]["ground_truth_chunk_ids"] == []
    assert len(
        records["R-029"]["evidence"][0]["candidate_new_chunk_ids"]
    ) == 2
    for record in records.values():
        assert record["review"]["human_reviewed"] is False
        assert record["review"]["learner_handwritten"] is False
        assert record["queries"]["keywords_human_reviewed"] is False
        assert record["queries"]["B_zh_plus_en_keywords"].startswith(
            record["queries"]["A_zh_original"] + " "
        )

    assert DEFAULT_R_VALIDATION_REPORT_PATH.is_file()
    validation_result = run_cli(
        "validate",
        "R",
        "--stage",
        "candidate",
        "--dataset",
        str(DEFAULT_R_CANDIDATE_PATH),
        "--report",
        str(tmp_path / "validation_report.json"),
    )
    assert validation_result.returncode == 0, validation_result.stderr
    assert "R 题库校验通过：100 题" in validation_result.stdout
    assert "开发 50 题 / 验证 50 题" in validation_result.stdout
    assert "unique=93" in validation_result.stdout
    assert "多证据题：0 道" in validation_result.stdout
    assert "英文关键词待学习者复核：100 题" in validation_result.stdout
