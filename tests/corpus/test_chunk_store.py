import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest


UNKNOWN_SECTION = "Unknown"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def write_toy_config(
    path: Path, *, window_size: int = 30, overlap: int = 10
) -> Path:
    payload = {
        "schema_version": 1,
        "policy_id": f"window_{window_size}_{overlap}",
        "method": "window",
        "window_size": window_size,
        "overlap": overlap,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def write_toy_corpus(
    tmp_path: Path,
    texts: dict[str, tuple[str, str]],
    *,
    metadata_records: list[dict[str, object]] | None = None,
    window_size: int = 30,
    overlap: int = 10,
) -> tuple[Path, Path, Path]:
    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir(exist_ok=True)
    records = metadata_records
    if records is None:
        records = [
            {"paper_id": paper_id, "title": title}
            for paper_id, (title, _) in texts.items()
        ]
    metadata_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for paper_id, (_, text) in texts.items():
        (text_dir / f"{paper_id}.txt").write_text(
            text, encoding="utf-8", newline="\n"
        )
    config_path = write_toy_config(
        tmp_path / "chunking.json", window_size=window_size, overlap=overlap
    )
    return metadata_path, text_dir, config_path


def test_build_chunk_store_persists_sections_positions_ids_and_manifest(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store

    raw_text = (
        "Abstract\n"
        "\n"
        "Short abstract.\n"
        "\n"
        "1\n"
        "Introduction\n"
        "\n"
        "Intro body text here.\n"
        "\n"
        "2\n"
        "Methods\n"
        "\n"
        "Method body text follows.\n"
    )
    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", raw_text)}
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    manifest_path = tmp_path / "store" / "manifest.json"

    manifest = build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )

    assert manifest["schema_version"] == 1
    assert manifest["task"] == "D02 T06"
    assert manifest["policy"]["policy_id"] == "window_30_10"
    assert manifest["policy"]["window_size"] == 30
    assert manifest["policy"]["overlap"] == 10
    assert manifest["policy"]["step"] == 20
    assert len(manifest["policy"]["config_sha256"]) == 64
    assert manifest["policy"]["config_sha256"] == hashlib.sha256(
        config_path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    assert manifest["corpus"]["paper_count"] == 1
    assert len(manifest["corpus"]["metadata_sha256"]) == 64
    assert len(manifest["corpus"]["fingerprint_sha256"]) == 64
    paper_entry = manifest["corpus"]["papers"][0]
    assert paper_entry["paper_id"] == "toy"
    assert paper_entry["title"] == "Toy Paper"
    assert paper_entry["text_path"].endswith("toy.txt")
    assert paper_entry["text_chars"] == len(raw_text)
    assert paper_entry["text_sha256"] == hashlib.sha256(
        raw_text.encode("utf-8")
    ).hexdigest()
    assert paper_entry["chunk_count"] == manifest["store"]["chunk_count"]
    assert paper_entry["headings"] == [
        {"line": 1, "section": "Abstract"},
        {"line": 6, "section": "1 Introduction"},
        {"line": 11, "section": "2 Methods"},
    ]

    lines = chunks_path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert len(records) == manifest["store"]["chunk_count"]
    assert manifest["store"]["chunks_sha256"] == hashlib.sha256(
        chunks_path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    assert manifest["store"]["paper_count_with_chunks"] == 1
    assert manifest["store"]["papers_without_chunks"] == []

    sections = {record["section"] for record in records}
    assert "2 Methods" in sections
    assert UNKNOWN_SECTION in sections
    ambiguous = [
        record
        for record in records
        if record["section"] == UNKNOWN_SECTION
        and len(record["section_candidates"]) > 1
    ]
    assert ambiguous
    assert any(
        "Abstract" in record["section_candidates"]
        and "1 Introduction" in record["section_candidates"]
        for record in ambiguous
    )

    for index, record in enumerate(records):
        assert record["chunk_index"] == index
        assert record["paper_id"] == "toy"
        assert record["title"] == "Toy Paper"
        assert record["text"]
        assert len(record["text"]) == record["char_end"] - record["char_start"]
        assert 1 <= record["line_start"] <= record["line_end"] <= 13
        assert record["section_candidates"]
        assert record["section"] in {
            "Abstract",
            "1 Introduction",
            "2 Methods",
            UNKNOWN_SECTION,
        }
        digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
        assert record["text_sha256"] == digest
        section_slug = re.sub(
            r"[^a-z0-9]+", "-", record["section"].lower()
        ).strip("-")
        expected_prefix = (
            f"toy:{section_slug}:"
            f"l{record['line_start']}-{record['line_end']}:"
            f"c{record['char_start']}-{record['char_end']}:"
        )
        assert record["chunk_id"].startswith(expected_prefix)
        assert record["chunk_id"].endswith(digest[:12])
        if record["section"] == UNKNOWN_SECTION:
            assert record["section_heading_line"] is None
        else:
            assert isinstance(record["section_heading_line"], int)
            assert 1 <= record["section_heading_line"] <= 13

    second_chunks = tmp_path / "second" / "chunks.jsonl"
    second_manifest = tmp_path / "second" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=second_chunks,
        manifest_path=second_manifest,
    )
    assert chunks_path.read_bytes() == second_chunks.read_bytes()
    assert manifest_path.read_bytes() == second_manifest.read_bytes()


def test_build_chunk_store_keeps_short_tail_and_single_short_chunk(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store

    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path,
        {
            "tail": ("Tail Paper", "abcdefghijklmnopqrst\nuvwxyz\n"),
            "tiny": ("Tiny Paper", "tiny text\n"),
        },
        window_size=10,
        overlap=3,
    )
    chunks_path = tmp_path / "chunks.jsonl"
    manifest_path = tmp_path / "manifest.json"

    manifest = build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )

    records = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    tail_records = [record for record in records if record["paper_id"] == "tail"]
    tiny_records = [record for record in records if record["paper_id"] == "tiny"]

    assert [record["text"] for record in tail_records] == [
        "abcdefghij",
        "hijklmnopq",
        "opqrst uvw",
        "uvwxyz",
    ]
    tail = tail_records[-1]
    assert tail["char_start"] == 21
    assert tail["char_end"] == 27
    assert len(tail["text"]) == 6
    assert (tail["line_start"], tail["line_end"]) == (2, 2)
    assert tail["section"] == UNKNOWN_SECTION
    assert tail["section_candidates"] == [UNKNOWN_SECTION]

    assert len(tiny_records) == 1
    assert tiny_records[0]["text"] == "tiny text"
    assert len(tiny_records[0]["text"]) < 10
    assert tiny_records[0]["section"] == UNKNOWN_SECTION

    papers = {paper["paper_id"]: paper for paper in manifest["corpus"]["papers"]}
    assert papers["tail"]["chunk_count"] == 4
    assert papers["tiny"]["chunk_count"] == 1
    assert manifest["store"]["chunk_count"] == 5
    assert manifest["store"]["chunk_chars_min"] == 6
    assert manifest["store"]["chunk_chars_max"] == 10


def test_build_chunk_store_rejects_empty_inputs_without_partial_outputs(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store

    empty_metadata = tmp_path / "empty_meta.jsonl"
    empty_metadata.write_text("", encoding="utf-8", newline="\n")
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    config_path = write_toy_config(tmp_path / "chunking.json")
    chunks_path = tmp_path / "out" / "chunks.jsonl"
    manifest_path = tmp_path / "out" / "manifest.json"
    chunks_path.parent.mkdir()
    chunks_path.write_text("old chunks\n", encoding="utf-8", newline="\n")
    manifest_path.write_text("old manifest\n", encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match="语料为空"):
        build_chunk_store(
            metadata_path=empty_metadata,
            text_dir=text_dir,
            config_path=config_path,
            chunks_path=chunks_path,
            manifest_path=manifest_path,
        )
    assert chunks_path.read_text(encoding="utf-8") == "old chunks\n"
    assert manifest_path.read_text(encoding="utf-8") == "old manifest\n"

    empty_dir = tmp_path / "empty-paper"
    empty_dir.mkdir()
    metadata_path, text_dir, config_path = write_toy_corpus(
        empty_dir, {"empty": ("Empty Paper", "")}
    )
    new_chunks = empty_dir / "out" / "chunks.jsonl"
    new_manifest = empty_dir / "out" / "manifest.json"

    with pytest.raises(ValueError, match="empty.*没有产生任何块"):
        build_chunk_store(
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
            chunks_path=new_chunks,
            manifest_path=new_manifest,
        )
    assert not new_chunks.exists()
    assert not new_manifest.exists()


def test_build_chunk_store_rejects_invalid_overlap_before_writing(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store

    metadata_path, text_dir, _ = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", "some text\n")}
    )
    invalid_config = write_toy_config(
        tmp_path / "bad_config.json", window_size=10, overlap=10
    )
    chunks_path = tmp_path / "out" / "chunks.jsonl"
    manifest_path = tmp_path / "out" / "manifest.json"

    with pytest.raises(ValueError, match="overlap"):
        build_chunk_store(
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=invalid_config,
            chunks_path=chunks_path,
            manifest_path=manifest_path,
        )
    assert not chunks_path.exists()
    assert not manifest_path.exists()


def test_duplicate_paper_ids_and_chunk_id_collisions_are_rejected(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import (
        build_chunk_store,
        validate_chunk_records,
        write_chunk_store,
    )

    duplicate_dir = tmp_path / "duplicate-paper"
    duplicate_dir.mkdir()
    metadata_path, text_dir, config_path = write_toy_corpus(
        duplicate_dir,
        {"toy": ("Toy Paper", "some text\n")},
        metadata_records=[
            {"paper_id": "toy", "title": "Toy Paper"},
            {"paper_id": "toy", "title": "Toy Paper Duplicate"},
        ],
    )
    duplicate_chunks = duplicate_dir / "out" / "chunks.jsonl"
    duplicate_manifest = duplicate_dir / "out" / "manifest.json"
    with pytest.raises(ValueError, match="论文 ID 重复：toy"):
        build_chunk_store(
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
            chunks_path=duplicate_chunks,
            manifest_path=duplicate_manifest,
        )
    assert not duplicate_chunks.exists()
    assert not duplicate_manifest.exists()

    collision_dir = tmp_path / "collision"
    collision_dir.mkdir()
    metadata_path, text_dir, config_path = write_toy_corpus(
        collision_dir,
        {"toy": ("Toy Paper", "abcdefghijklmnopqrst\nuvwxyz\n")},
        window_size=10,
        overlap=3,
    )
    base_chunks = collision_dir / "base" / "chunks.jsonl"
    base_manifest = collision_dir / "base" / "manifest.json"
    manifest = build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=base_chunks,
        manifest_path=base_manifest,
    )
    records = [
        json.loads(line)
        for line in base_chunks.read_text(encoding="utf-8").splitlines()
    ]
    duplicated = [records[0], {**records[0], "chunk_index": 99}]
    bad_chunks = collision_dir / "bad" / "chunks.jsonl"
    bad_manifest = collision_dir / "bad" / "manifest.json"

    with pytest.raises(ValueError, match="冲突/重复"):
        write_chunk_store(bad_chunks, bad_manifest, duplicated, manifest)
    assert not bad_chunks.exists()
    assert not bad_manifest.exists()

    missing_id_records = [
        {key: value for key, value in records[0].items() if key != "chunk_id"}
    ]
    with pytest.raises(ValueError, match="缺少 chunk_id"):
        validate_chunk_records(missing_id_records)

    tampered_id_records = [{**records[0], "chunk_id": "toy:bad:l1-1:c0-1:000000000000"}]
    with pytest.raises(ValueError, match="块 ID 与内容不一致"):
        validate_chunk_records(tampered_id_records)


def test_check_chunk_store_detects_config_and_text_changes_as_stale(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store, check_chunk_store

    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path,
        {
            "alpha": ("Alpha Paper", "Abstract\n\nAlpha body.\n"),
            "beta": ("Beta Paper", "abcdefghijklmnopqrst\nuvwxyz\n"),
        },
        window_size=10,
        overlap=3,
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    manifest_path = tmp_path / "store" / "manifest.json"
    manifest = build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )
    original_chunks = chunks_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    summary = check_chunk_store(
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
    )
    assert summary["paper_count"] == 2
    assert summary["chunk_count"] == manifest["store"]["chunk_count"]
    assert summary["config_sha256"] == manifest["policy"]["config_sha256"]
    assert (
        summary["corpus_fingerprint_sha256"]
        == manifest["corpus"]["fingerprint_sha256"]
    )
    assert summary["chunks_sha256"] == manifest["store"]["chunks_sha256"]
    assert summary["papers_without_chunks"] == []

    write_toy_config(config_path, window_size=20, overlap=5)
    with pytest.raises(ValueError) as config_error:
        check_chunk_store(
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
        )
    config_message = str(config_error.value)
    assert "配置" in config_message
    assert "过期" in config_message
    assert "重建" in config_message
    assert chunks_path.read_bytes() == original_chunks
    assert manifest_path.read_bytes() == original_manifest

    write_toy_config(config_path, window_size=10, overlap=3)
    beta_path = text_dir / "beta.txt"
    beta_path.write_text(
        "ABCDEFGHIJKLMNOPQRST\nuvwxyz\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError) as text_error:
        check_chunk_store(
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
        )
    text_message = str(text_error.value)
    assert "beta" in text_message
    assert "语料" in text_message
    assert "过期" in text_message
    assert "重建" in text_message
    assert chunks_path.read_bytes() == original_chunks
    assert manifest_path.read_bytes() == original_manifest


def test_check_chunk_store_rejects_duplicate_missing_and_inconsistent_ids(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store, check_chunk_store

    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", "abcdefghijklmnopqrst\nuvwxyz\n")},
        window_size=10,
        overlap=3,
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )
    lines = chunks_path.read_text(encoding="utf-8").splitlines()

    chunks_path.write_text(
        "\n".join([*lines, lines[0]]) + "\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError, match="冲突/重复"):
        check_chunk_store(
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
        )

    missing_id = json.loads(lines[0])
    missing_id.pop("chunk_id")
    chunks_path.write_text(
        json.dumps(missing_id, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="缺少 chunk_id"):
        check_chunk_store(
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
        )

    tampered = json.loads(lines[0])
    tampered["chunk_id"] = "toy:tampered:l1-1:c0-1:000000000000"
    chunks_path.write_text(
        "\n".join([json.dumps(tampered, ensure_ascii=False), *lines[1:]]) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="块 ID 与内容不一致"):
        check_chunk_store(
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
            text_dir=text_dir,
            config_path=config_path,
        )


def test_lookup_chunk_returns_txt_lines_and_reports_missing_ids(
    tmp_path: Path,
) -> None:
    from myagent.corpus.chunk_store import build_chunk_store, lookup_chunk

    raw_text = (
        "Abstract\n"
        "\n"
        "Short abstract.\n"
        "\n"
        "1\n"
        "Introduction\n"
        "\n"
        "Intro body text here.\n"
        "\n"
        "2\n"
        "Methods\n"
        "\n"
        "Method body text follows.\n"
    )
    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", raw_text)}
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    manifest_path = tmp_path / "store" / "manifest.json"
    build_chunk_store(
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )
    records = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    target = next(record for record in records if record["section"] == "2 Methods")

    result = lookup_chunk(
        target["chunk_id"],
        chunks_path=chunks_path,
        manifest_path=manifest_path,
    )

    assert result["chunk"] == target
    assert result["paper"]["paper_id"] == "toy"
    assert result["paper"]["title"] == "Toy Paper"
    assert result["source_path"].endswith("toy.txt")
    assert result["source_lines"][0]["line"] == target["line_start"]
    assert result["source_lines"][-1]["line"] == target["line_end"]
    assert any(
        "Method body text follows." in item["text"]
        for item in result["source_lines"]
    )

    with pytest.raises(ValueError, match="未找到块 ID"):
        lookup_chunk(
            "toy:does-not-exist:l1-1:c0-1:000000000000",
            chunks_path=chunks_path,
            manifest_path=manifest_path,
        )

    first = records[0]
    with pytest.raises(ValueError, match="未找到块 ID"):
        lookup_chunk(
            "missing-chunk-id",
            chunks_path=chunks_path,
            manifest_path=manifest_path,
        )

    text_path = text_dir / "toy.txt"
    text_path.write_text(
        raw_text.replace("Short abstract.", "Changed abstract."),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="重建"):
        lookup_chunk(
            first["chunk_id"],
            chunks_path=chunks_path,
            manifest_path=manifest_path,
        )


def test_section_detection_ignores_out_of_sequence_figure_numbers() -> None:
    from myagent.corpus.chunk_store import detect_section_headings

    raw_lines = [
        "Abstract",
        "",
        "Short abstract.",
        "",
        "1",
        "Introduction",
        "",
        "Intro body.",
        "",
        "4",
        "Trial Number",
        "",
        "Figure label text that must not become a section.",
        "",
        "2",
        "Methods",
        "",
        "Method body.",
        "",
        "References",
        "",
        "[1] A reference.",
        "",
        "Appendix",
        "",
        "Appendix content.",
    ]

    headings = detect_section_headings(raw_lines)

    assert [(heading.line_number, heading.label) for heading in headings] == [
        (1, "Abstract"),
        (6, "1 Introduction"),
        (16, "2 Methods"),
        (20, "References"),
        (24, "Appendix"),
    ]


def test_chunks_cli_build_check_and_get_roundtrip_on_toy_corpus(
    tmp_path: Path,
) -> None:
    raw_text = (
        "Abstract\n"
        "\n"
        "Short abstract.\n"
        "\n"
        "1\n"
        "Introduction\n"
        "\n"
        "Intro body text here.\n"
        "\n"
        "2\n"
        "Methods\n"
        "\n"
        "Method body text follows.\n"
    )
    metadata_path, text_dir, config_path = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", raw_text)}
    )
    chunks_path = tmp_path / "store" / "chunks.jsonl"
    manifest_path = tmp_path / "store" / "manifest.json"
    common_args = (
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
        "--config",
        str(config_path),
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )

    build_result = run_cli("chunks", "build", *common_args)

    assert build_result.returncode == 0, build_result.stderr
    assert "块库构建完成：1 篇论文" in build_result.stdout
    assert "window_30_10" in build_result.stdout
    assert "配置指纹" in build_result.stdout
    assert "语料指纹" in build_result.stdout
    assert chunks_path.is_file()
    assert manifest_path.is_file()

    check_result = run_cli("chunks", "check", *common_args)
    assert check_result.returncode == 0, check_result.stderr
    assert "块库校验通过：1 篇论文" in check_result.stdout
    assert "所有论文均有块" in check_result.stdout
    assert "window_30_10" in check_result.stdout
    assert "配置指纹一致" in check_result.stdout
    assert "语料指纹一致" in check_result.stdout

    records = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    target = next(record for record in records if record["section"] == "2 Methods")
    get_result = run_cli(
        "chunks",
        "get",
        target["chunk_id"],
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )

    assert get_result.returncode == 0, get_result.stderr
    assert target["chunk_id"] in get_result.stdout
    assert "Toy Paper" in get_result.stdout
    assert "2 Methods" in get_result.stdout
    assert f"{target['line_start']}-{target['line_end']}" in get_result.stdout
    assert target["text"] in get_result.stdout
    assert "Method body text follows." in get_result.stdout
    assert "toy.txt" in get_result.stdout
    assert "13 |" in get_result.stdout


def test_chunks_cli_errors_do_not_write_partial_outputs(
    tmp_path: Path,
) -> None:
    metadata_path, text_dir, _ = write_toy_corpus(
        tmp_path, {"toy": ("Toy Paper", "some text\n")}
    )
    invalid_config = write_toy_config(
        tmp_path / "bad_config.json", window_size=10, overlap=10
    )
    chunks_path = tmp_path / "out" / "chunks.jsonl"
    manifest_path = tmp_path / "out" / "manifest.json"

    result = run_cli(
        "chunks",
        "build",
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
        "--config",
        str(invalid_config),
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )

    assert result.returncode != 0
    assert "overlap" in (result.stdout + result.stderr)
    assert not chunks_path.exists()
    assert not manifest_path.exists()

    valid_config = write_toy_config(tmp_path / "valid_config.json")
    build = run_cli(
        "chunks",
        "build",
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
        "--config",
        str(valid_config),
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )
    assert build.returncode == 0, build.stderr
    original_chunks = chunks_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    write_toy_config(valid_config, window_size=40, overlap=10)
    stale_config = run_cli(
        "chunks",
        "check",
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
        "--config",
        str(valid_config),
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )
    assert stale_config.returncode != 0
    stale_output = stale_config.stdout + stale_config.stderr
    assert "配置" in stale_output
    assert "过期" in stale_output
    assert "重建" in stale_output
    assert chunks_path.read_bytes() == original_chunks
    assert manifest_path.read_bytes() == original_manifest

    (text_dir / "toy.txt").write_text(
        "some changed text\n", encoding="utf-8", newline="\n"
    )
    write_toy_config(valid_config, window_size=30, overlap=10)
    stale_text = run_cli(
        "chunks",
        "check",
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
        "--config",
        str(valid_config),
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )
    assert stale_text.returncode != 0
    text_output = stale_text.stdout + stale_text.stderr
    assert "toy" in text_output
    assert "语料" in text_output
    assert "过期" in text_output
    assert "重建" in text_output
    assert chunks_path.read_bytes() == original_chunks
    assert manifest_path.read_bytes() == original_manifest

    missing = run_cli(
        "chunks",
        "get",
        "toy:missing:l1-1:c0-1:000000000000",
        "--chunks",
        str(chunks_path),
        "--manifest",
        str(manifest_path),
    )
    assert missing.returncode != 0
    assert "未找到块 ID" in (missing.stdout + missing.stderr)


def test_project_chunk_store_builds_all_20_papers_repeatably_and_looks_up_ids(
    tmp_path: Path,
) -> None:
    first_chunks = tmp_path / "first" / "chunks.jsonl"
    first_manifest = tmp_path / "first" / "manifest.json"
    second_chunks = tmp_path / "second" / "chunks.jsonl"
    second_manifest = tmp_path / "second" / "manifest.json"

    first = run_cli(
        "chunks",
        "build",
        "--chunks",
        str(first_chunks),
        "--manifest",
        str(first_manifest),
    )
    second = run_cli(
        "chunks",
        "build",
        "--chunks",
        str(second_chunks),
        "--manifest",
        str(second_manifest),
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert "块库构建完成：20 篇论文" in first.stdout
    assert first_chunks.read_bytes() == second_chunks.read_bytes()
    assert first_manifest.read_bytes() == second_manifest.read_bytes()
    assert first_chunks.read_text(encoding="utf-8").encode("utf-8") == Path(
        "corpus/chunks.jsonl"
    ).read_text(encoding="utf-8").encode("utf-8")
    assert first_manifest.read_text(encoding="utf-8").encode("utf-8") == Path(
        "corpus/manifest.json"
    ).read_text(encoding="utf-8").encode("utf-8")

    manifest = json.loads(first_manifest.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in first_chunks.read_text(encoding="utf-8").splitlines()
    ]
    paper_entries = manifest["corpus"]["papers"]
    assert manifest["schema_version"] == 1
    assert manifest["task"] == "D02 T06"
    assert manifest["policy"]["policy_id"] == "window_1000_200"
    assert (manifest["policy"]["window_size"], manifest["policy"]["overlap"]) == (
        1000,
        200,
    )
    assert len(manifest["policy"]["config_sha256"]) == 64
    assert len(manifest["corpus"]["metadata_sha256"]) == 64
    assert len(manifest["corpus"]["fingerprint_sha256"]) == 64
    assert manifest["corpus"]["paper_count"] == 20
    assert len(paper_entries) == 20
    assert manifest["store"]["paper_count_with_chunks"] == 20
    assert manifest["store"]["papers_without_chunks"] == []
    assert manifest["store"]["chunk_count"] == len(records)
    assert manifest["store"]["chunk_chars_max"] == 1000
    assert manifest["store"]["unknown_section_chunks"] > 0
    assert manifest["store"]["cross_section_chunks"] > 0
    assert all(entry["chunk_count"] > 0 for entry in paper_entries)
    assert sum(entry["chunk_count"] for entry in paper_entries) == len(records)
    assert len({record["chunk_id"] for record in records}) == len(records)
    assert any(
        record["paper_id"] == "selfrag"
        and record["section"] == "1 INTRODUCTION"
        for record in records
    )
    assert any(
        record["section"] == UNKNOWN_SECTION
        and len(record["section_candidates"]) > 1
        for record in records
    )

    check = run_cli(
        "chunks",
        "check",
        "--chunks",
        str(first_chunks),
        "--manifest",
        str(first_manifest),
    )
    assert check.returncode == 0, check.stderr
    assert "块库校验通过：20 篇论文" in check.stdout
    assert "所有论文均有块" in check.stdout
    assert "window_1000_200" in check.stdout

    rng = random.Random(20261117)
    paper_ids = sorted({record["paper_id"] for record in records})
    chosen_papers = rng.sample(paper_ids, 5)
    sampled = [
        rng.choice(
            [
                record
                for record in records
                if record["paper_id"] == paper_id
                and record["section"]
                not in {UNKNOWN_SECTION, "References", "Appendix", "Acknowledgments"}
            ]
        )
        for paper_id in chosen_papers
    ]
    assert len({record["paper_id"] for record in sampled}) == 5

    from myagent.corpus.chunking import clean_document

    for record in sampled:
        get_result = run_cli(
            "chunks",
            "get",
            record["chunk_id"],
            "--chunks",
            str(first_chunks),
            "--manifest",
            str(first_manifest),
        )
        assert get_result.returncode == 0, get_result.stderr
        assert record["chunk_id"] in get_result.stdout
        assert record["paper_id"] in get_result.stdout
        assert (
            f"{record['line_start']}-{record['line_end']}"
            in get_result.stdout
        )
        assert record["text"] in get_result.stdout
        raw_path = (
            Path("reference/corpus/papers/text")
            / f"{record['paper_id']}.txt"
        )
        raw_text = raw_path.read_text(encoding="utf-8")
        document = clean_document(record["paper_id"], raw_text)
        assert (
            document.text[record["char_start"] : record["char_end"]]
            == record["text"]
        )
        raw_lines = raw_text.splitlines()
        selected_lines = raw_lines[
            record["line_start"] - 1 : record["line_end"]
        ]
        assert any(
            line.strip() and line.strip()[:25] in get_result.stdout
            for line in selected_lines
        )
        assert raw_path.name in get_result.stdout


def test_project_chunk_store_default_check_command_passes() -> None:
    result = run_cli("chunks", "check")

    assert result.returncode == 0, result.stderr
    assert "块库校验通过：20 篇论文" in result.stdout
    assert "window_1000_200" in result.stdout
