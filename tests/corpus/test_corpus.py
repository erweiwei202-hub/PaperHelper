"""语料校验与开发集/验证集划分回归测试。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


DEV_IDS = [
    "selfrefine",
    "agentboard",
    "rap",
    "osworld",
    "selfrag",
    "swebench",
    "anytool",
    "reflexion",
    "promptbench",
    "webarena",
]

VAL_IDS = [
    "toolllm",
    "sweagent",
    "dsagent",
    "workarena",
    "longbench",
    "toolformer",
    "longmemeval",
    "memorysurvey",
    "agentbench",
    "lats",
]

ALL_IDS = sorted(DEV_IDS + VAL_IDS)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_split_paper_ids_sorts_ids_before_seeded_shuffle() -> None:
    from myagent.corpus import split_paper_ids

    metadata_order = list(reversed(ALL_IDS))
    split = split_paper_ids(metadata_order)

    assert split["seed"] == 20261117
    assert split["dev"] == DEV_IDS
    assert split["val"] == VAL_IDS
    assert len(set(split["dev"])) == 10
    assert len(set(split["val"])) == 10
    assert set(split["dev"]).isdisjoint(split["val"])
    assert set(split["dev"]) | set(split["val"]) == set(ALL_IDS)


def test_corpus_cli_repeatably_writes_seeded_split(tmp_path: Path) -> None:
    first_split = tmp_path / "first-split.json"
    second_split = tmp_path / "second-split.json"

    first = run_cli(
        "corpus",
        "--manifest-out",
        str(tmp_path / "first-manifest.json"),
        "--split-out",
        str(first_split),
    )
    second = run_cli(
        "corpus",
        "--manifest-out",
        str(tmp_path / "second-manifest.json"),
        "--split-out",
        str(second_split),
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first_split.read_bytes() == second_split.read_bytes()
    assert (tmp_path / "first-manifest.json").read_bytes() == (
        tmp_path / "second-manifest.json"
    ).read_bytes()

    split = json.loads(first_split.read_text(encoding="utf-8"))
    assert split["schema_version"] == 1
    assert split["dev"] == DEV_IDS
    assert split["val"] == VAL_IDS
    assert "开发集（10 篇）：" in first.stdout
    assert ", ".join(DEV_IDS) in first.stdout
    assert "验证集（10 篇）：" in first.stdout
    assert ", ".join(VAL_IDS) in first.stdout


def test_corpus_cli_writes_manifest_with_sources_and_versions(tmp_path: Path) -> None:
    manifest_path = tmp_path / "corpus-manifest.json"
    result = run_cli(
        "corpus",
        "--manifest-out",
        str(manifest_path),
        "--split-out",
        str(tmp_path / "split.json"),
    )

    assert result.returncode == 0, result.stderr
    assert "语料校验通过：20 篇论文" in result.stdout

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata_path = Path("reference/corpus/papers_meta.jsonl")
    metadata_sha256 = hashlib.sha256(
        metadata_path.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()

    assert manifest["schema_version"] == 1
    assert manifest["metadata"] == {
        "path": "reference/corpus/papers_meta.jsonl",
        "sha256": metadata_sha256,
        "record_count": 20,
    }
    assert manifest["directories"] == {
        "text": "reference/corpus/papers/text",
        "pdf": "reference/corpus/papers/pdf",
    }

    papers = manifest["papers"]
    assert [paper["paper_id"] for paper in papers] == ALL_IDS
    by_id = {paper["paper_id"]: paper for paper in papers}

    selfrag = by_id["selfrag"]
    assert selfrag["title"] == (
        "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"
    )
    assert selfrag["venue"] == "ICLR 2024"
    assert selfrag["published"] == "2024-05"
    assert selfrag["text_version"] == "publisher proceedings"
    assert selfrag["source_url"].startswith("https://proceedings.iclr.cc/")
    assert selfrag["pdf_url"].endswith(".pdf")
    assert selfrag["pages"] == 30
    assert selfrag["text"] == {
        "path": "reference/corpus/papers/text/selfrag.txt",
        "chars": 107834,
        "sha256": "b3200ff9d55d3af34166e294ab366e97e29f2ee634f1700340cfba38bbd92e3d",
    }
    assert selfrag["pdf"] == {
        "path": "reference/corpus/papers/pdf/selfrag.pdf",
        "bytes": 1244749,
        "sha256": "b1b57b5d9c1e71ebbebc2a18b625889c467e3f6bced88d049b6ee29067666e7e",
    }

    reflexion = by_id["reflexion"]
    assert reflexion["venue"] == "NeurIPS 2023"
    assert reflexion["published"] == "2023-12"
    assert reflexion["text_version"] == "publisher proceedings"


def test_corpus_cli_rejects_id_mismatch_without_writing_outputs(tmp_path: Path) -> None:
    metadata_path = tmp_path / "papers_meta.jsonl"
    records = [
        json.loads(line)
        for line in Path("reference/corpus/papers_meta.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    metadata_path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False)
            for record in records
            if record["paper_id"] != "lats"
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    split_path = tmp_path / "split.json"

    result = run_cli(
        "corpus",
        "--metadata",
        str(metadata_path),
        "--manifest-out",
        str(manifest_path),
        "--split-out",
        str(split_path),
    )

    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "lats" in output
    assert "元数据未列出" in output
    assert not manifest_path.exists()
    assert not split_path.exists()


def test_corpus_cli_rejects_checksum_and_length_mismatch(tmp_path: Path) -> None:
    metadata_path = tmp_path / "papers_meta.jsonl"
    records = [
        json.loads(line)
        for line in Path("reference/corpus/papers_meta.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    for record in records:
        if record["paper_id"] == "selfrag":
            record["text_sha256"] = "0" * 64
            record["text_chars"] = 1
            record["pdf_sha256"] = "f" * 64
    metadata_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    split_path = tmp_path / "split.json"

    result = run_cli(
        "corpus",
        "--metadata",
        str(metadata_path),
        "--manifest-out",
        str(manifest_path),
        "--split-out",
        str(split_path),
    )

    assert result.returncode != 0
    output = result.stdout + result.stderr
    assert "selfrag" in output
    assert "TXT 校验值不匹配" in output
    assert "TXT 字符数不匹配" in output
    assert "PDF 校验值不匹配" in output
    assert not manifest_path.exists()
    assert not split_path.exists()
