import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "myagent", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_query_tokenizer_and_fts5_composition_follow_documented_rules() -> None:
    from myagent.retrieval.bm25 import compose_fts5_query, tokenize_query

    assert tokenize_query("memory memory") == ["memory"]
    assert tokenize_query("episodic memory") == ["episodic", "memory"]
    assert tokenize_query("reflection tokens") == ["reflection", "tokens"]
    assert tokenize_query("Self-RAG") == ["self", "rag"]
    assert tokenize_query("naïve café") == ["naive", "cafe"]
    assert tokenize_query("它怎样判断自己生成得好不好？") == [
        "它怎样判断自己生成得好不好"
    ]
    assert tokenize_query("Self-RAG 怎样判断？") == [
        "self",
        "rag",
        "怎样判断",
    ]
    assert compose_fts5_query(["self", "rag"]) == '"self" OR "rag"'
    assert compose_fts5_query(["它怎样判断自己生成得好不好"]) == (
        '"它怎样判断自己生成得好不好"'
    )


def write_toy_config(path: Path, *, window_size: int = 1000, overlap: int = 200) -> Path:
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
    window_size: int = 1000,
    overlap: int = 200,
) -> tuple[Path, Path, Path, Path, Path]:
    from myagent.corpus.chunk_store import build_chunk_store

    metadata_path = tmp_path / "papers_meta.jsonl"
    text_dir = tmp_path / "text"
    text_dir.mkdir(exist_ok=True)
    records = [
        {"paper_id": paper_id, "title": title}
        for paper_id, (title, _) in texts.items()
    ]
    metadata_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for paper_id, (_, text) in texts.items():
        (text_dir / f"{paper_id}.txt").write_text(
            text, encoding="utf-8", newline="\n"
        )
    chunk_config_path = write_toy_config(
        tmp_path / "chunking.json", window_size=window_size, overlap=overlap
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
    return (
        metadata_path,
        text_dir,
        chunk_config_path,
        chunks_path,
        chunks_manifest_path,
    )


def index_toy_corpus(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    from myagent.retrieval.bm25 import build_bm25_index, search_bm25

    texts = {
        "toy-a": ("Doc A", "episodic memory memory\n"),
        "toy-b": ("Doc B", "episodic memory buffer\n"),
        "toy-c": ("Doc C", "reflection tokens\n"),
        "toy-d": ("Doc D", "reflection tokens reflection tokens\n"),
        "toy-e": ("Doc E", "alpha beta gamma\n"),
        "toy-f": ("Doc F", "delta epsilon zeta\n"),
    }
    (
        metadata_path,
        text_dir,
        chunk_config_path,
        chunks_path,
        chunks_manifest_path,
    ) = write_toy_corpus(tmp_path, texts)
    config_path = tmp_path / "bm25.json"
    config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    manifest_path = tmp_path / "index" / "bm25_manifest.json"
    manifest = build_bm25_index(
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
        chunk_config_path=chunk_config_path,
        metadata_path=metadata_path,
        text_dir=text_dir,
        config_path=config_path,
        index_path=index_path,
        manifest_path=manifest_path,
    )
    paths = {
        "chunks_path": chunks_path,
        "chunks_manifest_path": chunks_manifest_path,
        "chunk_config_path": chunk_config_path,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
        "config_path": config_path,
        "index_path": index_path,
        "manifest_path": manifest_path,
    }
    first = search_bm25("memory memory", limit=5, **paths)
    return manifest, first, paths


def test_build_and_search_bm25_index_on_six_document_toy_corpus(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import search_bm25

    manifest, first, paths = index_toy_corpus(tmp_path)

    assert manifest["schema_version"] == 1
    assert manifest["task"] == "D02 T07"
    assert manifest["method"] == "bm25"
    assert manifest["index_backend"] == "sqlite_fts5"
    assert manifest["corpus"]["chunk_count"] == 6
    assert manifest["config"]["tokenizer"]["fts5"] == "unicode61"
    assert manifest["config"]["score"]["raw_direction"] == "negative_is_better"
    assert manifest["config"]["score"]["reported_direction"] == "higher_is_better"
    assert manifest["config"]["tie_breaking"] == ["score desc", "chunk_id asc"]
    assert len(manifest["config"]["sha256"]) == 64
    assert len(manifest["corpus"]["corpus_fingerprint_sha256"]) == 64
    assert len(manifest["index"]["fingerprint_sha256"]) == 64
    assert manifest["index"]["row_count"] == 6
    assert manifest["index"]["index_size_bytes"] > 0
    assert manifest["corpus"]["overlap_chars"] == 0
    assert Path(paths["index_path"]).is_file()
    assert Path(paths["manifest_path"]).is_file()

    assert first["query"] == "memory memory"
    assert first["tokens"] == ["memory"]
    assert first["fts_query"] == '"memory"'
    hits = first["hits"]
    assert [hit["paper_id"] for hit in hits] == ["toy-a", "toy-b"]
    assert [hit["rank"] for hit in hits] == [1, 2]
    assert hits[0]["score"] == pytest.approx(0.8082066642404138, rel=1e-12)
    assert hits[1]["score"] == pytest.approx(0.5877866649021191, rel=1e-12)
    assert hits[0]["raw_bm25"] == pytest.approx(-0.8082066642404138, rel=1e-12)
    assert hits[0]["chunk_id"].startswith("toy-a:")
    assert hits[0]["title"] == "Doc A"
    assert hits[0]["section"] == "Unknown"
    assert hits[0]["line_start"] == 1
    assert hits[0]["line_end"] == 1
    assert hits[0]["char_start"] == 0
    assert hits[0]["char_end"] == 22
    assert hits[0]["source_path"].endswith("toy-a.txt")
    assert hits[0]["text"] == "episodic memory memory"
    assert hits[0]["matched_terms"] == ["memory"]
    assert "memory" in hits[0]["snippet"]

    episodic = search_bm25("episodic memory", limit=5, **paths)
    assert [hit["paper_id"] for hit in episodic["hits"]] == ["toy-a", "toy-b"]
    assert episodic["hits"][0]["score"] == pytest.approx(
        1.3959933291425328, rel=1e-12
    )
    assert episodic["hits"][1]["score"] == pytest.approx(
        1.1755733298042381, rel=1e-12
    )

    reflection = search_bm25("reflection tokens", limit=5, **paths)
    assert [hit["paper_id"] for hit in reflection["hits"]] == ["toy-d", "toy-c"]
    assert reflection["hits"][0]["score"] == pytest.approx(
        1.4778636146110424, rel=1e-12
    )
    assert reflection["hits"][1]["score"] == pytest.approx(
        1.3611901713522758, rel=1e-12
    )

    chinese = search_bm25("它怎样判断自己生成得好不好？", limit=5, **paths)
    assert chinese["tokens"] == ["它怎样判断自己生成得好不好"]
    assert chinese["hits"] == []


def test_search_finds_empty_results_and_tie_breaks_by_chunk_id(tmp_path: Path) -> None:
    from myagent.retrieval.bm25 import build_bm25_index, search_bm25

    texts = {
        "tie-b": ("Tie B", "memory memory buffer\n"),
        "tie-a": ("Tie A", "memory memory buffer\n"),
    }
    (
        metadata_path,
        text_dir,
        chunk_config_path,
        chunks_path,
        chunks_manifest_path,
    ) = write_toy_corpus(tmp_path, texts)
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
    paths = {
        "chunks_path": chunks_path,
        "chunks_manifest_path": chunks_manifest_path,
        "chunk_config_path": chunk_config_path,
        "metadata_path": metadata_path,
        "text_dir": text_dir,
        "config_path": config_path,
        "index_path": index_path,
        "manifest_path": manifest_path,
    }

    result = search_bm25("memory", limit=5, **paths)
    assert [hit["paper_id"] for hit in result["hits"]] == ["tie-a", "tie-b"]
    assert result["hits"][0]["score"] == pytest.approx(
        result["hits"][1]["score"], rel=0, abs=0
    )
    assert result["hits"][0]["chunk_id"] < result["hits"][1]["chunk_id"]

    empty = search_bm25("zz_t07_nohit", limit=5, **paths)
    assert empty["tokens"] == ["zz", "t07", "nohit"]
    assert empty["hits"] == []


def test_search_rejects_stale_index_when_chunk_config_or_text_changes(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import search_bm25

    manifest, _, paths = index_toy_corpus(tmp_path)
    original_index = Path(paths["index_path"]).read_bytes()
    original_manifest = Path(paths["manifest_path"]).read_bytes()

    chunk_config = Path(paths["chunk_config_path"])
    original_chunk_config = chunk_config.read_text(encoding="utf-8")
    payload = json.loads(chunk_config.read_text(encoding="utf-8"))
    payload["overlap"] = 100
    chunk_config.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError) as config_error:
        search_bm25("memory", limit=5, **paths)
    message = str(config_error.value)
    assert "过期" in message
    assert "stale" in message
    assert "python -m myagent chunks build" in message
    assert "python -m myagent index --method bm25" in message

    chunk_config.write_text(
        original_chunk_config,
        encoding="utf-8",
        newline="\n",
    )
    (Path(paths["text_dir"]) / "toy-a.txt").write_text(
        "episodic memory memory changed\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError) as text_error:
        search_bm25("memory", limit=5, **paths)
    text_message = str(text_error.value)
    assert "过期" in text_message
    assert "toy-a" in text_message
    assert "python -m myagent chunks build" in text_message
    assert Path(paths["index_path"]).read_bytes() == original_index
    assert Path(paths["manifest_path"]).read_bytes() == original_manifest


def test_search_rejects_stale_index_when_bm25_config_changes(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import search_bm25

    _, _, paths = index_toy_corpus(tmp_path)
    config_path = Path(paths["config_path"])
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["default_top_k"] = 3
    config_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ValueError) as error:
        search_bm25("memory", limit=5, **paths)
    message = str(error.value)
    assert "过期" in message
    assert "stale" in message
    assert "BM25 配置" in message
    assert "python -m myagent index --method bm25" in message


def test_search_rejects_index_after_chunk_store_rebuilt_with_new_config(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import search_bm25
    from myagent.corpus.chunk_store import build_chunk_store

    _, _, paths = index_toy_corpus(tmp_path)
    chunk_config = Path(paths["chunk_config_path"])
    payload = json.loads(chunk_config.read_text(encoding="utf-8"))
    payload["window_size"] = 20
    payload["overlap"] = 5
    payload["policy_id"] = "window_20_5"
    chunk_config.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    build_chunk_store(
        metadata_path=paths["metadata_path"],
        text_dir=paths["text_dir"],
        config_path=chunk_config,
        chunks_path=paths["chunks_path"],
        manifest_path=paths["chunks_manifest_path"],
    )

    with pytest.raises(ValueError) as error:
        search_bm25("memory", limit=5, **paths)
    message = str(error.value)
    assert "过期" in message
    assert "python -m myagent index --method bm25" in message
    assert "python -m myagent chunks build" not in message


def test_search_rejects_missing_incompatible_or_tampered_index(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import search_bm25

    _, _, paths = index_toy_corpus(tmp_path)

    manifest_path = Path(paths["manifest_path"])
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_payload["schema_version"] = 99
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError) as manifest_error:
        search_bm25("memory", limit=5, **paths)
    assert "不兼容" in str(manifest_error.value)

    manifest_payload["schema_version"] = 1
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    connection = sqlite3.connect(paths["index_path"])
    connection.execute(
        "UPDATE chunks SET text = 'tampered text' WHERE paper_id = 'toy-a'"
    )
    connection.commit()
    connection.close()
    with pytest.raises(ValueError) as tampered_error:
        search_bm25("memory", limit=5, **paths)
    assert "不兼容" in str(tampered_error.value)

    Path(paths["index_path"]).write_text(
        "not a sqlite database", encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError) as corrupt_error:
        search_bm25("memory", limit=5, **paths)
    assert "不兼容" in str(corrupt_error.value)

    Path(paths["index_path"]).unlink()
    with pytest.raises(FileNotFoundError) as missing_error:
        search_bm25("memory", limit=5, **paths)
    assert "不存在" in str(missing_error.value)
    assert "python -m myagent index --method bm25" in str(missing_error.value)


def test_build_refuses_stale_chunk_store_without_touching_existing_outputs(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import build_bm25_index

    _, _, paths = index_toy_corpus(tmp_path)
    original_index = Path(paths["index_path"]).read_bytes()
    original_manifest = Path(paths["manifest_path"]).read_bytes()
    (Path(paths["text_dir"]) / "toy-a.txt").write_text(
        "episodic memory memory changed\n", encoding="utf-8", newline="\n"
    )

    with pytest.raises(ValueError) as error:
        build_bm25_index(
            chunks_path=paths["chunks_path"],
            chunks_manifest_path=paths["chunks_manifest_path"],
            chunk_config_path=paths["chunk_config_path"],
            metadata_path=paths["metadata_path"],
            text_dir=paths["text_dir"],
            config_path=paths["config_path"],
            index_path=paths["index_path"],
            manifest_path=paths["manifest_path"],
        )
    assert "过期" in str(error.value)
    assert Path(paths["index_path"]).read_bytes() == original_index
    assert Path(paths["manifest_path"]).read_bytes() == original_manifest


def test_bm25_cli_build_search_empty_error_and_phrase_default(tmp_path: Path) -> None:
    texts = {
        "toy-a": ("Doc A", "episodic memory memory\n"),
        "toy-b": ("Doc B", "episodic memory buffer\n"),
        "toy-c": ("Doc C", "reflection tokens\n"),
        "toy-d": ("Doc D", "reflection tokens reflection tokens\n"),
        "toy-e": ("Doc E", "alpha beta gamma\n"),
        "toy-f": ("Doc F", "delta epsilon zeta\n"),
    }
    (
        metadata_path,
        text_dir,
        chunk_config_path,
        chunks_path,
        chunks_manifest_path,
    ) = write_toy_corpus(tmp_path, texts)
    config_path = tmp_path / "bm25.json"
    config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    manifest_path = tmp_path / "index" / "bm25_manifest.json"
    common_args = (
        "--chunks",
        str(chunks_path),
        "--chunks-manifest",
        str(chunks_manifest_path),
        "--chunk-config",
        str(chunk_config_path),
        "--metadata",
        str(metadata_path),
        "--text-dir",
        str(text_dir),
    )

    build = run_cli(
        "index",
        "--method",
        "bm25",
        "--config",
        str(config_path),
        "--index",
        str(index_path),
        "--manifest",
        str(manifest_path),
        *common_args,
    )
    assert build.returncode == 0, build.stderr
    assert "BM25 索引构建完成：6 篇论文，6 块" in build.stdout
    assert "分词器：unicode61" in build.stdout
    assert "查询组合：" in build.stdout
    assert "计分方向：" in build.stdout
    assert "同分规则：score 降序，chunk_id 升序" in build.stdout
    assert "配置指纹：" in build.stdout
    assert "语料指纹：" in build.stdout
    assert "索引指纹：" in build.stdout
    assert index_path.is_file()
    assert manifest_path.is_file()

    search_args = (
        "--config",
        str(config_path),
        "--index",
        str(index_path),
        "--index-manifest",
        str(manifest_path),
        *common_args,
    )
    result = run_cli(
        "search", "episodic memory", "--mode", "bm25", "--limit", "5", *search_args
    )
    assert result.returncode == 0, result.stderr
    assert "BM25 检索：episodic memory" in result.stdout
    assert '词元：episodic, memory' in result.stdout
    assert 'FTS5 查询："episodic" OR "memory"' in result.stdout
    assert "索引指纹：" in result.stdout
    assert "1. score=" in result.stdout
    assert "2. score=" in result.stdout
    assert "chunk_id：toy-a:" in result.stdout
    assert "论文：toy-a（Doc A）" in result.stdout
    assert "toy-a.txt" in result.stdout
    assert "第 1-1 行" in result.stdout
    assert "命中词：episodic, memory" in result.stdout
    assert "正文节选：episodic memory memory" in result.stdout
    assert result.stdout.index("论文：toy-a（Doc A）") < result.stdout.index(
        "论文：toy-b（Doc B）"
    )

    empty = run_cli(
        "search",
        "它怎样判断自己生成得好不好？",
        "--mode",
        "bm25",
        *search_args,
    )
    assert empty.returncode == 0, empty.stderr
    assert "未找到匹配结果：它怎样判断自己生成得好不好？" in empty.stdout
    assert "1. score=" not in empty.stdout

    invalid_query = run_cli(
        "search", "???", "--mode", "bm25", *search_args
    )
    assert invalid_query.returncode != 0
    assert "检索词不能为空" in invalid_query.stderr

    phrase = run_cli("search", "reflection tokens", "--limit", "1")
    assert phrase.returncode == 0, phrase.stderr
    assert "命中句：" in phrase.stdout
    assert "BM25 检索" not in phrase.stdout

    (text_dir / "toy-a.txt").write_text(
        "episodic memory memory changed\n", encoding="utf-8", newline="\n"
    )
    stale = run_cli(
        "search", "memory", "--mode", "bm25", *search_args
    )
    assert stale.returncode != 0
    assert "过期" in stale.stderr
    assert "重建" in stale.stderr


def test_toy_bm25_report_reproduces_hand_calculation_and_rank_change(
    tmp_path: Path,
) -> None:
    from myagent.evaluation.toy_bm25 import build_toy_bm25_report

    report = build_toy_bm25_report()
    assert report["schema_version"] == 1
    assert report["task"] == "D02 T07"
    assert report["formula"]["k1"] == 1.2
    assert report["formula"]["b"] == 0.75
    assert report["formula"]["idf_floor"] == 1e-6
    assert report["corpus_stats"]["before"] == {
        "document_count": 6,
        "total_tokens": 18,
        "avgdl": 3.0,
    }
    assert report["corpus_stats"]["after"] == {
        "document_count": 6,
        "total_tokens": 30,
        "avgdl": 5.0,
    }
    assert report["document_lengths"]["before"]["toy-doc1"] == 3
    assert report["document_lengths"]["after"]["toy-doc1"] == 15

    queries = {item["query"]: item for item in report["queries"]}
    assert list(queries) == ["memory memory", "episodic memory", "reflection tokens"]

    memory = queries["memory memory"]
    assert memory["query_occurrences"] == {"memory": 2}
    assert memory["query_tokens"] == ["memory"]
    assert memory["fts_query"] == '"memory"'
    assert memory["terms"]["memory"]["df"] == 2
    assert memory["terms"]["memory"]["doc_ids"] == ["toy-doc1", "toy-doc2"]
    assert memory["terms"]["memory"]["idf"] == pytest.approx(
        0.5877866649021191, rel=1e-12
    )
    assert memory["before"]["formula_matches_fts5"] is True
    assert memory["after"]["formula_matches_fts5"] is True
    assert [hit["doc_id"] for hit in memory["before"]["hits"]] == [
        "toy-doc1",
        "toy-doc2",
    ]
    assert memory["before"]["hits"][0]["score"] == pytest.approx(
        0.8082066642404138, rel=1e-12
    )
    assert memory["before"]["hits"][0]["term_components"]["memory"][
        "contribution"
    ] == pytest.approx(0.8082066642404138, rel=1e-12)
    assert [hit["doc_id"] for hit in memory["after"]["hits"]] == [
        "toy-doc2",
        "toy-doc1",
    ]
    assert memory["after"]["hits"][0]["score"] == pytest.approx(
        0.7027884036873164, rel=1e-12
    )
    assert memory["after"]["hits"][1]["score"] == pytest.approx(
        0.5172522651138648, rel=1e-12
    )
    assert memory["rank_changes"]["toy-doc1"] == {"before": 1, "after": 2}
    assert memory["rank_changes"]["toy-doc2"] == {"before": 2, "after": 1}

    episodic = queries["episodic memory"]
    assert episodic["terms"]["episodic"]["df"] == 2
    assert episodic["terms"]["memory"]["df"] == 2
    assert [hit["doc_id"] for hit in episodic["before"]["hits"]] == [
        "toy-doc1",
        "toy-doc2",
    ]
    assert episodic["before"]["hits"][0]["score"] == pytest.approx(
        1.3959933291425328, rel=1e-12
    )
    assert [hit["doc_id"] for hit in episodic["after"]["hits"]] == [
        "toy-doc2",
        "toy-doc1",
    ]
    assert episodic["after"]["hits"][0]["score"] == pytest.approx(
        1.4055768073746329, rel=1e-12
    )
    assert episodic["after"]["hits"][1]["score"] == pytest.approx(
        0.8405349308100304, rel=1e-12
    )

    reflection = queries["reflection tokens"]
    assert reflection["terms"]["reflection"]["df"] == 2
    assert reflection["terms"]["tokens"]["df"] == 2
    assert [hit["doc_id"] for hit in reflection["before"]["hits"]] == [
        "toy-doc4",
        "toy-doc3",
    ]
    assert reflection["before"]["hits"][0]["score"] == pytest.approx(
        1.4778636146110424, rel=1e-12
    )
    assert reflection["before"]["hits"][1]["score"] == pytest.approx(
        1.3611901713522758, rel=1e-12
    )
    assert [hit["doc_id"] for hit in reflection["after"]["hits"]] == [
        "toy-doc4",
        "toy-doc3",
    ]
    assert reflection["after"]["hits"][0]["score"] == pytest.approx(
        1.7127558447478968, rel=1e-12
    )
    assert reflection["after"]["hits"][1]["score"] == pytest.approx(
        1.5579887503429661, rel=1e-12
    )
    assert reflection["rank_changes"] == {}

    output_path = tmp_path / "toy.json"
    result = run_cli("bm25-toy", "--output", str(output_path))
    assert result.returncode == 0, result.stderr
    assert "BM25 玩具手算完成" in result.stdout
    assert "memory memory" in result.stdout
    assert output_path.is_file()
    assert output_path.read_text(encoding="utf-8").encode("utf-8") == Path(
        "data/t07_toy_bm25.json"
    ).read_text(encoding="utf-8").encode("utf-8")


def test_project_bm25_index_builds_repeatably_and_ranks_required_queries(
    tmp_path: Path,
) -> None:
    from myagent.retrieval.bm25 import build_bm25_index, search_bm25

    first_index = tmp_path / "first" / "bm25.sqlite"
    first_manifest_path = tmp_path / "first" / "bm25_manifest.json"
    second_index = tmp_path / "second" / "bm25.sqlite"
    second_manifest_path = tmp_path / "second" / "bm25_manifest.json"

    first_manifest = build_bm25_index(
        index_path=first_index, manifest_path=first_manifest_path
    )
    second_manifest = build_bm25_index(
        index_path=second_index, manifest_path=second_manifest_path
    )

    assert first_manifest["corpus"]["chunk_count"] == 2858
    assert first_manifest["corpus"]["paper_count"] == 20
    assert first_manifest["corpus"]["overlap_chars"] == 567600
    assert first_manifest["index"]["row_count"] == 2858
    assert first_manifest["index"]["vocab_size"] > 0
    assert (
        first_manifest["config"]["sha256"]
        == second_manifest["config"]["sha256"]
    )
    assert (
        first_manifest["corpus"]
        == second_manifest["corpus"]
    )
    assert (
        first_manifest["index"]["fingerprint_sha256"]
        == second_manifest["index"]["fingerprint_sha256"]
    )

    connection = sqlite3.connect(first_index)
    assert connection.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM chunks"
    ).fetchone()[0] == 20
    connection.close()

    expected_chunks = {
        "episodic memory": [
            "reflexion:unknown:l746-763:c24800-25800:dfe7daeb71e7",
            "reflexion:4-2-reasoning-hotpotqa:l654-740:c23200-24200:69d0d144d343",
            "reflexion:1-introduction:l237-250:c5600-6600:debcd4c12237",
            "reflexion:4-2-reasoning-hotpotqa:l645-675:c22400-23400:c9840f8d0ea9",
            "reflexion:unknown:l1-37:c0-1000:42acd115d940",
        ],
        "Self-RAG": [
            "selfrag:appendix:l1951-1965:c74400-75400:542e753da885",
            "selfrag:unknown:l1019-1038:c33600-34600:17d964094835",
            "selfrag:unknown:l238-254:c10400-11400:f014798e0025",
            "selfrag:appendix:l1457-1514:c56000-57000:07f1cda5a820",
            "selfrag:1-introduction:l149-166:c5600-6600:3adc3a63897d",
        ],
        "reflection tokens": [
            "selfrag:unknown:l326-344:c14400-15400:32cc404621b0",
            "selfrag:1-introduction:l164-175:c6400-7400:8799f40b7df8",
            "selfrag:1-introduction:l43-54:c2400-3400:08b76f6aca88",
            "selfrag:3-2-2-training-the-generator-model:l438-460:c19200-20200:a7df31777544",
            "selfrag:abstract:l20-33:c800-1800:a5e6d8fc7831",
        ],
        "它怎样判断自己生成得好不好？": [],
    }
    for query, expected in expected_chunks.items():
        first = search_bm25(
            query,
            limit=5,
            index_path=first_index,
            manifest_path=first_manifest_path,
        )
        second = search_bm25(
            query,
            limit=5,
            index_path=second_index,
            manifest_path=second_manifest_path,
        )
        assert [hit["chunk_id"] for hit in first["hits"]] == expected
        assert [hit["chunk_id"] for hit in first["hits"]] == [
            hit["chunk_id"] for hit in second["hits"]
        ]
        assert [hit["score"] for hit in first["hits"]] == pytest.approx(
            [hit["score"] for hit in second["hits"]], rel=1e-12
        )

    committed_manifest = json.loads(
        Path("corpus/bm25_manifest.json").read_text(encoding="utf-8")
    )
    assert committed_manifest["corpus"] == first_manifest["corpus"]
    assert (
        committed_manifest["index"]["fingerprint_sha256"]
        == first_manifest["index"]["fingerprint_sha256"]
    )
    default_result = search_bm25("episodic memory", limit=5)
    assert [hit["chunk_id"] for hit in default_result["hits"]] == expected_chunks[
        "episodic memory"
    ]
