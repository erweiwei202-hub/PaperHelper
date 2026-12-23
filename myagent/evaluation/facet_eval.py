"""将原文证据映射到当前块库，并对已复核的候选排名计分。"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from myagent.corpus.chunk_store import check_chunk_store, load_chunk_records
from myagent.corpus.chunking import clean_fragment
from myagent.corpus import DEFAULT_TEXT_DIR


def map_evidence(
    question: dict,
    chunks: Sequence[dict],
    text_dir: Path = DEFAULT_TEXT_DIR,
) -> dict[str, set[str]]:
    """仅返回已有原文支持的映射，其余块留给候选池复核。"""
    text_dir = Path(text_dir)
    mapped: dict[str, set[str]] = {}
    sources = {}
    for paper in question["paper_ids"]:
        if not paper or Path(paper).name != paper:
            raise ValueError("论文 ID 无效")
        path = text_dir / f"{paper}.txt"
        sources[paper] = path.read_text(encoding="utf-8").splitlines()

    for item in question["evidence"]:
        paper = item["paper_id"]
        start, end = item["start_line"], item["end_line"]
        lines = sources[paper]
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"{paper} 原文行号越界")
        quote = item["quote"]
        if not quote.strip() or quote not in "\n".join(lines[start - 1:end]):
            raise ValueError(f"{paper} 第 {start}～{end} 行与摘录不符")
        facets = set(item["facets"])
        if not facets or not facets.issubset(question["facets"]):
            raise ValueError("证据关联的要点无效")
        text = clean_fragment(quote)
        matches = [
            chunk["chunk_id"] for chunk in chunks
            if chunk["paper_id"] == paper
            and chunk["line_start"] <= start and chunk["line_end"] >= end
            and text in chunk["text"]
        ]
        if not matches:
            raise ValueError(f"{paper} 第 {start}～{end} 行没有完整映射，请检查截断")
        for chunk_id in matches:
            mapped.setdefault(chunk_id, set()).update(facets)
    missing = set(question["facets"]).difference(*mapped.values())
    if missing or not mapped:
        raise ValueError(f"缺少原文证据的要点：{sorted(missing)}")
    return mapped


def score_ranking(
    required: set[str],
    pool: Mapping[str, set[str]],
    candidates: Sequence[str],
    final: Sequence[str],
) -> dict[str, float]:
    """候选按前 20 计分，重排后按前 5 计分。空集合表示已审无关。"""
    if not required or any(not covered <= required for covered in pool.values()):
        raise ValueError("必需要点为空或候选池含有未知要点")
    if len(candidates) > 20 or len(final) > 5:
        raise ValueError("候选最多 20 块，最终最多 5 块")
    if len(set(candidates)) != len(candidates) or len(set(final)) != len(final):
        raise ValueError("排名中的块 ID 不能重复")
    if not set(final).issubset(candidates):
        raise ValueError("最终排名中有候选集以外的块")
    pending = set(candidates).difference(pool)
    if pending:
        raise ValueError(f"有 {len(pending)} 个候选块待审")

    def recall(ids: Sequence[str]) -> float:
        covered = set().union(*(pool[key] for key in ids))
        return len(covered) / len(required)

    def dcg(gains: Sequence[float]) -> float:
        return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))

    gains = {key: len(covered) / len(required) for key, covered in pool.items()}
    ideal = dcg(sorted(gains.values(), reverse=True)[:5])
    if not ideal:
        raise ValueError("候选池缺少可用于计算理想排序的正例")
    final_recall = recall(final)
    return {
        "facet_recall_at_20": recall(candidates),
        "facet_recall_at_5": final_recall,
        "complete_evidence_hit_at_5": float(final_recall == 1),
        "ndcg_at_5": dcg([gains[key] for key in final]) / ideal,
    }


def inspect_question(path: Path) -> None:
    question = json.loads(path.read_text(encoding="utf-8"))
    store = check_chunk_store()
    if question["corpus_fingerprint"] != store["corpus_fingerprint_sha256"]:
        raise ValueError("标注与当前语料版本不一致")
    mapped = map_evidence(question, load_chunk_records())
    print(question["id"], question["question"])
    print(f"{len(question['evidence'])} 处原文，{len(mapped)} 个块，{question['annotation']['status']}")
    for key, facets in mapped.items():
        print(key, sorted(facets), len(facets) / len(question["facets"]))
