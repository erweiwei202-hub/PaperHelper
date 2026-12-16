"""论文语料校验与开发/验证划分。"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_PATH = PROJECT_ROOT / "reference" / "corpus" / "papers_meta.jsonl"
DEFAULT_TEXT_DIR = PROJECT_ROOT / "reference" / "corpus" / "papers" / "text"
DEFAULT_PDF_DIR = PROJECT_ROOT / "reference" / "corpus" / "papers" / "pdf"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_manifest.json"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "data" / "split.json"
SPLIT_SEED = 20261117
DEV_PAPER_COUNT = 10


def load_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line_number, line in enumerate(
        Path(metadata_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"元数据第 {line_number} 行不是合法 JSON：{error.msg}") from error
        if not isinstance(record, dict) or not str(record.get("paper_id", "")).strip():
            raise ValueError(f"元数据第 {line_number} 行缺少 paper_id")
        records.append(record)
    return records


def write_json(path: Path, payload: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def verify_corpus(
    metadata_path: Path = DEFAULT_METADATA_PATH,
    text_dir: Path = DEFAULT_TEXT_DIR,
    pdf_dir: Path = DEFAULT_PDF_DIR,
) -> dict[str, object]:
    records = load_metadata(metadata_path)
    paper_ids = [str(record["paper_id"]) for record in records]
    duplicates = sorted(
        paper_id for paper_id, count in Counter(paper_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"语料校验失败：元数据存在重复论文 ID：{', '.join(duplicates)}")

    text_root = Path(text_dir)
    pdf_root = Path(pdf_dir)
    if not text_root.is_dir():
        raise FileNotFoundError(f"TXT 目录不存在：{text_root}")
    if not pdf_root.is_dir():
        raise FileNotFoundError(f"PDF 目录不存在：{pdf_root}")

    metadata_ids = set(paper_ids)
    text_ids = {path.stem for path in text_root.glob("*.txt")}
    pdf_ids = {path.stem for path in pdf_root.glob("*.pdf")}
    problems: list[str] = []
    for label, found_ids in (("TXT", text_ids), ("PDF", pdf_ids)):
        missing = sorted(metadata_ids - found_ids)
        extra = sorted(found_ids - metadata_ids)
        if missing:
            problems.append(f"缺少 {label}：{', '.join(missing)}")
        if extra:
            problems.append(f"{label} 中存在元数据未列出的论文 ID：{', '.join(extra)}")
    if problems:
        raise ValueError("语料校验失败：" + "；".join(problems))
    if len(metadata_ids) != 20:
        raise ValueError(f"语料校验失败：应有 20 篇论文，实际为 {len(metadata_ids)} 篇")

    sorted_records = sorted(records, key=lambda record: str(record["paper_id"]))
    papers: list[dict[str, object]] = []
    checksum_problems: list[str] = []

    for record in sorted_records:
        paper_id = str(record["paper_id"])
        txt_path = text_root / f"{paper_id}.txt"
        pdf_path = pdf_root / f"{paper_id}.pdf"
        text = txt_path.read_text(encoding="utf-8")
        pdf_bytes = pdf_path.read_bytes()
        text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        if record.get("text_chars") != len(text):
            checksum_problems.append(
                f"论文 {paper_id} 的 TXT 字符数不匹配："
                f"元数据 {record.get('text_chars')}，实际 {len(text)}"
            )
        if record.get("text_sha256") != text_sha256:
            checksum_problems.append(
                f"论文 {paper_id} 的 TXT 校验值不匹配："
                f"元数据 {record.get('text_sha256')}，实际 {text_sha256}"
            )
        if record.get("pdf_sha256") != pdf_sha256:
            checksum_problems.append(
                f"论文 {paper_id} 的 PDF 校验值不匹配："
                f"元数据 {record.get('pdf_sha256')}，实际 {pdf_sha256}"
            )
        papers.append(
            {
                "paper_id": paper_id,
                "title": record.get("title", ""),
                "venue": record.get("venue", ""),
                "publication_type": record.get("publication_type", ""),
                "published": record.get("published", ""),
                "publication_date_precision": record.get("publication_date_precision", ""),
                "text_version": record.get("text_version", ""),
                "source_url": record.get("source_url", ""),
                "pdf_url": record.get("pdf_url", ""),
                "doi": record.get("doi"),
                "preprint_url": record.get("preprint_url"),
                "pages": record.get("pages"),
                "authors": record.get("authors", []),
                "text": {
                    "path": display_path(txt_path),
                    "chars": len(text),
                    "sha256": text_sha256,
                },
                "pdf": {
                    "path": display_path(pdf_path),
                    "bytes": len(pdf_bytes),
                    "sha256": pdf_sha256,
                },
            }
        )
    if checksum_problems:
        raise ValueError("语料校验失败：" + "；".join(checksum_problems))

    metadata_text = Path(metadata_path).read_text(encoding="utf-8")
    return {
        "schema_version": 1,
        "metadata": {
            "path": display_path(metadata_path),
            "sha256": hashlib.sha256(metadata_text.encode("utf-8")).hexdigest(),
            "record_count": len(sorted_records),
        },
        "directories": {
            "text": display_path(text_dir),
            "pdf": display_path(pdf_dir),
        },
        "papers": papers,
    }


def split_paper_ids(
    paper_ids: Iterable[str],
    *,
    seed: int = SPLIT_SEED,
    dev_count: int = DEV_PAPER_COUNT,
) -> dict[str, object]:
    ids = sorted(paper_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("论文 ID 不能重复")
    if dev_count < 1 or dev_count >= len(ids):
        raise ValueError("开发集数量必须大于 0 且小于论文总数")

    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    return {
        "schema_version": 1,
        "seed": seed,
        "method": "random.Random(seed).shuffle(sorted(paper_ids))",
        "dev": shuffled[:dev_count],
        "val": shuffled[dev_count:],
    }


def display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)
