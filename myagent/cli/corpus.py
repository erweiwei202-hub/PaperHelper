"""语料、分块与 BM25 教学命令。"""

from __future__ import annotations

import hashlib
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any

from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
    build_chunk_store,
    check_chunk_store,
    lookup_chunk,
)
from myagent.corpus.chunking import DEFAULT_CONFIG_PATH
from myagent.corpus.compare import (
    DEFAULT_FACTS_PATH,
    DEFAULT_REPORT_PATH,
    run_chunk_comparison,
)
from myagent.corpus.loader import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_PDF_DIR,
    DEFAULT_SPLIT_PATH,
    DEFAULT_TEXT_DIR,
    display_path,
    split_paper_ids,
    verify_corpus,
    write_json,
)
from myagent.retrieval.bm25 import DEFAULT_BM25_CONFIG_PATH
from myagent.retrieval.toy_bm25 import DEFAULT_TOY_REPORT_PATH, build_toy_bm25_report


def _add_chunk_store_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--metadata", type=Path, default=DEFAULT_METADATA_PATH, help="论文元数据路径"
    )
    parser.add_argument(
        "--text-dir", type=Path, default=DEFAULT_TEXT_DIR, help="论文 TXT 目录"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="分块配置路径"
    )
    parser.add_argument(
        "--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="块文件路径"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="块库清单路径",
    )


def register_parsers(commands: Any) -> None:
    toy = commands.add_parser(
        "bm25-toy", help="运行六文档 BM25 手算并显示加长文档前后的排名变化"
    )
    toy.add_argument("--config", type=Path, default=DEFAULT_BM25_CONFIG_PATH)
    toy.add_argument("--output", type=Path, default=DEFAULT_TOY_REPORT_PATH)

    corpus = commands.add_parser("corpus", help="校验论文语料并生成开发/验证划分")
    corpus.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    corpus.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    corpus.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    corpus.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_PATH)
    corpus.add_argument("--split-out", type=Path, default=DEFAULT_SPLIT_PATH)

    compare = commands.add_parser(
        "chunk-compare", help="比较段落拼接与滑窗分块并生成完整度报告"
    )
    compare.add_argument("--facts", type=Path, default=DEFAULT_FACTS_PATH)
    compare.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    compare.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    compare.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    compare.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)

    chunks = commands.add_parser(
        "chunks", help="构建、校验和按块 ID 回查带原始位置的论文块库"
    )
    actions = chunks.add_subparsers(dest="chunks_action", required=True)
    for name, help_text in (
        ("build", "按分块配置构建论文块库"),
        ("check", "校验块库完整性、指纹与过期状态"),
    ):
        child = actions.add_parser(name, help=help_text)
        _add_chunk_store_arguments(child)
    get = actions.add_parser("get", help="按稳定块 ID 回查正文和原始 TXT 行")
    get.add_argument("chunk_id")
    get.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    get.add_argument(
        "--manifest", type=Path, default=DEFAULT_STORE_MANIFEST_PATH
    )


def _run_bm25_toy(args: Namespace, parser: ArgumentParser) -> int:
    try:
        report = build_toy_bm25_report(config_path=args.config)
        write_json(args.output, report)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    stats = report["corpus_stats"]
    print(
        "BM25 玩具手算完成：6 篇文档，"
        f"k1={report['formula']['k1']}，b={report['formula']['b']}，"
        f"idf_floor={report['formula']['idf_floor']}"
    )
    print(
        f"文档长度：加长前 avgdl={stats['before']['avgdl']:.6f}；"
        f"加长后 toy-doc1 3→15 词，avgdl={stats['after']['avgdl']:.6f}"
    )
    for query in report["queries"]:
        before = " > ".join(hit["doc_id"] for hit in query["before"]["hits"])
        after = " > ".join(hit["doc_id"] for hit in query["after"]["hits"])
        changes = query["rank_changes"]
        change_text = (
            "，".join(
                f"{doc_id}: {change['before']}→{change['after']}"
                for doc_id, change in changes.items()
            )
            if changes
            else "名次不变"
        )
        print(f"{query['query']}：加长前 {before}；加长后 {after}；{change_text}")
    print(f"报告已写入：{display_path(args.output)}")
    return 0


def _run_corpus(args: Namespace, parser: ArgumentParser) -> int:
    try:
        manifest = verify_corpus(args.metadata, args.text_dir, args.pdf_dir)
        paper_ids = [str(paper["paper_id"]) for paper in manifest["papers"]]
        split = split_paper_ids(paper_ids)
        write_json(args.manifest_out, manifest)
        write_json(args.split_out, split)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"语料校验通过：{len(manifest['papers'])} 篇论文")
    print(f"清单已写入：{display_path(args.manifest_out)}")
    print(f"划分已写入：{display_path(args.split_out)}（seed={split['seed']}）")
    print(f"开发集（{len(split['dev'])} 篇）：{', '.join(split['dev'])}")
    print(f"验证集（{len(split['val'])} 篇）：{', '.join(split['val'])}")
    return 0


def _run_chunk_compare(args: Namespace, parser: ArgumentParser) -> int:
    try:
        report = run_chunk_comparison(
            facts_path=args.facts,
            config_path=args.config,
            split_path=args.split,
            output_path=args.output,
            text_dir=args.text_dir,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    methods = report["summary"]["methods"]
    paragraph = methods["paragraph"]
    window_policy = report["window_policy"]
    window = methods[window_policy["policy_id"]]
    label = f"{window_policy['window_size']}/{window_policy['overlap']}"
    chosen = report["chosen_policy"]
    option = chosen.get("selected_option")
    chosen_label = chosen["policy_id"] + (f"（方案 {option}）" if option else "")
    print(f"对照事实数：{report['summary']['fact_count']}（开发集）")
    print(
        f"段落拼接：完整 {paragraph['complete_facts']}/{paragraph['total_facts']}，"
        f"额外重复块 {paragraph['extra_duplicate_blocks']}"
    )
    print(
        f"滑窗 {label}：完整 {window['complete_facts']}/{window['total_facts']}，"
        f"额外重复块 {window['extra_duplicate_blocks']}"
    )
    print(f"已选择策略：{chosen_label}")
    print(f"对照报告已写入：{display_path(args.output)}")
    return 0


def _run_chunk_store(args: Namespace, parser: ArgumentParser) -> int:
    if args.chunks_action == "build":
        try:
            manifest = build_chunk_store(
                metadata_path=args.metadata,
                text_dir=args.text_dir,
                config_path=args.config,
                chunks_path=args.chunks,
                manifest_path=args.manifest,
            )
            manifest_text = Path(args.manifest).read_text(encoding="utf-8")
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        manifest_sha256 = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        policy = manifest["policy"]
        store = manifest["store"]
        print(
            f"块库构建完成：{manifest['corpus']['paper_count']} 篇论文，"
            f"{store['chunk_count']} 块"
        )
        print(
            f"块文件：{display_path(args.chunks)}"
            f"（sha256={store['chunks_sha256']}）"
        )
        print(
            f"清单文件：{display_path(args.manifest)}"
            f"（sha256={manifest_sha256}）"
        )
        print(
            f"分块策略：{policy['policy_id']}（{policy['window_size']}/"
            f"{policy['overlap']}，step={policy['step']}）"
        )
        print(f"配置指纹：{policy['config_sha256']}")
        print(f"语料指纹：{manifest['corpus']['fingerprint_sha256']}")
        print(
            f"论文覆盖：{store['paper_count_with_chunks']}/"
            f"{manifest['corpus']['paper_count']} 篇有块；"
            f"未知章节块 {store['unknown_section_chunks']}"
            f"（跨章节 {store['cross_section_chunks']}）"
        )
        return 0
    if args.chunks_action == "check":
        try:
            summary = check_chunk_store(
                chunks_path=args.chunks,
                manifest_path=args.manifest,
                metadata_path=args.metadata,
                text_dir=args.text_dir,
                config_path=args.config,
            )
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(
            f"块库校验通过：{summary['paper_count']} 篇论文，"
            f"{summary['chunk_count']} 块（所有论文均有块）"
        )
        print(f"分块策略：{summary['policy_id']}")
        print("块 ID 唯一且与内容一致")
        print(f"配置指纹一致：{summary['config_sha256']}")
        print(f"语料指纹一致：{summary['corpus_fingerprint_sha256']}")
        print(f"块文件摘要一致：{summary['chunks_sha256']}")
        print(
            f"块长范围：{summary['chunk_chars_min']}～{summary['chunk_chars_max']} 字符；"
            f"未知章节块 {summary['unknown_section_chunks']}"
            f"（跨章节 {summary['cross_section_chunks']}）"
        )
        return 0
    if args.chunks_action == "get":
        try:
            result = lookup_chunk(
                args.chunk_id, chunks_path=args.chunks, manifest_path=args.manifest
            )
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        chunk = result["chunk"]
        heading_line = chunk.get("section_heading_line")
        section = (
            f"{chunk['section']}（无可靠标题行）"
            if heading_line is None
            else f"{chunk['section']}（标题行 {heading_line}）"
        )
        print(f"块 ID：{chunk['chunk_id']}")
        print(f"论文：{chunk['paper_id']}（{chunk['title']}）")
        print(f"章节：{section}")
        print(
            f"原始行号：{chunk['line_start']}-{chunk['line_end']}；"
            f"清洗文本偏移：{chunk['char_start']}-{chunk['char_end']}"
        )
        print(f"来源 TXT：{result['source_path']}")
        print("正文：")
        print(chunk["text"])
        print(f"原文对应行（第 {chunk['line_start']}-{chunk['line_end']} 行）：")
        for item in result["source_lines"]:
            print(f"  {item['line']} | {item['text']}")
        return 0
    parser.error(f"未知 chunks 子命令：{args.chunks_action}")
    return 2


def run(args: Namespace, parser: ArgumentParser) -> int:
    if args.command == "bm25-toy":
        return _run_bm25_toy(args, parser)
    if args.command == "corpus":
        return _run_corpus(args, parser)
    if args.command == "chunk-compare":
        return _run_chunk_compare(args, parser)
    return _run_chunk_store(args, parser)
