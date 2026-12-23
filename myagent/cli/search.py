"""论文检索命令。"""

from __future__ import annotations

import sqlite3
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any

from myagent.corpus.chunking import DEFAULT_CONFIG_PATH
from myagent.corpus.chunk_store import DEFAULT_CHUNKS_PATH, DEFAULT_STORE_MANIFEST_PATH
from myagent.corpus.loader import DEFAULT_METADATA_PATH, DEFAULT_TEXT_DIR, PROJECT_ROOT
from myagent.evaluation.facet_eval import inspect_question
from myagent.retrieval.bge import MODEL_DIR
from myagent.retrieval.bm25 import (
    DEFAULT_BM25_CONFIG_PATH,
    DEFAULT_BM25_INDEX_PATH,
    DEFAULT_BM25_MANIFEST_PATH,
    build_bm25_index,
    format_bm25_results,
    search_bm25,
)
from myagent.retrieval.search import DEFAULT_CORPUS_DIR, format_hits, search_papers


def register_parsers(
    commands: Any,
    positive_integer: Any,
    non_negative_integer: Any,
) -> None:
    evidence = commands.add_parser("check-evidence", help="核对检索题的原文与证据块")
    evidence.add_argument("question", type=Path, help="单题 JSON 路径")

    command = commands.add_parser("search", help="检索论文原文和证据块")
    command.add_argument("query", help="短语或检索问题")
    command.add_argument(
        "--mode",
        choices=("phrase", "bm25", "dense", "hybrid"),
        default="phrase",
        help="检索方法",
    )
    command.add_argument("--limit", type=positive_integer, default=None, help="返回条数")
    command.add_argument(
        "--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR, help="论文 TXT 目录"
    )
    command.add_argument(
        "--context",
        type=non_negative_integer,
        default=3,
        help="命中句前后展示行数",
    )
    command.add_argument(
        "--config", type=Path, default=DEFAULT_BM25_CONFIG_PATH, help="BM25 配置"
    )
    command.add_argument(
        "--index", type=Path, default=DEFAULT_BM25_INDEX_PATH, help="BM25 索引"
    )
    command.add_argument(
        "--index-manifest",
        type=Path,
        default=DEFAULT_BM25_MANIFEST_PATH,
        help="BM25 索引清单",
    )
    command.add_argument(
        "--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="文本块路径"
    )
    command.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
        help="文本块清单",
    )
    command.add_argument(
        "--chunk-config", type=Path, default=DEFAULT_CONFIG_PATH, help="分块配置"
    )
    command.add_argument(
        "--metadata", type=Path, default=DEFAULT_METADATA_PATH, help="论文元数据"
    )
    command.add_argument(
        "--text-dir", type=Path, default=DEFAULT_TEXT_DIR, help="论文原文目录"
    )
    command.add_argument(
        "--dense-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "dense",
        help="FAISS 向量索引目录",
    )
    command.add_argument(
        "--model-dir", type=Path, default=MODEL_DIR, help="BGE-M3 模型目录"
    )

    index = commands.add_parser("index", help="构建 BM25 或 BGE-M3 向量索引")
    index.add_argument("--method", choices=("bm25", "dense"), required=True)
    index.add_argument("--config", type=Path, default=DEFAULT_BM25_CONFIG_PATH)
    index.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    index.add_argument(
        "--chunks-manifest",
        type=Path,
        default=DEFAULT_STORE_MANIFEST_PATH,
    )
    index.add_argument("--chunk-config", type=Path, default=DEFAULT_CONFIG_PATH)
    index.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    index.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    index.add_argument("--index", type=Path, default=DEFAULT_BM25_INDEX_PATH)
    index.add_argument("--manifest", type=Path, default=DEFAULT_BM25_MANIFEST_PATH)
    index.add_argument(
        "--dense-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "dense",
    )
    index.add_argument("--model-dir", type=Path, default=MODEL_DIR)


def _store_options(args: Namespace) -> dict[str, Any]:
    return {
        "chunks_path": args.chunks,
        "manifest_path": args.chunks_manifest,
        "config_path": args.chunk_config,
        "metadata_path": args.metadata,
        "text_dir": args.text_dir,
    }


def _run_vector_search(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.retrieval.hybrid import CANDIDATES, PaperRetriever

    limit = args.limit or 5
    if limit > CANDIDATES:
        parser.error(f"向量与混合检索最多返回 {CANDIDATES} 个候选")
    bm25_options = None
    if args.mode == "hybrid":
        bm25_options = {
            "index_path": args.index,
            "manifest_path": args.index_manifest,
            "config_path": args.config,
        }
    try:
        retriever = PaperRetriever(
            args.dense_dir, _store_options(args), model_dir=args.model_dir
        )
        result = retriever.search_timed(args.query, bm25_options=bm25_options)
        hits = result["hits"]
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error) as error:
        parser.error(str(error))
    print(f"{args.mode} 检索：{args.query}")
    timings = result["timings"]
    labels = (
        ("query_tokenize_ms", "查询分词"),
        ("query_encode_ms", "查询编码"),
        ("dense_search_ms", "FAISS 搜索"),
        ("bm25_search_ms", "BM25 搜索"),
        ("fusion_ms", "RRF 融合"),
        ("total_query_ms", "总计"),
    )
    print(
        "在线耗时："
        + "，".join(f"{label} {timings[key]:.3f} ms" for key, label in labels if key in timings)
    )
    if args.mode == "hybrid":
        print(f"执行状态：{result.get('status', 'unknown')}")
        for source in ("bm25", "dense"):
            item = result.get("channel_status", {}).get(source, {})
            line = f"  通道 {source}：{item.get('status', 'unknown')}"
            if item.get("candidate_count") is not None:
                line += f"，候选 {item['candidate_count']}"
            if item.get("error"):
                line += f"，错误：{item['error']}"
            print(line)
        fusion = result.get("fusion", {})
        print(
            f"RRF：k={fusion.get('rrf_k', 60)}，"
            f"完整并集 {len(fusion.get('union', []))} 块，"
            f"保留前20 {len(fusion.get('top20', []))} 块，"
            f"截断 {len(fusion.get('truncated', []))} 块；"
            f"同分规则：{fusion.get('tie_breaking', '')}"
        )
    for hit in hits[:limit]:
        if args.mode == "hybrid":
            ranks = hit.get("channel_ranks", {})
            contributions = hit.get("channel_contributions", {})
            detail = "，".join(
                (
                    f"{source} 第 {ranks[source]} 名（贡献 {contributions[source]:.9f}）"
                    if ranks.get(source) is not None
                    else f"{source} 缺席（贡献 0）"
                )
                for source in ("dense", "bm25")
            )
            print(f"{hit['rank']}. RRF={hit['fusion_score']:.9f}（{detail}）")
        else:
            ranks = "，".join(
                f"{source} 第 {rank} 名" for source, rank in hit["ranks"].items()
            )
            print(f"{hit['rank']}. score={hit['score']:.6f}（{ranks}）")
        print(f"   chunk_id：{hit['chunk_id']}")
        print(f"   {hit['paper_id']} 第 {hit['line_start']}-{hit['line_end']} 行")
        print(f"   {hit['text'][:320]}")
    return 0


def _run_bm25_search(args: Namespace, parser: ArgumentParser) -> int:
    try:
        result = search_bm25(
            args.query,
            limit=args.limit,
            config_path=args.config,
            index_path=args.index,
            manifest_path=args.index_manifest,
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            chunk_config_path=args.chunk_config,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(format_bm25_results(result))
    return 0


def _run_index(args: Namespace, parser: ArgumentParser) -> int:
    from myagent.corpus.loader import display_path
    from myagent.retrieval.vector_store import build_index

    if args.method == "dense":
        try:
            report = build_index(
                args.dense_dir, _store_options(args), model_dir=args.model_dir
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.error(str(error))
        index = report["index"]
        timings = report["timings"]
        truncation = report["truncation"]
        checkpoint = report["checkpoint"]
        print(
            f"Dense 索引构建完成：{report['chunk_count']} × "
            f"{index['dimension']}，FAISS IndexFlatIP"
        )
        print(
            f"索引文件：{display_path(Path(index['path']))}"
            f"（{index['file_bytes']} 字节；"
            f"向量 {index['vector_bytes']} 字节）"
        )
        print(f"版本指纹：{report['version_sha256']}")
        print(
            "耗时："
            f"快照 {timings['snapshot_seconds']:.3f} 秒，"
            f"模型加载 {timings['model_load_seconds']:.3f} 秒，"
            f"编码 {timings['encode_seconds']:.3f} 秒，"
            f"建索引 {timings['index_build_seconds']:.3f} 秒，"
            f"发布 {timings['publish_seconds']:.3f} 秒，"
            f"总计 {timings['total_seconds']:.3f} 秒"
        )
        print(
            f"输入：最长 {truncation['max_observed_tokens']} tokens，"
            f"上限 {truncation['max_length']}，"
            f"截断 {truncation['truncated_count']} 块"
        )
        print(
            f"检查点：{checkpoint['batch_count']} 批，"
            f"本次编码 {checkpoint['encoded_chunks']} 块，"
            f"复用 {checkpoint['reused_chunks']} 块"
        )
        print(
            "资源：峰值常驻内存 "
            f"{report['resources']['peak_working_set_bytes'] / (1024 * 1024):.1f} MiB"
        )
        return 0
    try:
        manifest = build_bm25_index(
            chunks_path=args.chunks,
            chunks_manifest_path=args.chunks_manifest,
            chunk_config_path=args.chunk_config,
            metadata_path=args.metadata,
            text_dir=args.text_dir,
            config_path=args.config,
            index_path=args.index,
            manifest_path=args.manifest,
        )
    except (
        FileNotFoundError,
        KeyError,
        TypeError,
        ValueError,
        sqlite3.Error,
    ) as error:
        parser.error(str(error))
    config = manifest["config"]
    corpus = manifest["corpus"]
    index = manifest["index"]
    tokenizer = config["tokenizer"]
    print(
        f"BM25 索引构建完成：{corpus['paper_count']} 篇论文，"
        f"{index['row_count']} 块"
    )
    print(
        f"索引文件：{display_path(args.index)}"
        f"（{index['index_size_bytes']} 字节）"
    )
    print(f"清单文件：{display_path(args.manifest)}")
    print(
        f"分词器：{tokenizer['fts5']}"
        f"（remove_diacritics={tokenizer['remove_diacritics']}）"
    )
    print("查询组合：去重词元逐个加双引号，以 OR 连接")
    print(
        "计分方向：SQLite bm25() 为负值且越小越相关；"
        "对外 score=-bm25()，越大越相关"
    )
    print("同分规则：score 降序，chunk_id 升序")
    print(f"配置指纹：{config['sha256']}")
    print(f"语料指纹：{corpus['corpus_fingerprint_sha256']}")
    print(f"块文件指纹：{corpus['chunks_sha256']}")
    print(f"索引指纹：{index['fingerprint_sha256']}")
    return 0


def run(args: Namespace, parser: ArgumentParser) -> int:
    if args.command == "index":
        return _run_index(args, parser)
    if args.command == "check-evidence":
        try:
            inspect_question(args.question)
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        return 0
    if args.mode in ("dense", "hybrid"):
        return _run_vector_search(args, parser)
    if args.mode == "bm25":
        return _run_bm25_search(args, parser)
    try:
        hits = search_papers(
            args.query,
            corpus_dir=args.corpus_dir,
            limit=10 if args.limit is None else args.limit,
            context_lines=args.context,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(format_hits(args.query, hits))
    return 0
