import copy
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pytest


def build_toy_store(tmp_path: Path) -> dict[str, Path]:
    from myagent.chunk_store import build_chunk_store

    metadata_path = tmp_path / "papers_meta.jsonl"
    metadata_path.write_text(
        "\n".join(
            json.dumps({"paper_id": paper_id, "title": title}, ensure_ascii=False)
            for paper_id, title in (
                ("selfrag", "Self-RAG: Learning to Retrieve, Generate, and Critique"),
                ("reflexion", "Reflexion: Language Agents with Verbal Reinforcement Learning"),
            )
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    for paper_id in ("selfrag", "reflexion"):
        lines = [
            f"{paper_id} line {line:02d}: "
            + ("retrieval reflection evidence segment " * 5)
            for line in range(1, 31)
        ]
        (text_dir / f"{paper_id}.txt").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    chunk_config_path = tmp_path / "chunking.json"
    chunk_config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "window_200_50",
                "method": "window",
                "window_size": 200,
                "overlap": 50,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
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
    return {
        "metadata_path": metadata_path,
        "text_dir": text_dir,
        "chunk_config_path": chunk_config_path,
        "chunks_path": chunks_path,
        "chunks_manifest_path": chunks_manifest_path,
    }


def toy_candidates(store: dict[str, Path]) -> list[dict[str, Any]]:
    from myagent.chunk_store import load_chunk_records

    records = load_chunk_records(store["chunks_path"])
    by_paper = {
        paper_id: [
            record for record in records if record["paper_id"] == paper_id
        ]
        for paper_id in ("selfrag", "reflexion")
    }
    selected = by_paper["selfrag"][:10] + by_paper["reflexion"][:10]
    hits: list[dict[str, Any]] = []
    for rank, record in enumerate(selected, start=1):
        hits.append(
            {
                "rank": rank,
                "score": round(1.0 - rank * 0.01, 6),
                "chunk_id": record["chunk_id"],
                "paper_id": record["paper_id"],
                "title": record["title"],
                "section": record["section"],
                "line_start": record["line_start"],
                "line_end": record["line_end"],
                "text": record["text"],
                "text_sha256": record["text_sha256"],
                "text_chars": len(record["text"]),
                "source_path": (
                    f"reference/corpus/papers/text/{record['paper_id']}.txt"
                ),
                "ranks": {"dense": rank},
                "channel_ranks": {"dense": rank, "bm25": None},
            }
        )
    return hits


class ToyDenseRetriever:
    def __init__(self, batches: Sequence[Sequence[dict[str, Any]]]) -> None:
        self.batches = [copy.deepcopy(list(batch)) for batch in batches]
        self.calls: list[dict[str, Any]] = []
        self.corpus = "f" * 64
        self.version = {"chunks": "a" * 64, "chunk_config": "b" * 64}

    def search_timed(
        self, query: str, *, bm25_options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            {"query": query, "bm25_options": copy.deepcopy(bm25_options)}
        )
        if not self.batches:
            raise RuntimeError("ToyDenseRetriever 没有剩余批次")
        hits = self.batches.pop(0)
        return {
            "hits": copy.deepcopy(hits),
            "status": "completed" if hits else "completed_empty",
            "timings": {
                "query_tokenize_ms": 0.5,
                "query_encode_ms": 1.25,
                "dense_search_ms": 0.75,
                "total_query_ms": 2.5,
            },
        }


class ToyReranker:
    identity = {
        "model": "toy-reranker",
        "precision": "int8",
        "max_length": 1024,
        "batch_size": 1,
        "threads": 4,
        "score_semantics": "raw logits; higher is more relevant",
    }

    def __init__(
        self,
        scoring: Sequence[Mapping[str, float] | Callable[..., list[float]]],
    ) -> None:
        self.scoring = list(scoring)
        self.calls: list[list[dict[str, Any]]] = []

    def score_pairs(
        self, pairs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(pairs))
        if not self.scoring:
            raise RuntimeError("ToyReranker 没有剩余打分规则")
        rule = self.scoring.pop(0)
        if callable(rule):
            scores = [float(value) for value in rule(pairs)]
        else:
            scores = [
                float(rule.get(pair["chunk_id"], -1000.0 - position))
                for position, pair in enumerate(pairs)
            ]
        return {
            "scores": scores,
            "actual_max_length": 128,
            "truncated_count": 0,
        }


class SequenceModel:
    def __init__(self, responses: dict[str, list[Any]]) -> None:
        self.responses = {
            stage: list(items) for stage, items in responses.items()
        }
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self, messages: list[dict[str, Any]], *, stage: str
    ) -> Any:
        from myagent.client import ModelResult

        self.calls.append(
            {"stage": stage, "messages": copy.deepcopy(messages)}
        )
        response = self.responses[stage].pop(0)
        if callable(response):
            response = response(messages)
        return ModelResult(
            stage=stage,
            ok=True,
            content=response,
            model="fake-model",
            usage={
                "available": True,
                "input_tokens": 11 if stage == "NLU" else 101,
                "output_tokens": 3 if stage == "NLU" else 17,
                "total_tokens": 14 if stage == "NLU" else 118,
            },
            elapsed_ms=12.5 if stage == "NLU" else 34.5,
        )


def nlu_response(
    *,
    standalone_query: str = "Self-RAG 每一步都会检索吗？",
    retrieval_query: str = "Self-RAG adaptive retrieval retrieval tokens when needed",
    entities: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "standalone_query": standalone_query,
        "retrieval_query": retrieval_query,
        "intent": "answer",
        "entities": entities if entities is not None else ["Self-RAG"],
    }


def generate_with_ranks(
    claims_by_rank: Sequence[tuple[str, Sequence[int]]],
    *,
    answer: str,
    insufficient_evidence: bool = False,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    def builder(messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.loads(str(messages[-1]["content"]))
        evidence = payload.get("evidence", [])
        claims = []
        for text, ranks in claims_by_rank:
            chunk_ids = [
                evidence[rank - 1]["chunk_id"]
                for rank in ranks
                if 1 <= rank <= len(evidence)
            ]
            claims.append({"text": text, "chunk_ids": chunk_ids})
        return {
            "answer": answer,
            "claims": claims,
            "insufficient_evidence": insufficient_evidence,
        }

    return builder


def top_five_score_map(
    hits: Sequence[dict[str, Any]], order: Sequence[int]
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for priority, index in enumerate(order):
        scores[str(hits[index]["chunk_id"])] = 100.0 - priority
    for position, hit in enumerate(hits):
        scores.setdefault(str(hit["chunk_id"]), -1000.0 - position)
    return scores


def build_strategy_retriever(
    store: dict[str, Path],
    *,
    batches: Sequence[Sequence[dict[str, Any]]],
    scoring: Sequence[Mapping[str, float] | Callable[..., list[float]]],
    strategy: str = "p1-dr",
):
    from myagent.retrieval_strategy import StrategyRetriever
    from myagent.vector_store import snapshot

    dense = ToyDenseRetriever(batches)
    _records, version = snapshot(
        {
            "chunks_path": store["chunks_path"],
            "manifest_path": store["chunks_manifest_path"],
            "config_path": store["chunk_config_path"],
            "metadata_path": store["metadata_path"],
            "text_dir": store["text_dir"],
        }
    )
    dense.corpus = version["corpus"]
    dense.version = {
        "chunks": version["chunks"],
        "chunk_config": version["chunk_config"],
    }
    return StrategyRetriever(
        strategy=strategy,
        dense_retriever=dense,
        reranker=ToyReranker(scoring),
        **store,
    )


def test_cli_chat_defaults_to_p1_dr_and_constructs_requested_strategy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import build_parser, main
    from myagent.retrieval_strategy import StrategyRetriever as RealStrategyRetriever

    parser = build_parser()
    assert parser.parse_args(["chat"]).strategy == "p1-dr"
    for strategy in ("p1-b", "p1-d", "p1-dr", "p2-h", "p2-hr"):
        assert (
            parser.parse_args(["chat", "--strategy", strategy]).strategy
            == strategy
        )

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    score_map = top_five_score_map(hits, [12, 17, 3, 8, 15])
    created: list[dict[str, Any]] = []

    class RecordingStrategyRetriever:
        def __init__(self, **kwargs: Any) -> None:
            created.append(copy.deepcopy(kwargs))
            self.strategy = kwargs["strategy"]
            self.inner = RealStrategyRetriever(
                strategy=kwargs["strategy"],
                dense_retriever=ToyDenseRetriever([hits]),
                reranker=ToyReranker([score_map]),
                chunks_path=store["chunks_path"],
                chunks_manifest_path=store["chunks_manifest_path"],
                chunk_config_path=store["chunk_config_path"],
                metadata_path=store["metadata_path"],
                text_dir=store["text_dir"],
            )

        def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
            return self.inner.search_papers(query, top_k=top_k)

        def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
            return self.inner.retrieve_chunk(chunk_id)

    monkeypatch.setattr(
        "myagent.retrieval_strategy.StrategyRetriever",
        RecordingStrategyRetriever,
    )

    default_model = SequenceModel(
        {
            "NLU": [nlu_response()],
            "Generate": [
                generate_with_ranks(
                    [("SELF-RAG 会先判断是否需要检索。", [1])],
                    answer="Self-RAG 并非每一步都检索，而是按需检索。",
                )
            ],
        }
    )
    exit_code = main(
        ["chat", "--message", "Self-RAG 每一步都会检索吗？"],
        model=default_model,
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert created[0]["strategy"] == "p1-dr"
    assert "检索策略：P1-DR（p1-dr）" in captured.out
    assert "候选变化：" in captured.out
    assert "重排：" in captured.out

    explicit_model = SequenceModel(
        {
            "NLU": [nlu_response()],
            "Generate": [
                generate_with_ranks(
                    [("Dense 直接排序也返回了证据。", [1])],
                    answer="Dense 直接检索结果。",
                )
            ],
        }
    )
    explicit_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--strategy",
            "p1-d",
        ],
        model=explicit_model,
    )
    assert explicit_code == 0
    assert created[1]["strategy"] == "p1-d"


def test_unknown_strategy_is_rejected_by_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    with pytest.raises(SystemExit) as error:
        main(
            [
                "chat",
                "--message",
                "Self-RAG 每一步都会检索吗？",
                "--strategy",
                "p2-dev-best",
            ],
            model=SequenceModel({"NLU": []}),
        )
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "不支持的检索策略" in captured.err


def test_single_turn_p1_dr_reranks_before_top_five_and_resolves_citations(
    tmp_path: Path,
) -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    order = [12, 17, 3, 8, 15]
    expected_top = [hits[index]["chunk_id"] for index in order]
    score_map = top_five_score_map(hits, order)
    retriever = build_strategy_retriever(
        store,
        batches=[hits],
        scoring=[score_map],
    )
    model = SequenceModel(
        {
            "NLU": [nlu_response()],
            "Generate": [
                generate_with_ranks(
                    [
                        ("SELF-RAG 会先判断检索是否必要。", [1]),
                        ("需要时再调用检索器获取段落。", [2]),
                    ],
                    answer="Self-RAG 并非每一步都检索，而是根据检索标记按需检索。",
                )
            ],
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    retrieval = result["retrieval"]
    assert retrieval["strategy"] == "p1-dr"
    assert retrieval["strategy_label"] == "P1-DR"
    assert retrieval["effective_query"] == nlu_response()["retrieval_query"]
    assert retrieval["candidate_depth"] == 20
    assert retrieval["final_depth"] == 5
    assert retrieval["candidate_count"] == 20
    assert retrieval["status"] == "completed"
    assert retrieval["rerank"]["enabled"] is True
    assert retrieval["rerank"]["requested_pairs"] == 20
    assert retrieval["rerank"]["scored_pairs"] == 20
    assert retrieval["rerank"]["cache_condition"] == "disabled"
    assert retrieval["rerank"]["candidate_set_preserved"] is True
    assert retrieval["rerank"]["reranker"]["model"] == "toy-reranker"

    changes = retrieval["candidate_changes"]
    assert changes["candidate_set_preserved"] is True
    assert changes["candidate_count"] == 20
    assert changes["final_count"] == 5
    assert changes["before_top_k"] == [
        hit["chunk_id"] for hit in hits[:5]
    ]
    assert changes["after_top_k"] == expected_top
    assert [item["candidate_rank"] for item in changes["entered_top_k"]] == [
        13,
        18,
        9,
        16,
    ]
    assert len(changes["left_top_k"]) == 4
    assert changes["rank_changes"]
    assert len(changes["truncated_candidate_ids"]) == 15

    assert [hit["chunk_id"] for hit in result["evidence"]] == expected_top
    assert [
        hit["original_rank"]
        for hit in retrieval["reranked_candidates"][:5]
    ] == [
        13,
        18,
        4,
        9,
        16,
    ]
    assert [hit["rank"] for hit in result["evidence"]] == [1, 2, 3, 4, 5]

    generate_payload = json.loads(model.calls[1]["messages"][-1]["content"])
    assert [item["chunk_id"] for item in generate_payload["evidence"]] == (
        expected_top
    )
    assert len(generate_payload["evidence"]) == 5

    citations = result["citations"]
    assert [citation["chunk_id"] for citation in citations] == expected_top[:2]
    for citation in citations:
        assert citation["chunk_id"] in expected_top
        source_path = Path(citation["source_path"])
        source_text_lines = source_path.read_text(encoding="utf-8").splitlines()
        assert citation["source_lines"] == [
            {
                "line": line_number,
                "text": source_text_lines[line_number - 1],
            }
            for line_number in range(
                citation["line_start"], citation["line_end"] + 1
            )
        ]
        assert citation["paper_id"] in {"selfrag", "reflexion"}
        assert citation["section"]
        assert citation["line_start"] <= citation["line_end"]

    rendered = format_chat_result(result)
    assert "检索策略：P1-DR（p1-dr）" in rendered
    assert "有效查询：" in rendered
    assert "候选变化：" in rendered
    assert "重排：toy-reranker" in rendered
    assert "引用来源：" in rendered
    assert "原始行号：" in rendered
    assert "原文摘录：" in rendered

    retrieve_trace = result["trace"][1]
    assert retrieve_trace["status"] == "ok"
    assert retrieve_trace["output"]["strategy"] == "p1-dr"
    assert retrieve_trace["output"]["candidate_changes"] == changes
    assert retrieve_trace["output"]["rerank"]["scored_pairs"] == 20
    tools = result["tool_calls"]
    assert [item["tool"] for item in tools] == [
        "search_papers",
        "retrieve_chunk",
        "retrieve_chunk",
    ]
    assert tools[0]["result_summary"]["strategy"] == "p1-dr"
    assert tools[0]["result_summary"]["candidate_count"] == 20


def test_cross_paper_answer_cites_evidence_from_both_papers(
    tmp_path: Path,
) -> None:
    from myagent.chat import run_chat_turn

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    selfrag_index = next(
        index for index, hit in enumerate(hits) if hit["paper_id"] == "selfrag"
    )
    reflexion_index = next(
        index for index, hit in enumerate(hits) if hit["paper_id"] == "reflexion"
    )
    order = [selfrag_index, reflexion_index, 11, 12, 13]
    score_map = top_five_score_map(hits, order)
    retriever = build_strategy_retriever(
        store,
        batches=[hits],
        scoring=[score_map],
    )
    model = SequenceModel(
        {
            "NLU": [
                nlu_response(
                    standalone_query="Self-RAG 的反思机制和 Reflexion 的反思有什么区别？",
                    retrieval_query=(
                        "Self-RAG reflection tokens Reflexion verbal "
                        "reinforcement learning linguistic feedback"
                    ),
                    entities=["Self-RAG", "Reflexion"],
                )
            ],
            "Generate": [
                generate_with_ranks(
                    [
                        ("Self-RAG 使用反思标记评价检索与生成。", [1]),
                        ("Reflexion 通过语言反馈积累反思记忆。", [2]),
                    ],
                    answer="Self-RAG 用反思标记，Reflexion 用语言反馈与反思记忆。",
                )
            ],
        }
    )

    result = run_chat_turn(
        "Self-RAG 的反思机制和 Reflexion 的反思有什么区别？",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    assert result["retrieval"]["strategy"] == "p1-dr"
    final_ids = {hit["chunk_id"] for hit in result["evidence"]}
    assert len(result["evidence"]) == 5
    assert {citation["paper_id"] for citation in result["citations"]} == {
        "selfrag",
        "reflexion",
    }
    for citation in result["citations"]:
        assert citation["chunk_id"] in final_ids
        assert citation["source_lines"]
    assert "Self-RAG" in result["answer"]
    assert "Reflexion" in result["answer"]


def test_followup_uses_history_and_persists_retrieval_in_session_and_trace(
    tmp_path: Path,
) -> None:
    from myagent.chat import chat
    from myagent.session import SessionStore
    from myagent.trace import TraceStore

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    first_order = [0, 1, 2, 3, 4]
    second_order = [10, 11, 12, 13, 14]
    score_maps = [
        top_five_score_map(hits, first_order),
        top_five_score_map(hits, second_order),
    ]
    retriever = build_strategy_retriever(
        store,
        batches=[hits, hits],
        scoring=score_maps,
    )
    second_top = [hits[index]["chunk_id"] for index in second_order]
    first_top = [hits[index]["chunk_id"] for index in first_order]
    stale_chunk = first_top[0]
    assert stale_chunk not in second_top

    def second_generate(messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.loads(str(messages[-1]["content"]))
        valid_id = payload["evidence"][0]["chunk_id"]
        return {
            "answer": "Self-RAG 用 critique tokens 判断生成质量。",
            "claims": [
                {
                    "text": "Self-RAG 使用 critique tokens 评价输出。",
                    "chunk_ids": [valid_id],
                },
                {
                    "text": "不应引用上一轮已经离开本轮证据的块。",
                    "chunk_ids": [stale_chunk],
                },
            ],
            "insufficient_evidence": False,
        }

    model = SequenceModel(
        {
            "NLU": [
                nlu_response(),
                nlu_response(
                    standalone_query="Self-RAG 怎样判断自己生成得好不好？",
                    retrieval_query=(
                        "Self-RAG critique tokens factuality relevance "
                        "supported generation quality"
                    ),
                ),
            ],
            "Generate": [
                generate_with_ranks(
                    [("Self-RAG 按需检索。", [1])],
                    answer="Self-RAG 并非每一步都检索。",
                ),
                second_generate,
            ],
        }
    )
    session_store = SessionStore(tmp_path / "sessions")
    trace_store = TraceStore(tmp_path / "traces")

    first = chat(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
        session_id="t14-followup",
        session_store=session_store,
        trace_store=trace_store,
    )
    second = chat(
        "它怎样判断自己生成得好不好？",
        model=model,
        retriever=retriever,
        session_id="t14-followup",
        session_store=session_store,
        trace_store=trace_store,
    )

    assert first["status"] == second["status"] == "ok"
    assert first["retrieval"]["effective_query"] != second["retrieval"]["effective_query"]
    assert [hit["chunk_id"] for hit in second["evidence"]] == second_top
    assert second["citations"][0]["chunk_id"] in second_top
    assert [claim["reason"] for claim in second["rejected_claims"]] == [
        "outside_turn_candidates"
    ]
    assert stale_chunk in second["rejected_claims"][0]["invalid_chunk_ids"]

    second_nlu_messages = model.calls[2]["messages"]
    assert second_nlu_messages[1:] == [
        {"role": "user", "content": "Self-RAG 每一步都会检索吗？"},
        {"role": "assistant", "content": "Self-RAG 并非每一步都检索。"},
        {"role": "user", "content": "它怎样判断自己生成得好不好？"},
    ]

    session_path = session_store.path_for("t14-followup")
    session_payload = json.loads(session_path.read_text(encoding="utf-8"))
    assert len(session_payload["turns"]) == 2
    for turn in session_payload["turns"]:
        retrieval = turn["retrieval"]
        assert retrieval["strategy"] == "p1-dr"
        assert retrieval["candidate_count"] == 20
        assert retrieval["candidate_changes"]["final_count"] == 5
        assert retrieval["rerank"]["scored_pairs"] == 20
    assert (
        session_payload["turns"][1]["retrieval"]["effective_query"]
        == second["retrieval"]["effective_query"]
    )

    trace_records = trace_store.load("t14-followup")
    assert len(trace_records) == 2
    assert all(
        record["retrieval"]["strategy"] == "p1-dr"
        and record["retrieval"]["candidate_changes"]["candidate_count"] == 20
        for record in trace_records
    )
    assert trace_records[1]["user_turn"]["history_message_count"] == 2
    assert trace_records[1]["citation_validation"]["accepted_claim_count"] == 1
    assert trace_records[1]["citation_validation"]["rejected_claim_count"] == 1
    assert trace_records[1]["retrieval"]["final_chunk_ids"] == second_top


def test_generate_cannot_cite_top20_candidate_outside_final_top_five(
    tmp_path: Path,
) -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    order = [6, 7, 8, 9, 10]
    score_map = top_five_score_map(hits, order)
    retriever = build_strategy_retriever(
        store,
        batches=[hits],
        scoring=[score_map],
    )
    final_top = [hits[index]["chunk_id"] for index in order]
    candidate_outside_top_five = hits[0]["chunk_id"]
    assert candidate_outside_top_five not in final_top
    fabricated = "selfrag:fake:l1-2:c0-10:not-in-corpus"

    def generate(messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.loads(str(messages[-1]["content"]))
        valid_id = payload["evidence"][0]["chunk_id"]
        return {
            "answer": "回答",
            "claims": [
                {
                    "text": "有效结论。",
                    "chunk_ids": [valid_id],
                },
                {
                    "text": "引用前 20 但未进入前 5 的候选。",
                    "chunk_ids": [candidate_outside_top_five],
                },
                {
                    "text": "引用虚构块。",
                    "chunk_ids": [fabricated],
                },
                {
                    "text": "缺少引用的结论。",
                    "chunk_ids": [],
                },
            ],
            "insufficient_evidence": False,
        }

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=SequenceModel({"NLU": [nlu_response()], "Generate": [generate]}),
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == "answer"
    assert [claim["text"] for claim in result["claims"]] == ["有效结论。"]
    assert [citation["chunk_id"] for citation in result["citations"]] == [
        final_top[0]
    ]
    assert [claim["reason"] for claim in result["rejected_claims"]] == [
        "outside_turn_candidates",
        "outside_turn_candidates",
        "missing_citation",
    ]
    assert result["rejected_claims"][0]["invalid_chunk_ids"] == [
        candidate_outside_top_five
    ]
    assert result["rejected_claims"][1]["invalid_chunk_ids"] == [fabricated]
    rendered = format_chat_result(result)
    assert "有效结论" in rendered
    assert "引用前 20 但未进入前 5 的候选" not in rendered
    assert fabricated not in rendered


def test_empty_retrieval_is_completed_empty_and_reports_insufficient_evidence(
    tmp_path: Path,
) -> None:
    from myagent.chat import format_chat_result, run_chat_turn

    store = build_toy_store(tmp_path)
    reranker = ToyReranker([lambda pairs: [1.0] * len(pairs)])
    from myagent.retrieval_strategy import StrategyRetriever

    retriever = StrategyRetriever(
        strategy="p1-dr",
        dense_retriever=ToyDenseRetriever([[]]),
        reranker=reranker,
        **store,
    )
    model = SequenceModel(
        {
            "NLU": [nlu_response()],
            "Generate": [
                {
                    "answer": "没有找到证据。",
                    "claims": [],
                    "insufficient_evidence": True,
                }
            ],
        }
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "ok"
    assert result["action"] == "insufficient_evidence"
    assert result["insufficient_evidence"] is True
    assert "证据不足" in result["answer"]
    assert "未找到候选证据" in result["answer"]
    assert result["evidence"] == []
    assert result["citations"] == []
    retrieval = result["retrieval"]
    assert retrieval["strategy"] == "p1-dr"
    assert retrieval["status"] == "completed_empty"
    assert retrieval["candidate_count"] == 0
    assert retrieval["candidate_changes"]["candidate_count"] == 0
    assert retrieval["candidate_changes"]["final_count"] == 0
    assert retrieval["rerank"]["enabled"] is True
    assert retrieval["rerank"]["status"] == "not_applicable"
    assert retrieval["rerank"]["scored_pairs"] == 0
    assert reranker.calls == []
    generate_payload = json.loads(model.calls[1]["messages"][-1]["content"])
    assert generate_payload["evidence"] == []
    rendered = format_chat_result(result)
    assert "检索策略：P1-DR（p1-dr）" in rendered
    assert "证据状态：证据不足" in rendered


def test_missing_retrieval_assets_fail_at_retrieve_and_skip_generate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.chat import run_chat_turn
    from myagent.cli import main

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    model = SequenceModel({"NLU": [nlu_response()]})
    from myagent.retrieval_strategy import StrategyRetriever

    retriever = StrategyRetriever(
        strategy="p1-d",
        dense_dir=tmp_path / "missing-dense",
        **store,
    )

    result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=model,
        retriever=retriever,
    )

    assert result["status"] == "error"
    assert result["error"]["stage"] == "Retrieve"
    assert result["error"]["kind"] == "retrieval_error"
    assert "缺少完整的向量索引" in result["error"]["message"]
    assert [call["stage"] for call in model.calls] == ["NLU"]
    assert [stage["status"] for stage in result["trace"]] == [
        "ok",
        "error",
        "skipped",
    ]
    assert "Retrieve" in result["trace"][2]["skip_reason"]

    reranker_missing = StrategyRetriever(
        strategy="p1-dr",
        dense_retriever=ToyDenseRetriever([hits]),
        reranker_model_dir=tmp_path / "missing-reranker",
        **store,
    )
    reranker_model = SequenceModel({"NLU": [nlu_response()]})
    reranker_result = run_chat_turn(
        "Self-RAG 每一步都会检索吗？",
        model=reranker_model,
        retriever=reranker_missing,
    )
    assert reranker_result["status"] == "error"
    assert reranker_result["error"]["stage"] == "Retrieve"
    assert "重排模型未就绪" in reranker_result["error"]["message"]
    assert [call["stage"] for call in reranker_model.calls] == ["NLU"]
    assert [stage["status"] for stage in reranker_result["trace"]] == [
        "ok",
        "error",
        "skipped",
    ]

    cli_model = SequenceModel({"NLU": [nlu_response()]})
    cli_code = main(
        [
            "chat",
            "--message",
            "Self-RAG 每一步都会检索吗？",
            "--strategy",
            "p1-dr",
            "--dense-dir",
            str(tmp_path / "missing-dense"),
            "--chunks",
            str(store["chunks_path"]),
            "--chunks-manifest",
            str(store["chunks_manifest_path"]),
            "--chunk-config",
            str(store["chunk_config_path"]),
            "--metadata",
            str(store["metadata_path"]),
            "--text-dir",
            str(store["text_dir"]),
        ],
        model=cli_model,
    )
    captured = capsys.readouterr()
    assert cli_code == 1
    assert captured.out == ""
    assert "错误环节：Retrieve" in captured.err
    assert "缺少完整的向量索引" in captured.err
    assert [call["stage"] for call in cli_model.calls] == ["NLU"]


def test_search_command_keeps_phrase_bm25_dense_hybrid_entries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.bm25 import build_bm25_index
    from myagent.cli import build_parser, main

    parser = build_parser()
    for mode in ("phrase", "bm25", "dense", "hybrid"):
        assert parser.parse_args(["search", "query", "--mode", mode]).mode == mode
    assert parser.parse_args(["search", "query"]).mode == "phrase"

    store = build_toy_store(tmp_path)
    store_args = [
        "--chunks",
        str(store["chunks_path"]),
        "--chunks-manifest",
        str(store["chunks_manifest_path"]),
        "--chunk-config",
        str(store["chunk_config_path"]),
        "--metadata",
        str(store["metadata_path"]),
        "--text-dir",
        str(store["text_dir"]),
    ]
    config_path = tmp_path / "bm25.json"
    config_path.write_text(
        Path("configs/bm25.json").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    index_path = tmp_path / "index" / "bm25.sqlite"
    index_manifest_path = tmp_path / "index" / "bm25_manifest.json"
    build_bm25_index(
        chunks_path=store["chunks_path"],
        chunks_manifest_path=store["chunks_manifest_path"],
        chunk_config_path=store["chunk_config_path"],
        metadata_path=store["metadata_path"],
        text_dir=store["text_dir"],
        config_path=config_path,
        index_path=index_path,
        manifest_path=index_manifest_path,
    )
    bm25_code = main(
        [
            "search",
            "retrieval",
            "--mode",
            "bm25",
            "--limit",
            "1",
            "--config",
            str(config_path),
            "--index",
            str(index_path),
            "--index-manifest",
            str(index_manifest_path),
            *store_args,
        ]
    )
    assert bm25_code == 0
    assert "BM25 检索" in capsys.readouterr().out

    phrase_code = main(
        [
            "search",
            "retrieval reflection",
            "--mode",
            "phrase",
            "--corpus-dir",
            str(store["text_dir"]),
            "--limit",
            "1",
        ]
    )
    assert phrase_code == 0
    assert "命中句：" in capsys.readouterr().out

    for mode in ("dense", "hybrid"):
        with pytest.raises(SystemExit) as error:
            main(
                [
                    "search",
                    "retrieval",
                    "--mode",
                    mode,
                    "--dense-dir",
                    str(tmp_path / "missing-dense"),
                    "--config",
                    str(config_path),
                    "--index",
                    str(index_path),
                    "--index-manifest",
                    str(index_manifest_path),
                    *store_args,
                ]
            )
        assert error.value.code == 2
        assert "缺少完整的向量索引" in capsys.readouterr().err


def test_chat_cli_missing_model_configuration_still_names_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent.cli import main

    monkeypatch.delenv("PAPERHELPER_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERHELPER_API_KEY", raising=False)
    monkeypatch.delenv("PAPERHELPER_MODEL", raising=False)

    with pytest.raises(SystemExit) as error:
        main(
            [
                "chat",
                "--message",
                "Self-RAG 每一步都会检索吗？",
                "--strategy",
                "p1-dr",
            ]
        )
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "PAPERHELPER_BASE_URL" in captured.err
    assert "PAPERHELPER_API_KEY" in captured.err
    assert "PAPERHELPER_MODEL" in captured.err


def test_strategy_retriever_paths_feed_corpus_diagnostics() -> None:
    from myagent.bm25 import (
        DEFAULT_BM25_CONFIG_PATH,
        DEFAULT_BM25_INDEX_PATH,
        DEFAULT_BM25_MANIFEST_PATH,
    )
    from myagent.chunk_store import (
        DEFAULT_CHUNKS_PATH,
        DEFAULT_STORE_MANIFEST_PATH,
    )
    from myagent.diagnostics import infer_retriever_paths
    from myagent.retrieval_strategy import StrategyRetriever

    retriever = StrategyRetriever()
    paths = infer_retriever_paths(retriever)

    assert paths["chunks_path"] == DEFAULT_CHUNKS_PATH
    assert paths["chunks_manifest_path"] == DEFAULT_STORE_MANIFEST_PATH
    assert paths["bm25_index_path"] == DEFAULT_BM25_INDEX_PATH
    assert paths["bm25_manifest_path"] == DEFAULT_BM25_MANIFEST_PATH
    assert paths["bm25_config_path"] == DEFAULT_BM25_CONFIG_PATH
    assert retriever.strategy_label == "P1-DR"


def test_t14_demo_resolves_relative_source_path_from_project_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myagent import t14_demo
    from myagent.session import SessionStore
    from myagent.trace import TraceStore

    project_root = tmp_path / "project-root"
    source_path = (
        project_root
        / "reference"
        / "corpus"
        / "papers"
        / "text"
        / "selfrag.txt"
    )
    source_path.parent.mkdir(parents=True)
    source_path.write_text("Self-RAG uses reflection tokens.\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(t14_demo, "PROJECT_ROOT", project_root)

    evidence = [
        {
            "rank": rank,
            "score": 1.0,
            "chunk_id": f"chunk-{rank}",
            "paper_id": "selfrag",
            "section": "1 Introduction",
            "line_start": 1,
            "line_end": 1,
            "text": "Self-RAG uses reflection tokens.",
        }
        for rank in range(1, 6)
    ]
    result = {
        "status": "ok",
        "action": "answer",
        "session_id": "relative-source-check",
        "turn_id": "turn-1",
        "message": "Self-RAG 使用哪些反思标记？",
        "nlu": {"standalone_query": "Self-RAG 使用哪些反思标记？"},
        "retrieval": {
            "status": "completed",
            "strategy": "p1-dr",
            "strategy_label": "P1-DR",
            "effective_query": "Self-RAG reflection tokens",
            "candidate_depth": 20,
            "final_depth": 5,
            "candidate_changes": {
                "candidate_set_preserved": True,
                "candidate_count": 20,
                "final_count": 5,
            },
            "rerank": {"status": "completed", "scored_pairs": 0},
            "reranked_candidates": [],
        },
        "evidence": evidence,
        "citations": [
            {
                "chunk_id": "chunk-1",
                "paper_id": "selfrag",
                "title": "Self-RAG",
                "section": "1 Introduction",
                "line_start": 1,
                "line_end": 1,
                "source_path": (
                    "reference/corpus/papers/text/selfrag.txt"
                ),
                "source_lines": [
                    {
                        "line": 1,
                        "text": "Self-RAG uses reflection tokens.",
                    }
                ],
            }
        ],
        "model_requests": [],
    }
    summary = t14_demo._summarize_turn(
        case_id="relative-source",
        scenario="相对路径原文核验",
        mode="toy",
        result=result,
        output_dir=tmp_path / "demo",
        session_store=SessionStore(tmp_path / "sessions"),
        trace_store=TraceStore(tmp_path / "traces"),
        expected_papers={"selfrag"},
    )

    assert summary["checks"]["citations_resolved_to_original_lines"] is True
    assert summary["all_checks_passed"] is True


def test_t14_demo_cli_rejects_unknown_strategy_and_reports_missing_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from myagent import t14_demo

    with pytest.raises(SystemExit) as error:
        t14_demo.main(["--strategy", "p2-dev-best"])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "不支持的检索策略" in captured.err

    def broken_retriever(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("缺少完整的向量索引")

    monkeypatch.setattr(t14_demo, "StrategyRetriever", broken_retriever)
    exit_code = t14_demo.main(["--output", str(tmp_path / "demo")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "T14 演示失败" in captured.err
    assert "缺少完整的向量索引" in captured.err


def test_paper_agent_uses_real_strategy_adapter_and_returns_verifiable_citations(
    tmp_path: Path,
) -> None:
    from myagent.client import ModelResult
    from myagent.paper_agent import AgentConfig, run_agent_turn

    store = build_toy_store(tmp_path)
    hits = toy_candidates(store)
    order = [12, 17, 3, 8, 15]
    retriever = build_strategy_retriever(
        store,
        batches=[hits],
        scoring=[top_five_score_map(hits, order)],
    )

    class AgentModel:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages, *, stage):
            self.calls += 1
            if self.calls == 1:
                content = {
                    "action": "tool",
                    "tool_calls": [
                        {
                            "id": "search-real-strategy",
                            "name": "search_papers",
                            "arguments": {"query": "Self-RAG adaptive retrieval"},
                        }
                    ],
                }
            else:
                tool_message = next(
                    message
                    for message in reversed(messages)
                    if message.get("role") == "tool"
                    and message.get("tool_call_id") == "search-real-strategy"
                )
                outcome = json.loads(tool_message["content"])
                chunk_id = outcome["result"]["hits"][0]["chunk_id"]
                content = {
                    "action": "answer",
                    "answer": "证据已定位。",
                    "claims": [
                        {
                            "text": "答案来自实际返回的证据块。",
                            "chunk_ids": [chunk_id],
                        }
                    ],
                    "gaps": [],
                }
            return ModelResult(
                stage=stage,
                ok=True,
                content=content,
                model="fixed-agent-model",
                usage={
                    "available": True,
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
                elapsed_ms=1.0,
            )

    result = run_agent_turn(
        "Self-RAG 如何按需检索？",
        model=AgentModel(),
        retriever=retriever,
        session_id="session-real-strategy",
        config=AgentConfig(max_model_calls=3, max_searches=1),
    )

    assert result["action"] == "answer"
    assert len(result["evidence"]) == 5
    assert result["citations"][0]["chunk_id"] in {
        hit["chunk_id"] for hit in hits
    }
    assert result["citations"][0]["verified"] is True
    assert result["citations"][0]["source_turn_id"] == result["turn_id"]
    assert all(
        item.get("corpus_version") and item.get("chunking_version")
        for item in result["evidence"]
    )
