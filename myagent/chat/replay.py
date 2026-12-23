"""D06 离线回放：四轮开发示例、两条负例与一次检索故障注入。"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from myagent.chat.pipeline import chat
from myagent.corpus.chunk_store import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_STORE_MANIFEST_PATH,
)
from myagent.llm.client import (
    API_KEY_ENV,
    BASE_URL_ENV,
    ModelConfigurationError,
    ModelResult,
    OpenAICompatibleClient,
    load_model_config,
    unknown_usage,
)
from myagent.corpus.loader import PROJECT_ROOT
from myagent.retrieval.base import PaperRetriever
from myagent.chat.session import SessionStore
from myagent.chat.trace import TraceStore, earliest_failing_stage


DEFAULT_DEMO_PATH = PROJECT_ROOT / "data" / "demo.jsonl"
DEFAULT_FIXTURE_PATH = PROJECT_ROOT / "data" / "d06_replay_fixture.json"
FAILURE_SESSION_ID = "demo-failure"
FAILURE_MESSAGE = "故障注入：验证检索失败与跳过生成"
FAILURE_NLU_RESPONSE = {
    "standalone_query": FAILURE_MESSAGE,
    "retrieval_query": "selfrag failure injection",
    "intent": "answer",
    "entities": [],
}


class FixtureRetriever:
    """从项目块库回填正文、按夹具返回固定 BM25 Top-5 的离线检索器。"""

    def __init__(
        self,
        fixture: Mapping[str, Any],
        *,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    ) -> None:
        self.retrieval_fixture = fixture.get("retrieval_fixture", {})
        self.chunks: dict[str, dict[str, Any]] = {}
        with Path(chunks_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                self.chunks[record["chunk_id"]] = record
        manifest = json.loads(
            Path(chunks_manifest_path).read_text(encoding="utf-8")
        )
        self.source_paths: dict[str, str] = {}
        for paper in manifest.get("corpus", {}).get("papers", []):
            paper_id = str(paper.get("paper_id", ""))
            if paper.get("text_path"):
                self.source_paths[paper_id] = str(paper["text_path"])

    def _hit_from_chunk(
        self, chunk_id: str, *, rank: int, score: float
    ) -> dict[str, Any]:
        record = self.chunks.get(chunk_id)
        if record is None:
            raise ValueError(f"夹具引用了不存在的块 ID：{chunk_id}")
        paper_id = str(record["paper_id"])
        return {
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk_id,
            "paper_id": paper_id,
            "title": str(record.get("title", "")),
            "section": str(record.get("section", "Unknown")),
            "line_start": int(record["line_start"]),
            "line_end": int(record["line_end"]),
            "text": str(record["text"]),
            "source_path": self.source_paths.get(
                paper_id,
                f"reference/corpus/papers/text/{paper_id}.txt",
            ),
        }

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        if query not in self.retrieval_fixture:
            raise ValueError(f"离线回放夹具没有检索查询：{query}")
        entries = list(self.retrieval_fixture[query])[:top_k]
        hits = [
            self._hit_from_chunk(
                str(entry["chunk_id"]),
                rank=int(entry.get("rank", position)),
                score=float(entry["score"]),
            )
            for position, entry in enumerate(entries, start=1)
        ]
        return {
            "tool": "search_papers",
            "query": query,
            "top_k": top_k,
            "index_fingerprint_sha256": None,
            "hits": hits,
        }

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        record = self.chunks.get(chunk_id)
        if record is None:
            raise ValueError(f"未找到块 ID：{chunk_id}")
        paper_id = str(record["paper_id"])
        return {
            "chunk": copy.deepcopy(record),
            "paper": {
                "paper_id": paper_id,
                "title": str(record.get("title", "")),
            },
            "source_path": self.source_paths.get(
                paper_id,
                f"reference/corpus/papers/text/{paper_id}.txt",
            ),
        }


class FixedModel:
    """按顺序返回固定 NLU 与 Generate 响应的离线模型。"""

    def __init__(
        self,
        nlu_responses: Sequence[Mapping[str, Any]],
        generate_responses: Sequence[Mapping[str, Any]],
    ) -> None:
        self.nlu_responses = [copy.deepcopy(dict(x)) for x in nlu_responses]
        self.generate_responses = [
            copy.deepcopy(dict(x)) for x in generate_responses
        ]

    def _resolve_generate(
        self,
        response: Mapping[str, Any],
        messages: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        payload = json.loads(str(messages[-1]["content"]))
        evidence = payload.get("evidence", [])
        claims: list[dict[str, Any]] = []
        for claim in response.get("claims", []):
            chunk_ids: list[str] = []
            for rank in claim.get("chunk_ranks", []):
                if not isinstance(rank, int) or not 1 <= rank <= len(evidence):
                    raise ValueError(f"固定响应引用了不存在的证据排名：{rank}")
                chunk_ids.append(evidence[rank - 1]["chunk_id"])
            claims.append({"text": claim["text"], "chunk_ids": chunk_ids})
        return {
            "answer": response["answer"],
            "claims": claims,
            "insufficient_evidence": bool(
                response.get("insufficient_evidence", False)
            ),
        }

    def complete_json(
        self, messages: Sequence[Mapping[str, Any]], *, stage: str
    ) -> ModelResult:
        start = time.monotonic()
        if stage == "NLU":
            if not self.nlu_responses:
                raise RuntimeError("离线回放没有更多固定 NLU 响应")
            content = self.nlu_responses.pop(0)
        elif stage == "Generate":
            if not self.generate_responses:
                raise RuntimeError("离线回放没有更多固定 Generate 响应")
            content = self._resolve_generate(
                self.generate_responses.pop(0), messages
            )
        else:
            raise RuntimeError(f"离线回放不支持阶段：{stage}")
        return ModelResult(
            stage=stage,
            ok=True,
            content=content,
            model="offline-fixed-model",
            usage=unknown_usage(),
            elapsed_ms=round((time.monotonic() - start) * 1000, 3),
        )


class FailingRetriever:
    """固定抛出一次检索工具故障，用于验证失败定位与跳过生成。"""

    def __init__(self, message: str = "注入的检索工具故障：BM25 索引已过期（stale）") -> None:
        self.message = message

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        raise ValueError(self.message)

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        raise ValueError(self.message)


def load_demo_records(path: Path = DEFAULT_DEMO_PATH) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not Path(path).is_file():
        return records
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            records[item["id"]] = item
    return records


def load_fixture(path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("离线回放夹具根节点必须是 JSON 对象")
    if payload.get("schema_version") != 1:
        raise ValueError("离线回放夹具 schema_version 不受支持")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("离线回放夹具缺少 cases")
    return payload


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _summarize_case(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    output_dir: Path,
    trace_store: TraceStore,
    session_store: SessionStore,
) -> dict[str, Any]:
    expected_action = str(case.get("expected_action", "answer"))
    expected_min_citations = int(case.get("expected_min_citations", 0))
    action = result.get("action")
    citations = result.get("citations", [])
    insufficient = bool(result.get("insufficient_evidence", False))
    outcome_ok = (
        result.get("status") == "ok"
        and action == expected_action
        and len(citations) >= expected_min_citations
    )
    if expected_action == "insufficient_evidence":
        outcome_ok = outcome_ok and insufficient
    stages = result.get("trace", [])
    skip_reasons = {
        str(stage.get("stage")): stage.get("skip_reason")
        for stage in stages
        if isinstance(stage, Mapping) and stage.get("skip_reason")
    }
    session_path = session_store.path_for(str(result["session_id"]))
    trace_path = trace_store.path_for(str(result["session_id"]))
    return {
        "id": case.get("id"),
        "session_id": result.get("session_id"),
        "turn_id": result.get("turn_id"),
        "query": result.get("message"),
        "standalone_query": (result.get("nlu") or {}).get("standalone_query"),
        "retrieval_query": (result.get("nlu") or {}).get("retrieval_query"),
        "intent": (result.get("nlu") or {}).get("intent"),
        "status": result.get("status"),
        "action": action,
        "insufficient_evidence": insufficient,
        "answer": result.get("answer"),
        "citations": [
            {
                "chunk_id": item.get("chunk_id"),
                "paper_id": item.get("paper_id"),
                "section": item.get("section"),
                "line_start": item.get("line_start"),
                "line_end": item.get("line_end"),
            }
            for item in citations
        ],
        "evidence": [
            {
                "rank": item.get("rank"),
                "score": item.get("score"),
                "chunk_id": item.get("chunk_id"),
            }
            for item in result.get("evidence", [])
        ],
        "rejected_claim_count": len(result.get("rejected_claims", [])),
        "skip_reasons": skip_reasons,
        "error": copy.deepcopy(result.get("error")),
        "expected_action": expected_action,
        "matched_expected": outcome_ok,
        "session_file": _relative_path(session_path, output_dir),
        "trace_file": _relative_path(trace_path, output_dir),
    }


def _run_failure_injection(
    *,
    output_dir: Path,
    session_store: SessionStore,
    trace_store: TraceStore,
) -> dict[str, Any]:
    trace_path = trace_store.path_for(FAILURE_SESSION_ID)
    if trace_path.exists():
        trace_path.unlink()
    session_path = session_store.path_for(FAILURE_SESSION_ID)
    if session_path.exists():
        session_path.unlink()
    model = FixedModel([FAILURE_NLU_RESPONSE], [])
    result = chat(
        FAILURE_MESSAGE,
        model=model,
        retriever=FailingRetriever(),
        session_id=FAILURE_SESSION_ID,
        session_store=session_store,
        trace_store=trace_store,
    )
    records = trace_store.load(FAILURE_SESSION_ID)
    record = records[-1] if records else {}
    stages = result.get("trace", [])
    return {
        "session_id": FAILURE_SESSION_ID,
        "turn_id": result.get("turn_id"),
        "query": FAILURE_MESSAGE,
        "status": result.get("status"),
        "action": result.get("action"),
        "error": copy.deepcopy(result.get("error")),
        "earliest_failing_stage": earliest_failing_stage(record),
        "stage_statuses": {
            str(stage.get("stage")): stage.get("status")
            for stage in stages
            if isinstance(stage, Mapping)
        },
        "skip_reasons": {
            str(stage.get("stage")): stage.get("skip_reason")
            for stage in stages
            if isinstance(stage, Mapping) and stage.get("skip_reason")
        },
        "model_request_stages": [
            item.get("stage") for item in result.get("model_requests", [])
        ],
        "tool_calls": [
            {
                "tool": item.get("tool"),
                "status": item.get("status"),
                "arguments": item.get("arguments"),
                "error": item.get("error"),
            }
            for item in result.get("tool_calls", [])
        ],
        "trace_file": _relative_path(trace_path, output_dir),
    }


def run_demo_replay(
    output_dir: Path,
    *,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    demo_path: Path = DEFAULT_DEMO_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chunks_manifest_path: Path = DEFAULT_STORE_MANIFEST_PATH,
    include_failure_injection: bool = True,
    real_call: bool = False,
) -> dict[str, Any]:
    """执行离线回放并写出 replay_summary.json；可选真实调用模式。"""
    output_dir = Path(output_dir)
    fixture = load_fixture(fixture_path)
    demo_records = load_demo_records(demo_path)
    cases = list(fixture["cases"])
    case_ids = [str(case.get("id")) for case in cases]
    if demo_records:
        missing = [case_id for case_id in case_ids if case_id not in demo_records]
        if missing:
            raise ValueError(f"demo.jsonl 缺少回放样例：{', '.join(missing)}")
    session_dir = output_dir / "sessions"
    trace_dir = output_dir / "traces"
    session_store = SessionStore(session_dir)
    trace_store = TraceStore(trace_dir)
    used_sessions = sorted({str(case["session_id"]) for case in cases})
    for session_id in used_sessions:
        for path in (
            session_store.path_for(session_id),
            trace_store.path_for(session_id),
        ):
            if path.exists():
                path.unlink()

    retriever = FixtureRetriever(
        fixture,
        chunks_path=chunks_path,
        chunks_manifest_path=chunks_manifest_path,
    )
    nlu_responses = [case["nlu"] for case in cases]
    generate_responses = [
        case["generate"] for case in cases if case.get("generate") is not None
    ]
    case_summaries: list[dict[str, Any]] = []
    model = FixedModel(nlu_responses, generate_responses)
    for case in cases:
        result = chat(
            str(case["query"]),
            model=model,
            retriever=retriever,
            session_id=str(case["session_id"]),
            session_store=session_store,
            trace_store=trace_store,
        )
        case_summaries.append(
            _summarize_case(
                case,
                result,
                output_dir=output_dir,
                trace_store=trace_store,
                session_store=session_store,
            )
        )
    if real_call:
        real_rows = _run_real_cases(
            cases,
            output_dir=output_dir,
        )
    else:
        real_rows = {
            "attempted": 0,
            "completed": 0,
            "planned": len(cases),
            "status": "not_run",
            "reason": (
                "本次为离线回放，未发起真实模型调用；"
                + (
                    "环境变量虽已配置，但未启用 --real。"
                    if _real_model_configured()
                    else "未配置 PAPERHELPER_BASE_URL 或 PAPERHELPER_API_KEY。"
                )
            ),
            "cases": [],
        }

    completed = sum(
        1
        for item in case_summaries
        if item["status"] == "ok" and item["matched_expected"]
    )
    offline_section: dict[str, Any] = {
        "attempted": len(cases),
        "completed": completed,
        "planned": len(cases),
        "status": "completed" if completed == len(cases) else "incomplete",
        "mode": fixture.get("mode"),
        "index_fingerprint_sha256": fixture.get(
            "index_fingerprint_sha256"
        ),
        "cases": case_summaries,
    }
    if include_failure_injection:
        offline_section["failure_injection"] = _run_failure_injection(
            output_dir=output_dir,
            session_store=session_store,
            trace_store=trace_store,
        )
    summary = {
        "schema_version": 1,
        "source_demo": _relative_path(Path(demo_path), PROJECT_ROOT),
        "fixture": _relative_path(Path(fixture_path), PROJECT_ROOT),
        "source_demo_ids": case_ids,
        "offline_replay": offline_section,
        "real_calls": real_rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "replay_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["summary_path"] = str(summary_path)
    return summary


def _real_model_configured() -> bool:
    import os

    return bool(
        os.environ.get(BASE_URL_ENV, "").strip()
        and os.environ.get(API_KEY_ENV, "").strip()
    )


def _run_real_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    try:
        config = load_model_config()
    except ModelConfigurationError as error:
        return {
            "attempted": 0,
            "completed": 0,
            "planned": len(cases),
            "status": "blocked",
            "reason": str(error),
            "cases": [],
        }
    model = OpenAICompatibleClient(config)
    retriever = PaperRetriever()
    real_root = output_dir / "real-replay"
    session_store = SessionStore(real_root / "sessions")
    trace_store = TraceStore(real_root / "traces")
    for session_id in sorted({str(case["session_id"]) for case in cases}):
        for path in (
            session_store.path_for(session_id),
            trace_store.path_for(session_id),
        ):
            if path.exists():
                path.unlink()
    summaries: list[dict[str, Any]] = []
    for case in cases:
        result = chat(
            str(case["query"]),
            model=model,
            retriever=retriever,
            session_id=str(case["session_id"]),
            session_store=session_store,
            trace_store=trace_store,
        )
        summaries.append(
            _summarize_case(
                case,
                result,
                output_dir=output_dir,
                trace_store=trace_store,
                session_store=session_store,
            )
        )
    completed = sum(1 for item in summaries if item["status"] == "ok")
    return {
        "attempted": len(cases),
        "completed": completed,
        "planned": len(cases),
        "status": "completed" if completed == len(cases) else "incomplete",
        "reason": (
            "使用配置的真实 OpenAI 兼容端点和本地 BM25 检索执行；"
            "用量以服务返回为准。"
        ),
        "cases": summaries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m myagent.replay",
        description="回放 D06 四轮开发示例、两条负例与检索故障注入",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "replays" / "d06-offline",
        help="回放输出目录（保存 sessions、traces 与 replay_summary.json）",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="离线回放夹具 JSON 路径",
    )
    parser.add_argument(
        "--demo",
        type=Path,
        default=DEFAULT_DEMO_PATH,
        help="开发样例 data/demo.jsonl 路径",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="改为调用真实模型端点（需要 PAPERHELPER_BASE_URL 与 PAPERHELPER_API_KEY）",
    )
    args = parser.parse_args(argv)
    summary = run_demo_replay(
        args.output,
        fixture_path=args.fixture,
        demo_path=args.demo,
        real_call=args.real,
    )
    offline = summary["offline_replay"]
    real = summary["real_calls"]
    print(
        f"离线回放完成：{offline['completed']}/{offline['attempted']} 条通过预期；"
        f"模式={offline['mode']}"
    )
    if offline.get("failure_injection"):
        failure = offline["failure_injection"]
        print(
            "故障注入：最早失败阶段="
            f"{failure['earliest_failing_stage']}；"
            f"跳过生成={'是' if failure['skip_reasons'].get('Generate') else '否'}"
        )
    print(
        f"真实调用完成：{real['completed']}/{real['planned']} 条；"
        f"状态={real['status']}；{real.get('reason', '')}"
    )
    print(f"回放汇总：{summary['summary_path']}")
    exit_code = (
        0 if offline["completed"] == offline["attempted"] else 1
    )
    if args.real and not (
        real.get("status") == "completed"
        and real.get("completed") == real.get("planned")
    ):
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
