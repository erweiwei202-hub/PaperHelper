"""论文 Agent 的统一交互与批量命令。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from myagent.agent.store import AgentSessionStore, AgentStoreError
from myagent.agent.runner import (
    AgentConfig,
    format_agent_result,
    history_from_session_archive,
    run_agent_turn,
)
from myagent.common.review_common import read_jsonl_objects
from myagent.corpus.loader import PROJECT_ROOT
from myagent.cli.common import non_negative_integer, positive_integer


def _add_agent_options(command: Any) -> None:
    command.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "paper-agent" / "local",
        help="会话与追踪存档目录（不会自动改写成正式实验报告）",
    )
    command.add_argument(
        "--context-strategy",
        choices=("A", "B"),
        default="B",
        help="上下文策略；B 增加结构化记忆、证据目录和按需回查",
    )
    command.add_argument(
        "--max-input-tokens", type=positive_integer, default=16000
    )
    command.add_argument(
        "--reserve-output-tokens",
        type=positive_integer,
        default=1024,
    )
    command.add_argument("--max-model-calls", type=positive_integer, default=6)
    command.add_argument("--max-searches", type=positive_integer, default=2)
    command.add_argument("--max-tool-calls", type=positive_integer, default=5)
    command.add_argument(
        "--max-turn-seconds", dest="timeout_seconds", type=float, default=90.0
    )
    command.add_argument(
        "--recent-turns", type=non_negative_integer, default=3
    )


def register_parsers(commands: Any) -> None:
    paper_agent = commands.add_parser(
        "paper-agent", help="统一论文 Agent 工具循环、交互与批量入口"
    )
    actions = paper_agent.add_subparsers(dest="paper_agent_action", required=True)

    run = actions.add_parser("run", help="执行一轮问答")
    run.add_argument("--message", required=True, help="用户本轮原问")
    run.add_argument("--session-id", default=None)
    run.add_argument("--turn-id", default=None)
    run.add_argument("--attempt-id", default=None)
    run.add_argument("--json", action="store_true")
    _add_agent_options(run)

    chat = actions.add_parser("chat", help="在同一会话内连续输入问题")
    chat.add_argument("--session-id", default=None)
    chat.add_argument("--json", action="store_true")
    _add_agent_options(chat)

    batch = actions.add_parser(
        "batch", help="逐行提交 message，会话和轮次 ID 可显式指定"
    )
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--summary", type=Path, default=None)
    _add_agent_options(batch)

    recover = actions.add_parser(
        "recover", help="封存中断尝试并列出已计分轮次"
    )
    recover.add_argument("--session-id", required=True)
    _add_agent_options(recover)


def agent_config_from_args(args: Any) -> AgentConfig:
    return AgentConfig(
        max_model_calls=args.max_model_calls,
        max_searches=args.max_searches,
        max_tool_calls=args.max_tool_calls,
        max_input_tokens=args.max_input_tokens,
        max_turn_seconds=args.timeout_seconds,
        final_top_k=5,
        context_strategy=args.context_strategy.upper(),
        recent_turns=args.recent_turns,
        reserve_output_tokens=args.reserve_output_tokens,
    )


def _history_for_store(
    store: AgentSessionStore, session_id: str | None
) -> list[dict[str, Any]]:
    if not session_id:
        return []
    return history_from_session_archive(store.load(session_id))


def _render(result: dict[str, Any], *, as_json: bool) -> str:
    if as_json:
        return json.dumps(result, ensure_ascii=False, indent=2)
    return format_agent_result(result)


def _archived_batch_result(
    store: AgentSessionStore,
    session_id: str,
    turn_id: str,
    attempt_id: str | None,
) -> dict[str, Any] | None:
    session = store.load(session_id)
    turn = next(
        (item for item in session["turns"] if item["turn_id"] == turn_id),
        None,
    )
    if turn is None:
        return None
    selected_id = attempt_id or turn.get("scoring_attempt_id")
    if selected_id is None:
        return None
    attempt = next(
        (item for item in turn["attempts"] if item["attempt_id"] == selected_id),
        None,
    )
    if attempt is None:
        return None
    events = attempt.get("termination_events") or []
    termination = events[-1] if events and isinstance(events[-1], dict) else {}
    return {
        "turn_id": turn_id,
        "session_id": session_id,
        "attempt_id": selected_id,
        "message": turn["message"],
        "status": attempt["status"],
        "action": attempt.get("action"),
        "answer": attempt.get("answer", ""),
        "claims": attempt.get("claims", []),
        "gaps": attempt.get("gaps", []),
        "evidence": attempt.get("evidence", []),
        "citations": attempt.get("citations", []),
        "rejected_claims": attempt.get("rejected_claims", []),
        "usage": attempt.get("usage", {}),
        "error": attempt.get("error"),
        "termination_reason": termination.get("reason"),
        "reused": True,
    }


def _batch_identities(
    input_path: Path | str,
    position: int,
    record: dict[str, Any],
) -> tuple[str, str]:
    explicit_session = record.get("session_id")
    explicit_turn = record.get("turn_id")
    unit_id = record.get("unit_id")
    basis = (
        {
            "unit_id": unit_id,
            "session_id": explicit_session,
            "message": record["message"],
        }
        if isinstance(unit_id, str) and unit_id.strip()
        else {
            "input": str(Path(input_path).resolve()),
            "line": position,
            "session_id": explicit_session,
            "message": record["message"],
        }
    )
    digest = hashlib.sha256(
        json.dumps(
            basis,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:24]
    session_id = explicit_session or f"batch-{digest}"
    turn_id = explicit_turn or (
        f"unit-{unit_id}"
        if isinstance(unit_id, str) and unit_id.strip()
        else f"batch-{digest}"
    )
    return session_id, turn_id


def _run_paper_agent_command(
    args: Any,
    *,
    model: Any = None,
    retriever: Any = None,
    input_stream: Any = None,
    output_stream: Any = None,
) -> int:
    stream_in = input_stream if input_stream is not None else sys.stdin
    stream_out = output_stream if output_stream is not None else sys.stdout
    store = AgentSessionStore(args.run_dir)
    config = agent_config_from_args(args)

    if args.paper_agent_action == "recover":
        recovered = store.recover(args.session_id)
        print(json.dumps(recovered, ensure_ascii=False, indent=2), file=stream_out)
        return 0

    if args.paper_agent_action == "run":
        history = _history_for_store(store, args.session_id)
        result = run_agent_turn(
            args.message,
            model=model,
            retriever=retriever,
            session_id=args.session_id,
            history=history,
            config=config,
            turn_id=args.turn_id,
            attempt_id=args.attempt_id,
            store=store,
        )
        print(_render(result, as_json=args.json), file=stream_out)
        return 0 if result.get("status") == "ok" else 1

    if args.paper_agent_action == "chat":
        session_id = args.session_id
        while True:
            stream_out.write("问题（空行退出）> ")
            stream_out.flush()
            line = stream_in.readline()
            if line == "":
                break
            message = line.rstrip("\r\n")
            if not message.strip():
                break
            history = _history_for_store(store, session_id)
            result = run_agent_turn(
                message,
                model=model,
                retriever=retriever,
                session_id=session_id,
                history=history,
                config=config,
                store=store,
            )
            session_id = result["session_id"]
            print(_render(result, as_json=args.json), file=stream_out)
        return 0

    if args.paper_agent_action == "batch":
        records = read_jsonl_objects(args.input, "Agent 批量输入")
        results: list[dict[str, Any]] = []
        for position, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"批量输入第 {position} 行必须是对象")
            message = record.get("message")
            if not isinstance(message, str) or not message.strip():
                raise ValueError(f"批量输入第 {position} 行缺少 message")
            session_id = record.get("session_id")
            if session_id is not None and not isinstance(session_id, str):
                raise ValueError(f"批量输入第 {position} 行 session_id 非法")
            session_id, turn_id = _batch_identities(
                args.input, position, record
            )
            archived = _archived_batch_result(
                store,
                session_id,
                turn_id,
                record.get("attempt_id"),
            )
            if archived is not None:
                results.append(archived)
                continue
            history = _history_for_store(store, session_id)
            results.append(
                run_agent_turn(
                    message,
                    model=model,
                    retriever=retriever,
                    session_id=session_id,
                    history=history,
                    config=config,
                    turn_id=turn_id,
                    attempt_id=record.get("attempt_id"),
                    store=store,
                )
            )
        summary = {
            "schema_version": 1,
            "input": str(args.input),
            "planned": len(records),
            "completed": len(results),
            "reused": sum(item.get("reused") is True for item in results),
            "ok": sum(item.get("status") == "ok" for item in results),
            "error": sum(item.get("status") != "ok" for item in results),
            "results": results,
        }
        if args.summary is not None:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=stream_out)
        return 0 if summary["error"] == 0 else 1

    raise ValueError(f"未知 paper-agent 操作：{args.paper_agent_action}")


def run_paper_agent_command(
    args: Any,
    *,
    model: Any = None,
    retriever: Any = None,
    input_stream: Any = None,
    output_stream: Any = None,
) -> int:
    stream_out = output_stream if output_stream is not None else sys.stdout
    try:
        return _run_paper_agent_command(
            args,
            model=model,
            retriever=retriever,
            input_stream=input_stream,
            output_stream=output_stream,
        )
    except AgentStoreError as error:
        diagnostic = {
            "error": {
                "kind": error.kind,
                "message": error.message,
                "session_id": error.session_id,
                "path": str(error.path) if error.path is not None else None,
            }
        }
        print(json.dumps(diagnostic, ensure_ascii=False, indent=2), file=stream_out)
        return 2
