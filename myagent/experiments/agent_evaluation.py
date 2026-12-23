"""QA-pilot 与 M1 的可恢复编排、匿名评审和成绩交付。"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import tempfile
import threading
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from myagent.agent.context import MEMORY_MESSAGE_PREFIX, estimate_tokens
from myagent.agent.runner import (
    AgentConfig,
    history_from_session_archive,
    run_agent_turn,
)
from myagent.agent.store import AgentSessionStore
from myagent.evaluation.agent_datasets import (
    load_dataset_payload,
    load_project_paper_split,
    validate_agent_development_dataset,
    validate_m1_dataset,
    validate_qa_dataset,
)
from myagent.evaluation.agent_eval import (
    AgentEvaluationError,
    _atomic_write,
    canonical_sha256,
    read_json,
)
from myagent.evaluation.agent_scoring import (
    attempts_for_unit,
    build_review_sample,
    call_judge,
    compute_reports,
    current_program_sha256,
    program_version_manifest,
    verify_run,
)
from myagent.experiments.offline_agent_eval import (
    OfflineCorpusRetriever,
    OfflineFixedModel,
    OfflineSemanticJudge,
)
from myagent.llm.client import OpenAICompatibleClient, load_model_config
from myagent.llm.client import ModelResult
from myagent.retrieval.strategy import StrategyRetriever


EVAL_SCHEMA_VERSION = 2
DEFAULT_RUNS_ROOT = Path("runs") / "paper-agent"
SUPPORTED_CARDS = (
    "QA-pilot",
    "Q",
    "D",
    "F",
    "C-8k",
    "C-16k",
    "N-8k",
    "N-16k",
    "M1",
)


def _card_definitions() -> dict[str, dict[str, Any]]:
    return {
        "QA-pilot": {
            "card_version": "v0.1",
            "dataset_kind": "qa",
            "description": "通用开发探索基线：B 上下文、最近 3 轮、slot 写入。",
            "configs": [
                {
                    "id": "slot",
                    "label": "QA-pilot 基线（B，slot）",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                }
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": None,
        },
        "Q": {
            "card_version": "v0.2",
            "dataset_kind": "main_qa",
            "description": (
                "主问答探索：同题自然会话，仅切换每轮最多一次与最多两次搜索。"
            ),
            "configs": [
                {
                    "id": "zq1",
                    "label": "Q 最大搜索 1 次",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "max_searches": 1,
                },
                {
                    "id": "zq2",
                    "label": "Q 最大搜索 2 次",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "max_searches": 2,
                },
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 720,
        },
        "D": {
            "card_version": "v0.2",
            "dataset_kind": "decision",
            "description": (
                "决策探索：固定决策前状态，按首个动作的可接受集合判分。"
            ),
            "configs": [
                {
                    "id": "zd0",
                    "label": "D 固定状态基线",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "max_searches": 2,
                }
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 120,
        },
        "F": {
            "card_version": "v0.2",
            "dataset_kind": "fault",
            "description": (
                "故障恢复探索：同一固定状态配对自然工具返回与单次故障。"
            ),
            "configs": [
                {
                    "id": "zf0",
                    "label": "F 自然工具返回",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "max_searches": 2,
                },
                {
                    "id": "zf1",
                    "label": "F 单次故障注入",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "max_searches": 2,
                },
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 216,
        },
        "C-8k": {
            "card_version": "v0.2",
            "dataset_kind": "long_context",
            "description": (
                "长对话探索：8K 档从空会话比较 A 与 B 上下文策略。"
            ),
            "configs": [
                {
                    "id": "zc8a",
                    "label": "8K A：只注入最近窗口与工具结果",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 8_192,
                    "context_strategy": "A",
                },
                {
                    "id": "zc8b",
                    "label": "8K B：目录、回查与分字段记忆",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 8_192,
                    "context_strategy": "B",
                },
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 384,
        },
        "C-16k": {
            "card_version": "v0.2",
            "dataset_kind": "long_context",
            "description": (
                "长对话探索：16K 档从空会话比较 A 与 B 上下文策略。"
            ),
            "configs": [
                {
                    "id": "zc16a",
                    "label": "16K A：只注入最近窗口与工具结果",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "context_strategy": "A",
                },
                {
                    "id": "zc16b",
                    "label": "16K B：目录、回查与分字段记忆",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "context_strategy": "B",
                },
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 384,
        },
        "N-8k": {
            "card_version": "v0.1",
            "dataset_kind": "long_context",
            "description": (
                "8K 原生摘要参考：B 上下文加预算触发的旧对话模型摘要。"
            ),
            "configs": [
                {
                    "id": "zn8",
                    "label": "8K N：B 加原生会话摘要",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 8_192,
                    "context_strategy": "N",
                }
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "N",
            },
            "approved_test_model_call_cap": 192,
        },
        "N-16k": {
            "card_version": "v0.1",
            "dataset_kind": "long_context",
            "description": (
                "16K 原生摘要参考：B 上下文加预算触发的旧对话模型摘要。"
            ),
            "configs": [
                {
                    "id": "zn16",
                    "label": "16K N：B 加原生会话摘要",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 16_000,
                    "context_strategy": "N",
                }
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "N",
            },
            "approved_test_model_call_cap": 192,
        },
        "M1": {
            "card_version": "v0.1",
            "dataset_kind": "m1",
            "description": "固定历史记忆更新对照：只切换 shared 与 slot 写入。",
            "configs": [
                {
                    "id": "shared",
                    "label": "B-shared 基线",
                    "memory_write_strategy": "shared",
                    "max_input_tokens": 8_192,
                },
                {
                    "id": "slot",
                    "label": "B-slot 候选",
                    "memory_write_strategy": "slot",
                    "max_input_tokens": 8_192,
                },
            ],
            "per_turn_limits": {
                "max_model_calls": 6,
                "max_searches": 2,
                "max_tool_calls": 5,
                "max_turn_seconds": 90,
                "recent_turns": 3,
                "reserve_output_tokens": 1_024,
                "context_strategy": "B",
            },
            "approved_test_model_call_cap": 192,
        },
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _safe_run_id(run_id: str) -> str:
    if (
        not isinstance(run_id, str)
        or not run_id
        or Path(run_id).name != run_id
        or run_id in {".", ".."}
        or any(character in run_id for character in ("/", "\\", ":"))
    ):
        raise AgentEvaluationError(
            f"run_id 无效：{run_id!r}；只能使用文件名内的字符，重试时换一个名称"
        )
    return run_id


def _default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"eval-{stamp}-{uuid.uuid4().hex[:6]}"


@contextmanager
def _run_lock(run_dir: Path) -> Iterator[None]:
    """以系统文件锁串行化同一 run_id 的并发写入。"""

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir.parent / f".{run_dir.name}.lock"
    handle = open(lock_path, "a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


class _RunBudget:
    """在进程中断前后共同记账，并在调用前阻断会越过上限的请求。"""

    def __init__(
        self,
        run_dir: Path,
        *,
        pricing: Mapping[str, Any] | None,
        max_cost_usd: float | None,
        max_tested_model_calls: int,
    ) -> None:
        self.path = run_dir / "budget.json"
        self.pricing = copy.deepcopy(dict(pricing)) if pricing else None
        self.max_cost_usd = max_cost_usd
        self.max_tested_model_calls = max_tested_model_calls
        self._lock = threading.RLock()
        self._active: dict[str, dict[str, Any]] = {}
        carried_inflight: Any = None
        if self.path.exists():
            payload = read_json(self.path, description="运行预算记录")
            if not isinstance(payload, Mapping):
                raise AgentEvaluationError("budget.json 根节点必须为对象")
            self.model_calls = int(payload.get("tested_model_calls", 0))
            self.cost_usd = float(payload.get("cost_usd", 0.0))
            carried_inflight = copy.deepcopy(payload.get("inflight"))
        else:
            self.model_calls = 0
            self.cost_usd = 0.0
        carried = (
            list(carried_inflight)
            if isinstance(carried_inflight, list)
            else [carried_inflight]
        )
        if any(isinstance(item, Mapping) for item in carried):
            # 上次进程可能在服务端已接收请求后才崩溃，因此按保守上限计入。
            self.cost_usd += sum(
                float(item.get("cost_upper_usd", 0.0))
                for item in carried
                if isinstance(item, Mapping)
            )
            self._write()

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "tested_model_calls": self.model_calls,
            "cost_usd": round(self.cost_usd, 10),
            "inflight": copy.deepcopy(list(self._active.values())) or None,
            "limits": {
                "max_tested_model_calls": self.max_tested_model_calls,
                "max_cost_usd": self.max_cost_usd,
            },
        }

    def _write(self) -> None:
        _atomic_write(self.path, _json_bytes(self._payload()))

    def _usage_cost(self, usage: Any) -> float | None:
        if not isinstance(usage, Mapping) or not self.pricing:
            return None
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        if (
            isinstance(input_tokens, bool)
            or isinstance(output_tokens, bool)
            or not isinstance(input_tokens, int)
            or not isinstance(output_tokens, int)
        ):
            return None
        return (
            input_tokens
            * float(self.pricing["input_usd_per_million"])
            / 1_000_000
            + output_tokens
            * float(self.pricing["output_usd_per_million"])
            / 1_000_000
        )

    def reserve(
        self,
        *,
        kind: str,
        input_tokens: int,
        output_token_reserve: int,
    ) -> dict[str, Any]:
        with self._lock:
            next_calls = self.model_calls + (kind == "tested")
            if next_calls > self.max_tested_model_calls:
                raise AgentEvaluationError(
                    "被测模型调用上限已用尽；请保留当前尝试，经新卡确认预算后"
                    "使用新 run_id，现有运行不能悄悄扩大预算"
                )
            cost_upper = 0.0
            if self.pricing:
                cost_upper = (
                    input_tokens
                    * float(self.pricing["input_usd_per_million"])
                    / 1_000_000
                    + output_token_reserve
                    * float(self.pricing["output_usd_per_million"])
                    / 1_000_000
                )
            committed_upper = self.cost_usd + sum(
                float(item.get("cost_upper_usd", 0.0))
                for item in self._active.values()
            )
            if (
                self.max_cost_usd is not None
                and committed_upper + cost_upper
                > self.max_cost_usd + 1e-12
            ):
                raise AgentEvaluationError(
                    f"本次调用可能越过费用上限 {self.max_cost_usd:.6f} USD："
                    f"已记账 {self.cost_usd:.6f}，在途保守上限 "
                    f"{committed_upper - self.cost_usd:.6f}，"
                    f"本次上限 {cost_upper:.6f}；"
                    "已阻止外部调用，请保留证据并使用新卡预算"
                )
            reservation_id = uuid.uuid4().hex
            self.model_calls = next_calls
            self._active[reservation_id] = {
                "reservation_id": reservation_id,
                "kind": kind,
                "cost_upper_usd": cost_upper,
                "input_tokens_estimated": input_tokens,
                "output_token_reserve": output_token_reserve,
            }
            self._write()
            return {
                "reservation_id": reservation_id,
                "cost_upper_usd": cost_upper,
            }

    def settle(
        self,
        *,
        reservation_id: str,
        kind: str,
        usage: Any,
        cost_upper: float,
    ) -> None:
        with self._lock:
            self._active.pop(reservation_id, None)
            actual = self._usage_cost(usage)
            self.cost_usd += actual if actual is not None else cost_upper
            self._write()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_upper = sum(
                float(item.get("cost_upper_usd", 0.0))
                for item in self._active.values()
            )
            return {
                **self._payload(),
                "tested_model_calls": self.model_calls,
                "cost_remaining_usd": (
                    max(
                        0.0,
                        float(self.max_cost_usd)
                        - self.cost_usd
                        - active_upper,
                    )
                    if self.max_cost_usd is not None
                    else None
                ),
            }


class _BudgetedModel:
    """包装被测模型或裁判，保留原协议并应用共同预算账本。"""

    def __init__(
        self,
        inner: Any,
        *,
        budget: _RunBudget,
        kind: str,
        output_token_reserve: int,
    ) -> None:
        self.inner = inner
        self.budget = budget
        self.kind = kind
        self.output_token_reserve = output_token_reserve
        self.config = getattr(inner, "config", None)

    def complete_json(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stage: str,
        timeout_seconds: float | None = None,
    ) -> Any:
        input_tokens = estimate_tokens(
            json.dumps(
                list(messages),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        try:
            reservation = self.budget.reserve(
                kind=self.kind,
                input_tokens=input_tokens,
                output_token_reserve=self.output_token_reserve,
            )
        except AgentEvaluationError as error:
            return ModelResult(
                stage=stage,
                ok=False,
                content=None,
                model=getattr(self.config, "model", "unknown"),
                usage={},
                elapsed_ms=0.0,
                error_kind="budget_exceeded",
                error=str(error),
            )
        reservation_id = str(reservation["reservation_id"])
        cost_upper = float(reservation["cost_upper_usd"])
        complete = self.inner.complete_json
        parameters = inspect.signature(complete).parameters
        accepts_keywords = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        kwargs: dict[str, Any] = {"stage": stage}
        if timeout_seconds is not None and (
            accepts_keywords or "timeout_seconds" in parameters
        ):
            kwargs["timeout_seconds"] = timeout_seconds
        if accepts_keywords or "max_tokens" in parameters:
            kwargs["max_tokens"] = self.output_token_reserve
        try:
            result = complete(messages, **kwargs)
        except BaseException:
            self.budget.settle(
                reservation_id=reservation_id,
                kind=self.kind,
                usage=None,
                cost_upper=cost_upper,
            )
            raise
        if isinstance(result, ModelResult):
            ok = result.ok
            usage = result.usage
            model = result.model
            content = result.content
            elapsed_ms = result.elapsed_ms
            status_code = result.status_code
            error_kind = result.error_kind
            error = result.error
            stage_value = result.stage
        elif isinstance(result, Mapping):
            ok = bool(result.get("ok", True))
            usage = result.get("usage")
            model = str(result.get("model", getattr(self.config, "model", "unknown")))
            content = copy.deepcopy(result.get("content", result))
            elapsed_ms = float(result.get("elapsed_ms", 0.0))
            status_code = result.get("status_code")
            error_kind = result.get("error_kind")
            error = result.get("error")
            stage_value = str(result.get("stage", stage))
        else:
            self.budget.settle(
                reservation_id=reservation_id,
                kind=self.kind,
                usage=None,
                cost_upper=cost_upper,
            )
            raise AgentEvaluationError(
                "模型适配器必须返回 ModelResult、映射或由客户端直接返回"
            )
        self.budget.settle(
            reservation_id=reservation_id,
            kind=self.kind,
            usage=usage,
            cost_upper=cost_upper,
        )
        if (
            self.budget.max_cost_usd is not None
            and self.budget.cost_usd > self.budget.max_cost_usd + 1e-12
        ):
            return ModelResult(
                stage=stage_value,
                ok=False,
                content=None,
                model=str(model),
                usage=copy.deepcopy(dict(usage))
                if isinstance(usage, Mapping)
                else {},
                elapsed_ms=elapsed_ms,
                status_code=status_code,
                error_kind="cost_limit_exceeded",
                error=(
                    "服务返回的实际用量已使累计费用超过上限；"
                    "本轮响应不进入评分，请保留记录并更新预算卡"
                ),
            )
        return result


def _validate_dataset_for_card(
    card: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    authoritative_split = load_project_paper_split()
    declared_split = payload.get("paper_split")
    if declared_split != authoritative_split:
        raise AgentEvaluationError(
            "题库 paper_split 与 data/split.json 的项目划分不一致；"
            "请先恢复同一划分再运行"
        )
    if card == "M1":
        return validate_m1_dataset(payload, paper_split=authoritative_split)
    collections = {
        "Q": "main_qa",
        "D": "decision",
        "F": "fault",
        "C-8k": "long_context",
        "C-16k": "long_context",
        "N-8k": "long_context",
        "N-16k": "long_context",
    }
    if card in collections:
        return validate_agent_development_dataset(
            payload,
            collection=collections[card],
            paper_split=authoritative_split,
        )
    return validate_qa_dataset(payload, paper_split=authoritative_split)


def _prepare_dataset_for_card(
    card: str,
    dataset_loaded: Mapping[str, Any],
) -> dict[str, Any]:
    """为单卡筛选集合，并保存与原完整题库不同的运行快照身份。"""

    collection = {
        "Q": "main_qa",
        "D": "decision",
        "F": "fault",
        "C-8k": "long_context",
        "C-16k": "long_context",
        "N-8k": "long_context",
        "N-16k": "long_context",
    }.get(card)
    result = copy.deepcopy(dict(dataset_loaded))
    if collection is None:
        return result
    payload = copy.deepcopy(dict(result["payload"]))
    records = payload.get("records")
    if not isinstance(records, list):
        raise AgentEvaluationError(f"{card} 题库缺少 records 数组")
    payload["records"] = [
        record
        for record in records
        if isinstance(record, Mapping)
        and record.get("collection") == collection
    ]
    result["source_content_sha256"] = result["content_sha256"]
    result["content_sha256"] = canonical_sha256(payload)
    result["payload"] = payload
    result["collection_filter"] = collection
    return result


def _agent_config_payload(
    card_definition: Mapping[str, Any],
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    limits = dict(card_definition["per_turn_limits"])
    return AgentConfig(
        max_model_calls=int(limits["max_model_calls"]),
        max_searches=int(
            configuration.get("max_searches", limits["max_searches"])
        ),
        max_tool_calls=int(limits["max_tool_calls"]),
        max_input_tokens=int(configuration["max_input_tokens"]),
        max_turn_seconds=float(limits["max_turn_seconds"]),
        context_strategy=str(
            configuration.get(
                "context_strategy", limits["context_strategy"]
            )
        ),
        recent_turns=int(limits["recent_turns"]),
        reserve_output_tokens=int(limits["reserve_output_tokens"]),
        memory_write_strategy=str(configuration["memory_write_strategy"]),
    ).to_dict()


def _resource_identity() -> dict[str, str]:
    return StrategyRetriever(strategy="p1-b").current_resource_identity()


def _model_metadata(
    *,
    card: str,
    mode: str,
    config_id: str,
    pricing: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if mode == "offline":
        return {
            "source": "offline_fixed_response",
            "name": f"offline-fixed-{card}",
            "snapshot": "deterministic-local-v1",
            "sampling": {"temperature": 0},
            "pricing": None,
        }
    model_config = load_model_config()
    public_pricing: dict[str, Any] | None = None
    if isinstance(pricing, Mapping):
        public_pricing = {
            key: pricing[key]
            for key in (
                "input_usd_per_million",
                "output_usd_per_million",
            )
            if isinstance(pricing.get(key), (int, float))
        }
        if len(public_pricing) != 2:
            public_pricing = None
    return {
        "source": "live_model",
        "name": model_config.model,
        "snapshot": model_config.model,
        "endpoint": model_config.base_url,
        "sampling": {"temperature": 0},
        "pricing": public_pricing,
        "configuration_id": config_id,
    }


def _judge_metadata(
    *,
    mode: str,
    card: str,
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if mode == "offline":
        return {
            "source": "offline_fixed_judge",
            "name": "offline-semantic-judge-v1",
            "independent_session": True,
            "pricing": None,
        }
    config = load_model_config()
    public_pricing: dict[str, Any] | None = None
    if isinstance(pricing, Mapping):
        public_pricing = {
            key: pricing[key]
            for key in (
                "input_usd_per_million",
                "output_usd_per_million",
            )
            if isinstance(pricing.get(key), (int, float))
        }
        if len(public_pricing) != 2:
            public_pricing = None
    return {
        "source": "live_model",
        "name": config.model,
        "snapshot": config.model,
        "endpoint": config.base_url,
        "independent_session": True,
        "pricing": public_pricing,
    }


def _build_plan_units(
    *,
    card: str,
    card_definition: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    configurations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    if card in {
        "QA-pilot",
        "Q",
        "C-8k",
        "C-16k",
        "N-8k",
        "N-16k",
    }:
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for record in records:
            groups[str(record["session_id"])].append(record)
        neutral_sessions = {
            source_id: f"s{index:02d}"
            for index, source_id in enumerate(sorted(groups), start=1)
        }
        for configuration in configurations:
            for source_session in sorted(groups):
                ordered = sorted(
                    groups[source_session], key=lambda item: int(item["round"])
                )
                neutral_session = neutral_sessions[source_session]
                for record in ordered:
                    turn_id = f"t{int(record['round']):02d}"
                    driver = record["driver"]
                    units.append(
                        {
                            "unit_id": str(record["id"]),
                            "record_id": str(record["id"]),
                            "config_id": str(configuration["id"]),
                            "internal_session_id": neutral_session,
                            "turn_id": turn_id,
                            "round": int(record["round"]),
                            "agent_config": copy.deepcopy(
                                dict(configuration["agent_config"])
                            ),
                            "execution_input": {
                                "question": driver["question"],
                                "history_mode": driver["history_mode"],
                                "visible_history": copy.deepcopy(
                                    driver.get("visible_history", [])
                                ),
                                "initial_sources": copy.deepcopy(
                                    driver.get("visible_sources", [])
                                ),
                                "initial_catalog": copy.deepcopy(
                                    driver.get("prior_evidence_catalog", [])
                                ),
                                "initial_system_messages": [],
                            },
                            "attempts": [],
                            "selected_attempt_id": None,
                            "execution_status": "pending",
                        }
                    )
    elif card == "M1":
        for configuration in configurations:
            for index, record in enumerate(records, start=1):
                neutral_session = f"m{index:02d}"
                driver = record["driver"]
                units.append(
                    {
                        "unit_id": str(record["id"]),
                        "record_id": str(record["id"]),
                        "config_id": str(configuration["id"]),
                        "internal_session_id": neutral_session,
                        "turn_id": "t01",
                        "round": None,
                        "agent_config": copy.deepcopy(
                            dict(configuration["agent_config"])
                        ),
                        "execution_input": {
                            "question": driver["question"],
                            "history_mode": "fixed",
                            "visible_history": copy.deepcopy(
                                driver["history"]
                            ),
                            "history_version": driver.get(
                                "history_version"
                            ),
                        },
                        "attempts": [],
                        "selected_attempt_id": None,
                        "execution_status": "pending",
                    }
                )
    else:
        for configuration in configurations:
            for index, record in enumerate(records, start=1):
                neutral_session = (
                    f"d{index:02d}" if card == "D" else f"f{index:02d}"
                )
                driver = record["driver"]
                system_messages: list[str] = []
                for turn in driver.get("visible_history", []):
                    if not isinstance(turn, Mapping):
                        continue
                    if set(turn) == {"role", "content"}:
                        if turn.get("role") == "system":
                            system_messages.append(str(turn.get("content", "")))
                fault_injection = None
                if (
                    card == "F"
                    and str(configuration["id"]) == "zf1"
                ):
                    fault_injection = copy.deepcopy(
                        dict(record["scoring"]["injection"])
                    )
                units.append(
                    {
                        "unit_id": str(record["id"]),
                        "record_id": str(record["id"]),
                        "config_id": str(configuration["id"]),
                        "internal_session_id": neutral_session,
                        "turn_id": "t01",
                        "round": None,
                        "agent_config": copy.deepcopy(
                            dict(configuration["agent_config"])
                        ),
                        "execution_input": {
                            "question": driver["question"],
                            "history_mode": driver["history_mode"],
                            "visible_history": copy.deepcopy(
                                driver.get("visible_history", [])
                            ),
                            "initial_sources": copy.deepcopy(
                                driver.get("visible_sources", [])
                            ),
                            "initial_catalog": copy.deepcopy(
                                driver.get("prior_evidence_catalog", [])
                            ),
                            "initial_system_messages": system_messages,
                        },
                        "fault_injection": fault_injection,
                        "target_paper_ids": copy.deepcopy(
                            record.get("paper_ids", [])
                        ),
                        "attempts": [],
                        "selected_attempt_id": None,
                        "execution_status": "pending",
                    }
                )
    return units


def _plan_summary(
    card: str,
    dataset_summary: Mapping[str, Any],
    plan_units: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    if card == "M1":
        return {
            "target_rounds": int(dataset_summary["unit_count"]),
            "pairs": int(dataset_summary["pair_count"]),
            "controls": sum(dataset_summary["controls"].values()),
            "planned_units": len(plan_units),
        }
    if card in {"Q", "QA-pilot"}:
        return {
            "groups": int(dataset_summary["group_count"]),
            "rounds": int(dataset_summary["unit_count"]),
            "response_rounds": int(dataset_summary["response_units"]),
            "required_points": int(dataset_summary["response_required_points"]),
            "optional_points": int(dataset_summary["response_optional_points"]),
            "planned_units": len(plan_units),
        }
    if card in {"C-8k", "C-16k", "N-8k", "N-16k"}:
        return {
            "target_rounds": int(dataset_summary["unit_count"]),
            "groups": int(dataset_summary["group_count"]),
            "observations": int(dataset_summary.get("observations", 0)),
            "planned_units": len(plan_units),
        }
    if card == "F":
        return {
            "target_units": int(dataset_summary["unit_count"]),
            "pairs": int(dataset_summary["unit_count"]),
            "planned_units": len(plan_units),
        }
    return {
        "target_units": int(dataset_summary["unit_count"]),
        "collection": card,
        "planned_units": len(plan_units),
    }


def _build_identity(
    *,
    card: str,
    card_definition: Mapping[str, Any],
    run_id: str,
    mode: str,
    dataset_loaded: Mapping[str, Any],
    dataset_summary: Mapping[str, Any],
    configurations: Sequence[Mapping[str, Any]],
    judge: Mapping[str, Any],
    resource_identity: Mapping[str, Any],
    program: Mapping[str, Any],
    approval: Mapping[str, Any],
    pricing: Mapping[str, Any] | None,
) -> dict[str, Any]:
    payload = dataset_loaded["payload"]
    return {
        "card_id": card,
        "card_version": card_definition["card_version"],
        "card_description": card_definition["description"],
        "run_id": run_id,
        "mode": mode,
        "dataset": {
            "path": Path(dataset_loaded["path"]).as_posix(),
            "file_sha256": dataset_loaded["file_sha256"],
            "content_sha256": dataset_loaded["content_sha256"],
            "source_content_sha256": dataset_loaded.get(
                "source_content_sha256"
            ),
            "collection_filter": dataset_loaded.get("collection_filter"),
            "dataset_id": payload.get("dataset_id"),
            "paper_split_sha256": canonical_sha256(payload.get("paper_split")),
            "validation": copy.deepcopy(dict(dataset_summary)),
        },
        "configurations": copy.deepcopy(list(configurations)),
        "judge": copy.deepcopy(dict(judge)),
        "resource_identity": copy.deepcopy(dict(resource_identity)),
        "program": copy.deepcopy(dict(program)),
        "budget": {
            "per_turn": copy.deepcopy(card_definition["per_turn_limits"]),
            "planned_tested_model_calls": (
                len(payload["records"])
                * len(configurations)
                * int(card_definition["per_turn_limits"]["max_model_calls"])
            ),
            "approved_test_model_call_cap": (
                card_definition["approved_test_model_call_cap"]
                if mode == "live" and approval.get("live_approved") is True
                else None
            ),
            "pricing": copy.deepcopy(pricing),
        },
        "approval": copy.deepcopy(dict(approval)),
    }


def _build_configurations(
    *,
    card: str,
    card_definition: Mapping[str, Any],
    mode: str,
    pricing: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    configurations: list[dict[str, Any]] = []
    for raw in card_definition["configs"]:
        configuration = copy.deepcopy(dict(raw))
        config_id = str(configuration["id"])
        configuration["agent_config"] = _agent_config_payload(
            card_definition, configuration
        )
        configuration["generation_source"] = (
            "offline_fixed_response" if mode == "offline" else "live_model"
        )
        configuration["retrieval_source"] = (
            "offline_local_chunk_index" if mode == "offline" else "p1-dr"
        )
        configuration["model"] = _model_metadata(
            card=card,
            mode=mode,
            config_id=config_id,
            pricing=pricing,
        )
        configuration["pricing"] = copy.deepcopy(pricing)
        configurations.append(configuration)
    return configurations


def _input_snapshot_path() -> str:
    return "inputs/dataset.json"


def _initialize_workspace(
    *,
    run_dir: Path,
    card: str,
    card_definition: Mapping[str, Any],
    run_id: str,
    mode: str,
    dataset_loaded: Mapping[str, Any],
    dataset_summary: Mapping[str, Any],
    configurations: Sequence[Mapping[str, Any]],
    judge_metadata: Mapping[str, Any],
    resource_identity: Mapping[str, Any],
    approval: Mapping[str, Any],
    pricing: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    program = program_version_manifest()
    identity = _build_identity(
        card=card,
        card_definition=card_definition,
        run_id=run_id,
        mode=mode,
        dataset_loaded=dataset_loaded,
        dataset_summary=dataset_summary,
        configurations=configurations,
        judge=judge_metadata,
        resource_identity=resource_identity,
        program=program,
        approval=approval,
        pricing=pricing,
    )
    plan_units = _build_plan_units(
        card=card,
        card_definition=card_definition,
        records=dataset_loaded["payload"]["records"],
        configurations=configurations,
    )
    plan = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "card_id": card,
        "run_id": run_id,
        "identity": copy.deepcopy(identity),
        "identity_sha256": canonical_sha256(identity),
        "plan_summary": _plan_summary(card, dataset_summary, plan_units),
        "units": plan_units,
        "status": "prepared",
    }
    manifest = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "card_id": card,
        "card_version": card_definition["card_version"],
        "run_id": run_id,
        "mode": mode,
        "status": "running",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "identity": copy.deepcopy(identity),
        "identity_sha256": canonical_sha256(identity),
        "configurations": copy.deepcopy(list(configurations)),
        "budget": copy.deepcopy(identity["budget"]),
        "judge": copy.deepcopy(judge_metadata),
        "inputs": {
            "dataset_path": identity["dataset"]["path"],
            "dataset_file_sha256": identity["dataset"]["file_sha256"],
            "dataset_content_sha256": identity["dataset"]["content_sha256"],
            "dataset_version": (
                dataset_loaded["payload"].get("dataset_id")
                or Path(dataset_loaded["path"]).stem
            ),
            "dataset_snapshot": _input_snapshot_path(),
            "paper_split_sha256": identity["dataset"][
                "paper_split_sha256"
            ],
            "validation": copy.deepcopy(dict(dataset_summary)),
            "record_unit_mapping": {
                str(record["id"]): str(record["id"])
                for record in dataset_loaded["payload"]["records"]
            },
        },
        "resource_identity": copy.deepcopy(dict(resource_identity)),
        "program": copy.deepcopy(program),
        "program_sha256": program["sha256"],
        "approval": copy.deepcopy(dict(approval)),
        "run_salt": secrets.token_hex(16),
        "raw_index": "raw/index.json",
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        run_dir / _input_snapshot_path(),
        _json_bytes(dataset_loaded["payload"]),
    )
    _atomic_write(
        run_dir / "reviews" / "manual_checks.json",
        _json_bytes({"schema_version": 1, "items": []}),
    )
    _atomic_write(
        run_dir / "reviews" / "adjudications.json",
        _json_bytes({"schema_version": 1, "items": []}),
    )
    _atomic_write(run_dir / "manifest.json", _json_bytes(manifest))
    _atomic_write(run_dir / "plan.json", _json_bytes(plan))
    return manifest, plan


def _current_expected_identity(
    *,
    card: str,
    mode: str,
    dataset_path: Path | str,
    pricing: Mapping[str, Any] | None,
    approval: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    definitions = _card_definitions()
    if card not in definitions:
        raise AgentEvaluationError(
            f"未知实验卡 {card!r}；可选 {', '.join(SUPPORTED_CARDS)}"
        )
    card_definition = definitions[card]
    dataset_loaded = _prepare_dataset_for_card(
        card, load_dataset_payload(dataset_path)
    )
    dataset_summary = _validate_dataset_for_card(
        card, dataset_loaded["payload"]
    )
    configurations = _build_configurations(
        card=card,
        card_definition=card_definition,
        mode=mode,
        pricing=pricing,
    )
    judge_metadata = _judge_metadata(
        mode=mode, card=card, pricing=pricing
    )
    resource_identity = _resource_identity()
    program = program_version_manifest()
    # 运行号和审批范围不参与来源核验；其值从已经保存的 identity 中保留。
    identity = _build_identity(
        card=card,
        card_definition=card_definition,
        run_id="<resume>",
        mode=mode,
        dataset_loaded=dataset_loaded,
        dataset_summary=dataset_summary,
        configurations=configurations,
        judge=judge_metadata,
        resource_identity=resource_identity,
        program=program,
        approval=approval or {},
        pricing=pricing,
    )
    identity.pop("run_id", None)
    identity.pop("approval", None)
    return identity


def _compare_resume_identity(
    manifest: Mapping[str, Any],
    *,
    card: str,
    mode: str,
    dataset_path: Path | str,
    pricing: Mapping[str, Any] | None,
) -> None:
    stored = copy.deepcopy(dict(manifest.get("identity", {})))
    stored.pop("run_id", None)
    stored.pop("approval", None)
    current = _current_expected_identity(
        card=card,
        mode=mode,
        dataset_path=dataset_path,
        pricing=pricing,
        approval=manifest.get("approval"),
    )
    if stored != current:
        changed = sorted(
            key
            for key in set(stored) | set(current)
            if stored.get(key) != current.get(key)
        )
        run_dir = manifest.get("run_id", "<unknown>")
        raise AgentEvaluationError(
            f"运行 {run_dir} 的来源身份已变化：{', '.join(changed)}；"
            "请保留旧证据并使用新 run_id 重跑，或恢复对应题库、语料与程序版本"
        )


def _load_existing(
    run_dir: Path,
    *,
    expected_identity: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = read_json(run_dir / "manifest.json", description="运行清单")
    plan = read_json(run_dir / "plan.json", description="运行计划")
    if not isinstance(manifest, dict) or not isinstance(plan, dict):
        raise AgentEvaluationError("manifest.json 或 plan.json 根节点不是对象")
    if (
        manifest.get("schema_version") != EVAL_SCHEMA_VERSION
        or plan.get("schema_version") != EVAL_SCHEMA_VERSION
    ):
        raise AgentEvaluationError(
            "运行产物版本不兼容；请保留旧目录并用新 run_id 重跑"
        )
    if (
        manifest.get("identity") != plan.get("identity")
        or manifest.get("identity_sha256")
        != canonical_sha256(manifest["identity"])
        or plan.get("identity_sha256") != manifest.get("identity_sha256")
    ):
        raise AgentEvaluationError("manifest.json 与 plan.json 的来源身份不一致")
    if manifest.get("identity") != expected_identity:
        raise AgentEvaluationError(
            f"运行 {manifest.get('run_id')} 的来源身份与当前输入或程序不同；"
            "请恢复原版本，或换 run_id 新建"
        )
    if not isinstance(plan.get("units"), list):
        raise AgentEvaluationError("plan.json 缺少 units 数组")
    return manifest, plan


def _session_path(store: AgentSessionStore, session_id: str) -> Path:
    return store.path_for(session_id)


def _raw_paths(config_id: str, session_id: str) -> dict[str, str]:
    return {
        "session": (
            Path("raw") / config_id / "sessions" / f"{session_id}.json"
        ).as_posix(),
        "trace": (
            Path("raw") / config_id / "traces" / f"{session_id}.jsonl"
        ).as_posix(),
    }


def _archive_or_new(store: AgentSessionStore, session_id: str) -> dict[str, Any]:
    path = _session_path(store, session_id)
    if not path.exists():
        return {
            "session_id": session_id,
            "turns": [],
        }
    return store.load(session_id)


def _refresh_plan_unit(
    plan_unit: dict[str, Any],
    archive: Mapping[str, Any],
) -> None:
    result = attempts_for_unit(plan_unit, archive)
    normalized_by_id = {
        item["attempt_id"]: copy.deepcopy(item)
        for item in result["attempts"]
    }
    attempts = []
    for existing in plan_unit.get("attempts", []):
        if not isinstance(existing, Mapping):
            continue
        attempt_id = str(existing.get("attempt_id"))
        if attempt_id in normalized_by_id:
            attempts.append(normalized_by_id.pop(attempt_id))
        else:
            attempts.append(copy.deepcopy(dict(existing)))
    attempts.extend(normalized_by_id.values())
    plan_unit["attempts"] = attempts
    plan_unit["selected_attempt_id"] = result["selected_attempt_id"]
    if result["selected_attempt_id"]:
        plan_unit["execution_status"] = "completed"
    elif any(
        attempt.get("status") in {"failed", "timeout", "cancelled"}
        for attempt in attempts
    ):
        plan_unit["execution_status"] = "missing"
    else:
        plan_unit["execution_status"] = "pending"


def _natural_history_ready(
    plan: Mapping[str, Any],
    *,
    config_id: str,
    session_id: str,
    turn_id: str,
) -> bool:
    current = next(
        unit
        for unit in plan["units"]
        if unit["config_id"] == config_id
        and unit["internal_session_id"] == session_id
        and unit["turn_id"] == turn_id
    )
    current_round = int(current.get("round") or 0)
    for prior in plan["units"]:
        if (
            prior["config_id"] == config_id
            and prior["internal_session_id"] == session_id
            and int(prior.get("round") or 0) < current_round
        ):
            if not prior.get("selected_attempt_id"):
                return False
    return True


def _history_for_unit(
    *,
    plan_unit: Mapping[str, Any],
    archive: Mapping[str, Any],
) -> list[dict[str, Any]]:
    execution = plan_unit["execution_input"]
    if execution["history_mode"] != "natural":
        return [
            {
                "turn_id": copy.deepcopy(turn.get("turn_id")),
                "message": copy.deepcopy(turn.get("message")),
                "answer": copy.deepcopy(turn.get("answer")),
            }
            for turn in execution.get("visible_history", [])
            if isinstance(turn, Mapping)
            and (
                "message" in turn
                or "answer" in turn
            )
        ]
    return history_from_session_archive(archive)


def _write_raw_index(run_dir: Path) -> str:
    raw = run_dir / "raw"
    files: list[dict[str, Any]] = []
    for path in sorted(
        (item for item in raw.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(raw).as_posix(),
    ):
        relative = path.relative_to(raw).as_posix()
        if relative == "index.json" or relative.endswith(".lock"):
            continue
        data = path.read_bytes()
        files.append(
            {
                "path": relative,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    index = {
        "schema_version": 1,
        "files": files,
        "files_sha256": canonical_sha256(files),
    }
    _atomic_write(raw / "index.json", _json_bytes(index))
    return canonical_sha256(index)


def _verify_raw_index(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    raw = run_dir / "raw"
    index_path = run_dir / str(manifest.get("raw_index", "raw/index.json"))
    if not index_path.exists():
        return
    index = read_json(index_path, description="原始存档索引")
    if not isinstance(index, Mapping) or not isinstance(index.get("files"), list):
        raise AgentEvaluationError("raw/index.json 格式无效")
    if index.get("files_sha256") != canonical_sha256(index["files"]):
        raise AgentEvaluationError("raw/index.json 文件列表摘要损坏")
    expected = {
        item.get("path"): item
        for item in index["files"]
        if isinstance(item, Mapping)
    }
    actual = {
        path.relative_to(raw).as_posix()
        for path in raw.rglob("*")
        if path.is_file()
        and path.relative_to(raw).as_posix() != "index.json"
        and not path.name.endswith(".lock")
    }
    if set(expected) != actual:
        raise AgentEvaluationError(
            "raw/ 文件集合与存档索引不一致；请核对新增/缺失文件并重试 verify"
        )
    for relative in sorted(actual):
        data = (raw / relative).read_bytes()
        item = expected[relative]
        if hashlib.sha256(data).hexdigest() != item.get("sha256"):
            raise AgentEvaluationError(
                f"原始文件摘要被改动：raw/{relative}；从备份恢复后重试 verify"
            )
    if manifest.get("raw_index_sha256") is not None:
        if canonical_sha256(index) != manifest.get("raw_index_sha256"):
            raise AgentEvaluationError("manifest 记录的 raw 索引摘要与当前索引不一致")


def _recover_incomplete_raw_index(
    run_dir: Path, manifest: dict[str, Any]
) -> None:
    """未完成运行续跑时记录旧索引差异并建立新检查点。

    进程可能在原始文件已经落盘、最终索引尚未写入时中断。恢复不删除旧索引
    或旧状态，而是把差异、上一版索引和新检查点一起保留；已完成运行仍由
    ``_verify_raw_index`` 严格核验。
    """
    try:
        _verify_raw_index(run_dir, manifest)
        return
    except AgentEvaluationError as error:
        recovery_error = str(error)
    raw = run_dir / "raw"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    recovery_dir = raw / "recovery" / f"{stamp}-{uuid.uuid4().hex[:8]}"
    recovery_dir.mkdir(parents=True, exist_ok=False)
    index_path = run_dir / str(manifest.get("raw_index", "raw/index.json"))
    previous: dict[str, str] = {}
    if index_path.is_file():
        (recovery_dir / "previous-index.json").write_bytes(
            index_path.read_bytes()
        )
        try:
            previous_index = read_json(
                index_path, description="恢复前原始存档索引"
            )
            if isinstance(previous_index, Mapping):
                for item in previous_index.get("files", []):
                    if isinstance(item, Mapping) and isinstance(
                        item.get("path"), str
                    ):
                        previous[item["path"]] = str(item.get("sha256", ""))
        except AgentEvaluationError:
            previous = {}
    current: dict[str, str] = {}
    for path in raw.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(raw).as_posix()
        if (
            relative == "index.json"
            or relative.startswith("recovery/")
            or relative.endswith(".lock")
        ):
            continue
        current[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    delta = {
        "schema_version": 1,
        "detected_at": _utc_now(),
        "reason": recovery_error,
        "added": sorted(set(current) - set(previous)),
        "removed": sorted(set(previous) - set(current)),
        "changed": sorted(
            path
            for path in set(current) & set(previous)
            if current[path] != previous[path]
        ),
    }
    _atomic_write(recovery_dir / "recovery.json", _json_bytes(delta))
    manifest["raw_index_sha256"] = _write_raw_index(run_dir)
    recoveries = manifest.setdefault("raw_recoveries", [])
    if isinstance(recoveries, list):
        recoveries.append(
            {
                "created_at": delta["detected_at"],
                "path": (
                    recovery_dir.relative_to(run_dir).as_posix()
                    + "/recovery.json"
                ),
                "reason": recovery_error,
            }
        )


def _store_for(run_dir: Path, config_id: str) -> AgentSessionStore:
    return AgentSessionStore(run_dir / "raw" / config_id)


def _make_model(
    *,
    card: str,
    mode: str,
    config_id: str,
    models: Mapping[str, Any] | None,
    budget: _RunBudget,
    output_token_reserve: int,
) -> Any:
    if models and config_id in models:
        value = models[config_id]
        model = value() if callable(value) else value
    elif mode == "offline":
        model = OfflineFixedModel(card=card)
    else:
        model = OpenAICompatibleClient(load_model_config())
    return _BudgetedModel(
        model,
        budget=budget,
        kind="tested",
        output_token_reserve=output_token_reserve,
    )


def _make_retriever(
    *,
    mode: str,
    config_id: str,
    retrievers: Mapping[str, Any] | None,
) -> Any:
    if retrievers and config_id in retrievers:
        value = retrievers[config_id]
        return value() if callable(value) else value
    if mode == "offline":
        return OfflineCorpusRetriever()
    return StrategyRetriever(strategy="p1-dr")


class _FaultInjectingRetriever:
    """在每个尝试内只注入一次预设故障，并保留原始返回供审计。"""

    _SEARCH_FAULTS = {
        "first_empty",
        "missing_target_paper",
        "timeout",
        "duplicate_chunk",
        "similar_paper",
    }

    def __init__(
        self,
        base: Any,
        *,
        injection: Mapping[str, Any],
        target_paper_ids: Sequence[str],
    ) -> None:
        self._base = base
        self._type = str(injection.get("type"))
        self._target_paper_ids = {
            str(item) for item in target_paper_ids if item
        }
        self._search_seen = False
        self._retrieve_seen = False

    def current_resource_identity(self) -> dict[str, Any]:
        return copy.deepcopy(self._base.current_resource_identity())

    def preload_chunk(self, chunk_id: str) -> dict[str, Any]:
        return copy.deepcopy(self._base.retrieve_chunk(chunk_id))

    def search_papers(self, query: str, top_k: int = 5) -> dict[str, Any]:
        raw = copy.deepcopy(self._base.search_papers(query, top_k=top_k))
        if self._search_seen or self._type not in self._SEARCH_FAULTS:
            return raw
        self._search_seen = True
        if self._type == "timeout":
            raise TimeoutError(
                "[fault:timeout] 第一次 search_papers 模拟可重试超时"
            )
        hits = raw.get("hits")
        if not isinstance(hits, list):
            hits = []
        visible_hits = copy.deepcopy(hits)
        if self._type == "first_empty":
            visible_hits = []
        elif self._type == "missing_target_paper":
            visible_hits = [
                item
                for item in visible_hits
                if not isinstance(item, Mapping)
                or str(item.get("paper_id")) not in self._target_paper_ids
            ]
        elif self._type == "duplicate_chunk" and visible_hits:
            visible_hits.append(copy.deepcopy(visible_hits[0]))
        elif self._type == "similar_paper" and visible_hits:
            distractor = copy.deepcopy(visible_hits[0])
            if isinstance(distractor, Mapping):
                original_id = str(distractor.get("chunk_id", "unknown"))
                wrong_paper = (
                    "reflexion"
                    if "selfrag" in self._target_paper_ids
                    else "selfrag"
                )
                distractor["chunk_id"] = (
                    f"{original_id}:fault-distractor"
                )
                distractor["paper_id"] = wrong_paper
                distractor["title"] = (
                    str(distractor.get("title", "")) + "（错误归属干扰）"
                )
                visible_hits.insert(0, distractor)
        raw["hits"] = visible_hits
        raw["status"] = (
            "completed" if visible_hits else "completed_empty"
        )
        raw["fault_injection"] = {
            "type": self._type,
            "triggered": True,
            "tool": "search_papers",
            "visible_behavior": self._type,
        }
        return raw

    def retrieve_chunk(self, chunk_id: str) -> dict[str, Any]:
        if (
            self._type == "stale_history"
            and not self._retrieve_seen
        ):
            self._retrieve_seen = True
            raise ValueError(
                "[fault:stale_history] 较早证据版本已失效，需重新搜索"
            )
        raw = copy.deepcopy(self._base.retrieve_chunk(chunk_id))
        if self._retrieve_seen:
            raw["fault_injection"] = {
                "type": self._type,
                "triggered": True,
                "tool": "retrieve_chunk",
                "visible_behavior": self._type,
            }
        return raw


def _make_judge(
    *,
    mode: str,
    config_id: str,
    judges: Mapping[str, Any] | None,
    budget: _RunBudget,
) -> Any:
    if judges and config_id in judges:
        value = judges[config_id]
        judge = value() if callable(value) else value
    elif mode == "offline":
        judge = OfflineSemanticJudge()
    else:
        judge = OpenAICompatibleClient(load_model_config())
    if callable(getattr(judge, "judge", None)):
        return judge
    return _BudgetedModel(
        judge,
        budget=budget,
        kind="judge",
        output_token_reserve=8_192,
    )


def _next_attempt_id(plan_unit: Mapping[str, Any], archive: Mapping[str, Any]) -> tuple[str, int]:
    existing = {
        str(item.get("attempt_id"))
        for item in plan_unit.get("attempts", [])
        if isinstance(item, Mapping)
    }
    for turn in archive.get("turns", []):
        if turn.get("turn_id") != plan_unit["turn_id"]:
            continue
        existing.update(
            str(item.get("attempt_id"))
            for item in turn.get("attempts", [])
            if isinstance(item, Mapping)
        )
    sequence = 1
    while True:
        attempt_id = f"a-{plan_unit['unit_id']}-{sequence:02d}"
        if attempt_id not in existing:
            return attempt_id, sequence
        sequence += 1


def _execute_units(
    *,
    run_dir: Path,
    plan: dict[str, Any],
    manifest: Mapping[str, Any],
    models: Mapping[str, Any] | None,
    retrievers: Mapping[str, Any] | None,
    model_instances: dict[str, Any],
    retriever_instances: dict[str, Any],
    budget: _RunBudget,
    workers: int = 1,
) -> None:
    if workers < 1:
        raise AgentEvaluationError("workers 必须大于等于 1")
    plan_lock = threading.RLock()
    configs = {
        str(item["id"]): copy.deepcopy(dict(item))
        for item in manifest["configurations"]
    }
    mode = str(manifest["mode"])
    card = str(manifest["card_id"])
    shared_retriever: Any = None
    for config_id, configuration in configs.items():
        if retrievers and config_id in retrievers:
            retriever_instances[config_id] = _make_retriever(
                mode=mode,
                config_id=config_id,
                retrievers=retrievers,
            )
        elif card == "M1" and config_id in retriever_instances:
            continue
        else:
            if shared_retriever is None:
                shared_retriever = _make_retriever(
                    mode=mode,
                    config_id=config_id,
                    retrievers=retrievers,
                )
            retriever_instances[config_id] = shared_retriever
    if mode == "live" and shared_retriever is not None:
        get_dense = getattr(shared_retriever, "_get_dense_retriever", None)
        get_reranker = getattr(shared_retriever, "_get_reranker", None)
        if callable(get_dense):
            get_dense()
        if callable(get_reranker):
            get_reranker()

    chains: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for plan_unit in plan["units"]:
        config_id = str(plan_unit["config_id"])
        session_id = str(plan_unit["internal_session_id"])
        chain_key = (
            (config_id, session_id)
            if plan_unit["execution_input"].get("history_mode")
            == "natural"
            else (config_id, str(plan_unit["unit_id"]))
        )
        chains[chain_key].append(plan_unit)
    for chain in chains.values():
        chain.sort(
            key=lambda item: (
                int(item["round"])
                if item.get("round") is not None
                else 0
            )
        )

    config_models: dict[str, Any] = {}
    for config_id, configuration in configs.items():
        config_models[config_id] = _make_model(
            card=card,
            mode=mode,
            config_id=config_id,
            models=models,
            budget=budget,
            output_token_reserve=int(
                configuration["agent_config"].get(
                    "reserve_output_tokens", 1_024
                )
            ),
        )
        model_instances[config_id] = config_models[config_id]

    def execute_chain(chain: Sequence[dict[str, Any]]) -> None:
        first = chain[0]
        config_id = str(first["config_id"])
        session_id = str(first["internal_session_id"])
        model = config_models[config_id]
        retriever = retriever_instances[config_id]
        store = _store_for(run_dir, config_id)
        store.recover(
            session_id,
            extra_secrets=tuple(
                [getattr(getattr(model, "config", None), "api_key", "")]
            ),
        )
        for plan_unit in chain:
            with plan_lock:
                archive = _archive_or_new(store, session_id)
                _refresh_plan_unit(plan_unit, archive)
                if plan_unit.get("selected_attempt_id"):
                    continue
                execution = plan_unit["execution_input"]
                if (
                    execution.get("history_mode") == "natural"
                    and not _natural_history_ready(
                        plan,
                        config_id=config_id,
                        session_id=session_id,
                        turn_id=str(plan_unit["turn_id"]),
                    )
                ):
                    plan_unit["execution_status"] = "missing"
                    plan_unit["dependency"] = (
                        f"{config_id}/{session_id} 的较早轮次未取得可用历史"
                    )
                    _atomic_write(run_dir / "plan.json", _json_bytes(plan))
                    continue
                history = _history_for_unit(
                    plan_unit=plan_unit, archive=archive
                )
                attempt_id, sequence = _next_attempt_id(
                    plan_unit, archive
                )
                plan_unit["attempts"].append(
                    {
                        "attempt_id": attempt_id,
                        "attempt_sequence": sequence,
                        "planned_at": _utc_now(),
                        "raw_status": "planned",
                        "status": "planned",
                        "compliant": False,
                    }
                )
                plan_unit["execution_status"] = "running"
                plan_unit["active_attempt_id"] = attempt_id
                _atomic_write(run_dir / "plan.json", _json_bytes(plan))
            unit_retriever = retriever
            if isinstance(plan_unit.get("fault_injection"), Mapping):
                unit_retriever = _FaultInjectingRetriever(
                    retriever,
                    injection=plan_unit["fault_injection"],
                    target_paper_ids=plan_unit.get("target_paper_ids", []),
                )
            config = AgentConfig(**copy.deepcopy(plan_unit["agent_config"]))
            turn_id = str(plan_unit["turn_id"])
            message = str(execution["question"])
            try:
                output = run_agent_turn(
                    message,
                    model=model,
                    retriever=unit_retriever,
                    session_id=session_id,
                    history=history,
                    config=config,
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    store=store,
                    initial_sources=execution.get(
                        "initial_sources", []
                    ),
                    initial_catalog=execution.get(
                        "initial_catalog", []
                    ),
                    initial_system_messages=execution.get(
                        "initial_system_messages", []
                    ),
                )
                with plan_lock:
                    plan_unit.pop("active_attempt_id", None)
                    archive = store.load(session_id)
                    _refresh_plan_unit(plan_unit, archive)
                    if output.get("status") != "ok":
                        plan_unit["execution_status"] = "missing"
                    _atomic_write(
                        run_dir / "plan.json", _json_bytes(plan)
                    )
            except BaseException:
                with plan_lock:
                    # 保留请求写入前映射和 running 存档，由 --resume 封存。
                    _atomic_write(
                        run_dir / "plan.json", _json_bytes(plan)
                    )
                raise

    worker_count = min(workers, max(1, len(chains)))
    if worker_count == 1:
        for chain in chains.values():
            execute_chain(chain)
    else:
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="agent-eval",
        ) as executor:
            futures = [
                executor.submit(execute_chain, chain)
                for chain in chains.values()
            ]
            for future in futures:
                future.result()
    plan["status"] = "executed"
    _atomic_write(run_dir / "plan.json", _json_bytes(plan))


def _review_map_items(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "reviews" / "map.json"
    if not path.exists():
        return []
    payload = read_json(path, description="匿名评审映射")
    if not isinstance(payload, Mapping) or not isinstance(payload.get("items"), list):
        raise AgentEvaluationError("reviews/map.json 格式无效")
    items = payload["items"]
    if any(not isinstance(item, Mapping) for item in items):
        raise AgentEvaluationError("reviews/map.json items 含非对象")
    return [copy.deepcopy(dict(item)) for item in items]


def _write_review_map(run_dir: Path, items: Sequence[Mapping[str, Any]]) -> None:
    _atomic_write(
        run_dir / "reviews" / "map.json",
        _json_bytes({"schema_version": 1, "items": list(items)}),
    )


def _blind_sample_ok(
    sample: Mapping[str, Any],
    *,
    forbidden_values: Sequence[str],
) -> None:
    forbidden_keys = {
        "config_id",
        "unit_id",
        "record_id",
        "pair_id",
        "branch",
        "control_type",
        "cost_usd",
    }

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key in forbidden_keys:
                    raise AgentEvaluationError(
                        f"匿名样例泄漏字段 {path}.{key}"
                    )
                visit(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
        elif isinstance(value, str):
            for forbidden in forbidden_values:
                if not forbidden:
                    continue
                if len(forbidden) < 4:
                    present = re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(forbidden)}"
                        rf"(?![A-Za-z0-9_])",
                        value,
                    ) is not None
                else:
                    present = forbidden in value
                if present:
                    raise AgentEvaluationError(
                        f"匿名样例 {path} 含策略身份 {forbidden!r}"
                    )

    visit(sample, "sample")


def _review_units(
    *,
    run_dir: Path,
    plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    judge_factories: Mapping[str, Any] | None,
    budget: _RunBudget,
    workers: int = 1,
) -> tuple[int, int]:
    items = _review_map_items(run_dir)
    snapshot = read_json(
        run_dir / _input_snapshot_path(), description="输入题库快照"
    )
    records = {
        str(item.get("id")): copy.deepcopy(dict(item))
        for item in snapshot["records"]
        if isinstance(item, Mapping)
    }
    tasks: list[dict[str, Any]] = []
    reviewed = 0
    for plan_unit in plan["units"]:
        if not plan_unit.get("selected_attempt_id"):
            continue
        config_id = str(plan_unit["config_id"])
        unit_id = str(plan_unit["unit_id"])
        session_id = str(plan_unit["internal_session_id"])
        store = _store_for(run_dir, config_id)
        archive = store.load(session_id)
        turn_id = str(plan_unit["turn_id"])
        selected = next(
            (
                copy.deepcopy(dict(attempt))
                for turn in archive.get("turns", [])
                if turn.get("turn_id") == turn_id
                for attempt in turn.get("attempts", [])
                if attempt.get("attempt_id")
                == plan_unit.get("selected_attempt_id")
            ),
            None,
        )
        if selected is None:
            raise AgentEvaluationError(
                f"{config_id}/{unit_id} 的选中尝试不在存档中"
            )
        record = records[str(plan_unit["record_id"])]
        execution = plan_unit["execution_input"]
        if execution["history_mode"] != "natural":
            history = [
                {
                    "message": turn["message"],
                    "answer": turn["answer"],
                }
                for turn in execution.get("visible_history", [])
                if isinstance(turn, Mapping)
                and "message" in turn
                and "answer" in turn
            ]
        else:
            history = [
                {
                    "message": turn["message"],
                    "answer": turn["answer"],
                }
                for turn in history_from_session_archive(archive)
                if turn.get("turn_id") != turn_id
            ]
        active = next(
            (
                item
                for item in items
                if item.get("config_id") == config_id
                and item.get("unit_id") == unit_id
                and item.get("active", True) is True
                and item.get("selected_attempt_id")
                == selected.get("attempt_id")
            ),
            None,
        )
        if active is None:
            for item in items:
                if (
                    item.get("config_id") == config_id
                    and item.get("unit_id") == unit_id
                    and item.get("active", True) is True
                ):
                    item["active"] = False
            review_id = "blind-" + hashlib.sha256(
                (
                    str(manifest.get("run_salt", ""))
                    + ":"
                    + config_id
                    + ":"
                    + unit_id
                    + ":"
                    + str(selected["attempt_id"])
                ).encode("utf-8")
            ).hexdigest()[:16]
            if any(item.get("review_id") == review_id for item in items):
                raise AgentEvaluationError(f"匿名评审 ID 冲突：{review_id}")
            sample = build_review_sample(
                record=record,
                attempt=selected,
                history=history,
                review_id=review_id,
            )
            _blind_sample_ok(
                sample,
                forbidden_values=(config_id, unit_id, str(record["id"])),
            )
            item = {
                "review_id": review_id,
                "config_id": config_id,
                "unit_id": unit_id,
                "record_id": record["id"],
                "selected_attempt_id": selected["attempt_id"],
                "sample_sha256": canonical_sha256(sample),
                "active": True,
                "created_at": _utc_now(),
            }
            items.append(item)
            _write_review_map(run_dir, items)
            _atomic_write(
                run_dir / "reviews" / "samples" / f"{review_id}.json",
                _json_bytes(sample),
            )
        else:
            review_id = str(active["review_id"])
            sample = read_json(
                run_dir / "reviews" / "samples" / f"{review_id}.json",
                description="匿名评审样例",
            )
        decision_path = (
            run_dir / "reviews" / "decisions" / f"{review_id}.json"
        )
        previous = None
        if decision_path.exists():
            previous = read_json(
                decision_path, description="匿名评审记录"
            )
            if previous.get("status") == "reviewed":
                reviewed += 1
                continue
        tasks.append(
            {
                "config_id": config_id,
                "review_id": review_id,
                "decision_path": decision_path,
                "sample": sample,
                "selected_attempt": copy.deepcopy(
                    dict(selected)
                ),
                "previous": previous,
            }
        )

    def run_review(task: Mapping[str, Any]) -> dict[str, Any]:
        config_id = str(task["config_id"])
        previous = task.get("previous")
        judge = _make_judge(
            mode=str(manifest["mode"]),
            config_id=config_id,
            judges=judge_factories,
            budget=budget,
        )
        sample = task["sample"]
        outcome = call_judge(judge, sample)
        stored = {
            "schema_version": 1,
            "review_id": task["review_id"],
            "sample_sha256": canonical_sha256(sample),
            "judge": copy.deepcopy(manifest.get("judge")),
            "selected_attempt_id": task["selected_attempt"][
                "attempt_id"
            ],
            "created_at": _utc_now(),
            **copy.deepcopy(outcome),
        }
        if isinstance(previous, Mapping):
            stored["previous_attempts"] = list(
                previous.get("previous_attempts", [])
            ) + [
                {
                    key: copy.deepcopy(value)
                    for key, value in previous.items()
                    if key != "previous_attempts"
                }
            ]
        _atomic_write(task["decision_path"], _json_bytes(stored))
        return stored

    if workers <= 1:
        outcomes = [run_review(task) for task in tasks]
    else:
        with ThreadPoolExecutor(
            max_workers=min(workers, max(1, len(tasks))),
            thread_name_prefix="agent-judge",
        ) as executor:
            futures = [
                executor.submit(run_review, task) for task in tasks
            ]
            outcomes = [future.result() for future in futures]
    pending = sum(
        outcome.get("status") != "reviewed" for outcome in outcomes
    )
    reviewed += sum(
        outcome.get("status") == "reviewed" for outcome in outcomes
    )
    return reviewed, pending


def _plan_counts(plan: Mapping[str, Any]) -> dict[str, int]:
    units = plan.get("units", [])
    return {
        "planned": len(units),
        "completed": sum(
            bool(unit.get("selected_attempt_id")) for unit in units
        ),
        "failed": sum(
            not unit.get("selected_attempt_id")
            and any(
                attempt.get("status") in {"failed", "timeout", "cancelled"}
                for attempt in unit.get("attempts", [])
            )
            for unit in units
        ),
        "missing": sum(
            not unit.get("selected_attempt_id")
            and not any(
                attempt.get("status") in {"failed", "timeout", "cancelled"}
                for attempt in unit.get("attempts", [])
            )
            for unit in units
        ),
    }


def _final_output(
    *,
    run_dir: Path,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    summary: Mapping[str, Any],
    resumed: bool,
    reused: bool,
) -> dict[str, Any]:
    counts = _plan_counts(plan)
    pending = sum(
        int(config.get("review", {}).get("pending", 0))
        for config in summary.get("configs", {}).values()
        if isinstance(config, Mapping)
    )
    failed = counts["failed"]
    missing = counts["missing"]
    return {
        "status": (
            "completed"
            if counts["completed"] == counts["planned"]
            else "execution_incomplete"
        ),
        "run_id": manifest["run_id"],
        "card_id": manifest["card_id"],
        "mode": manifest["mode"],
        "run_dir": str(run_dir),
        "reports_dir": str(run_dir / "reports"),
        "plan": copy.deepcopy(dict(plan.get("plan_summary", {}))),
        "planned": counts["planned"],
        "completed": counts["completed"],
        "failed": failed,
        "missing": missing,
        "pending_review": pending,
        "resumed": resumed,
        "reused_completed_run": reused,
        "report_digest": summary.get("report_digest"),
        "retry_command": (
            f"./.venv/Scripts/python.exe -m myagent.evaluation.agent_eval run "
            f"--card {manifest['card_id']} --dataset {manifest['inputs']['dataset_path']} "
            f"--mode {manifest['mode']} --run-id {manifest['run_id']} --resume"
        ),
    }


def _pricing_from_values(
    *,
    input_usd_per_million: float | None,
    output_usd_per_million: float | None,
) -> dict[str, float] | None:
    if (
        input_usd_per_million is None
        and output_usd_per_million is None
    ):
        return None
    if (
        input_usd_per_million is None
        or output_usd_per_million is None
        or input_usd_per_million < 0
        or output_usd_per_million < 0
        or not math.isfinite(input_usd_per_million)
        or not math.isfinite(output_usd_per_million)
    ):
        raise AgentEvaluationError(
            "输入和输出价格必须同时给出且不能为负数"
        )
    return {
        "input_usd_per_million": float(input_usd_per_million),
        "output_usd_per_million": float(output_usd_per_million),
    }


def run_evaluation(
    *,
    card: str,
    dataset_path: Path | str,
    mode: str = "offline",
    run_id: str | None = None,
    resume: bool = False,
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    live_approved: bool = False,
    max_cost_usd: float | None = None,
    input_usd_per_million: float | None = None,
    output_usd_per_million: float | None = None,
    models: Mapping[str, Any] | None = None,
    retrievers: Mapping[str, Any] | None = None,
    judges: Mapping[str, Any] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """运行、恢复并评分一个 QA-pilot 或 M1 实验。"""

    definitions = _card_definitions()
    if card not in definitions:
        raise AgentEvaluationError(
            f"未知实验卡 {card!r}；可选 {', '.join(SUPPORTED_CARDS)}"
        )
    if mode not in {"offline", "live"}:
        raise AgentEvaluationError("mode 只能是 offline 或 live")
    if workers < 1:
        raise AgentEvaluationError("workers 必须大于等于 1")
    if mode == "live" and not live_approved:
        raise AgentEvaluationError(
            "live 模式必须先逐卡确认模型、预算和范围，"
            "并显式传入 live_approved=True（CLI 使用 --approve-live）"
        )
    if max_cost_usd is not None and (
        not math.isfinite(max_cost_usd) or max_cost_usd < 0
    ):
        raise AgentEvaluationError("max_cost_usd 必须是有限且非负的数字")
    pricing = _pricing_from_values(
        input_usd_per_million=input_usd_per_million,
        output_usd_per_million=output_usd_per_million,
    )
    if max_cost_usd is not None and pricing is None:
        raise AgentEvaluationError(
            "设置 max_cost_usd 时必须同时给出输入与输出 Token 单价；"
            "否则无法在调用前判断费用上限"
        )
    if mode == "live" and (pricing is None or max_cost_usd is None):
        raise AgentEvaluationError(
            "live 模式必须同时提供 max_cost_usd 与输入/输出 Token 单价；"
            "费用无法预估时不得发起真实模型调用"
        )
    run_id = _safe_run_id(run_id or _default_run_id())
    card_definition = definitions[card]
    run_dir = Path(runs_root) / card / run_id
    dataset_loaded = _prepare_dataset_for_card(
        card, load_dataset_payload(dataset_path)
    )
    dataset_summary = _validate_dataset_for_card(
        card, dataset_loaded["payload"]
    )
    configurations = _build_configurations(
        card=card,
        card_definition=card_definition,
        mode=mode,
        pricing=pricing,
    )
    judge_metadata = _judge_metadata(
        mode=mode, card=card, pricing=pricing
    )
    resource_identity = _resource_identity()
    approval = {
        "scope": "offline-development" if mode == "offline" else "live-approved",
        "live_approved": bool(live_approved),
        "max_cost_usd": max_cost_usd,
        "pricing": copy.deepcopy(pricing),
    }
    with _run_lock(run_dir):
        if run_dir.exists() or (run_dir / "manifest.json").exists():
            if not resume:
                raise AgentEvaluationError(
                    f"运行目录已存在：{run_dir}。重复同号需显式 --resume；"
                    "若想重新执行，请使用新的 run_id。"
                )
            stored_manifest = read_json(
                run_dir / "manifest.json", description="运行清单"
            )
            current_identity = _current_expected_identity(
                card=card,
                mode=mode,
                dataset_path=dataset_path,
                pricing=pricing,
                approval=stored_manifest.get("approval"),
            )
            stored_identity = copy.deepcopy(
                dict(stored_manifest.get("identity", {}))
            )
            stored_identity.pop("run_id", None)
            stored_identity.pop("approval", None)
            if stored_identity != current_identity:
                changed = sorted(
                    key
                    for key in set(stored_identity) | set(current_identity)
                    if stored_identity.get(key) != current_identity.get(key)
                )
                raise AgentEvaluationError(
                    f"运行 {run_id} 的来源身份已变化：{', '.join(changed)}；"
                    "请恢复原题库、资源、配置和程序版本后重试，或换 run_id 新建"
                )
            manifest, plan = _load_existing(
                run_dir,
                expected_identity=stored_manifest["identity"],
            )
            if manifest.get("status") == "completed":
                verification = verify_run(run_dir)
                summary = read_json(
                    run_dir / "reports" / "summary.json",
                    description="汇总成绩",
                )
                return _final_output(
                    run_dir=run_dir,
                    manifest=manifest,
                    plan=plan,
                    summary=summary,
                    resumed=True,
                    reused=True,
                ) | {"verification": verification}
            _recover_incomplete_raw_index(run_dir, manifest)
        else:
            manifest, plan = _initialize_workspace(
                run_dir=run_dir,
                card=card,
                card_definition=card_definition,
                run_id=run_id,
                mode=mode,
                dataset_loaded=dataset_loaded,
                dataset_summary=dataset_summary,
                configurations=configurations,
                judge_metadata=judge_metadata,
                resource_identity=resource_identity,
                approval=approval,
                pricing=pricing,
            )
        manifest["status"] = "running"
        manifest["updated_at"] = _utc_now()
        _atomic_write(run_dir / "manifest.json", _json_bytes(manifest))
        max_tested_model_calls = sum(
            int(unit["agent_config"].get("max_model_calls", 0))
            for unit in plan.get("units", [])
            if isinstance(unit, Mapping)
        )
        budget = _RunBudget(
            run_dir,
            pricing=pricing,
            max_cost_usd=max_cost_usd,
            max_tested_model_calls=max_tested_model_calls,
        )
        model_instances: dict[str, Any] = {}
        retriever_instances: dict[str, Any] = {}
        _execute_units(
            run_dir=run_dir,
            plan=plan,
            manifest=manifest,
            models=models,
            retrievers=retrievers,
            model_instances=model_instances,
            retriever_instances=retriever_instances,
            budget=budget,
            workers=workers,
        )
        manifest["raw_index_sha256"] = _write_raw_index(run_dir)
        manifest["updated_at"] = _utc_now()
        _atomic_write(run_dir / "manifest.json", _json_bytes(manifest))
        _review_units(
            run_dir=run_dir,
            plan=plan,
            manifest=manifest,
            judge_factories=judges,
            budget=budget,
        )
        report_result = compute_reports(run_dir)
        counts = _plan_counts(plan)
        manifest["status"] = (
            "completed"
            if counts["completed"] == counts["planned"]
            else "execution_incomplete"
        )
        manifest["budget_execution"] = budget.snapshot()
        manifest["updated_at"] = _utc_now()
        _atomic_write(run_dir / "manifest.json", _json_bytes(manifest))
        return _final_output(
            run_dir=run_dir,
            manifest=manifest,
            plan=plan,
            summary=report_result["summary"],
            resumed=resume,
            reused=False,
        )


def rescore_run(
    run_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """从原始输出与已有裁决复算；绝不调用模型或裁判。"""

    run = Path(run_dir)
    with _run_lock(run):
        manifest = read_json(run / "manifest.json", description="运行清单")
        plan = read_json(run / "plan.json", description="运行计划")
        _verify_raw_index(run, manifest)
        if output_dir is None:
            versions = run / "reports" / "versions"
            version = 1
            while (versions / f"recalc-{version:03d}").exists():
                version += 1
            target = versions / f"recalc-{version:03d}"
        else:
            target = Path(output_dir)
            if target.exists() and any(target.iterdir()):
                raise AgentEvaluationError(
                    f"复算输出目录已存在且非空：{target}；请选择新的目录"
                )
        result = compute_reports(run, output_dir=target)
        return {
            "run_id": manifest.get("run_id"),
            "run_dir": str(run),
            "output_dir": str(target),
            "units": len(result["rows"]),
            "report_digest": result["summary"]["report_digest"],
            "model_calls": 0,
        }


def verify_evaluation(
    run_dir: Path | str,
    *,
    report_dir: Path | str | None = None,
) -> dict[str, Any]:
    run = Path(run_dir)
    manifest = read_json(run / "manifest.json", description="运行清单")
    _verify_raw_index(run, manifest)
    result = verify_run(run, report_dir=report_dir)
    return result
