from __future__ import annotations

import pytest

from myagent.agent.runner import _validate_action
from myagent.paper_agent import AgentSchemaError


def test_action_protocol_accepts_a_single_chinese_action_wrapper() -> None:
    action = _validate_action(
        {
            "工具动作": {
                "action": "tool",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "search_papers",
                        "arguments": {"query": "Self-RAG", "top_k": 5},
                    }
                ],
            }
        }
    )

    assert action["action"] == "tool"
    assert action["tool_calls"][0]["name"] == "search_papers"


def test_action_protocol_still_rejects_mixed_wrappers_and_payload_fields() -> None:
    with pytest.raises(AgentSchemaError) as caught:
        _validate_action(
            {
                "工具动作": {"action": "clarify", "answer": "请补充条件"},
                "extra": "not allowed",
            }
        )

    assert caught.value.kind == "invalid_action"
