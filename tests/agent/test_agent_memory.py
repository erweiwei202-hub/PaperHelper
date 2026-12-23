from myagent.agent.memory import (
    condition_memory_for_message,
    memory_entries_for_history,
    memory_update_for_message,
)


def _active(entries):
    return {
        item["key"]: item["value"]
        for item in entries
        if item.get("status", "active") == "active"
    }


def test_slot_memory_preserves_unchanged_dimensions_and_updates_one_slot():
    entries = []
    history = [
        {"turn_id": "h1", "message": "研究对象设置为 Self-RAG。"},
        {"turn_id": "h2", "message": "指标设置为检索阈值。"},
        {"turn_id": "h3", "message": "适用范围设置为 ALCE。"},
        {"turn_id": "h4", "message": "解释一下术语。"},
        {"turn_id": "h5", "message": "更正：适用范围设置为多数任务。"},
    ]

    result = memory_entries_for_history(history, strategy="slot")

    active = _active(result)
    assert active["condition:object"] == "Self-RAG"
    assert active["condition:metric"] == "检索阈值"
    assert active["condition:scope"] == "多数任务"
    assert active["turn:h4"] == "解释一下术语。"
    assert any(
        item["key"] == "condition:scope" and item["status"] == "superseded"
        for item in result
    )


def test_shared_memory_reproduces_overwrite_baseline():
    history = [
        {"turn_id": "h1", "message": "研究对象设置为 Self-RAG。"},
        {"turn_id": "h2", "message": "指标设置为检索阈值。"},
        {"turn_id": "h3", "message": "适用范围设置为多数任务。"},
        {"turn_id": "h4", "message": "输出要求设置为一句话。"},
    ]

    shared = memory_entries_for_history(history, strategy="shared")
    slot = memory_entries_for_history(history, strategy="slot")

    shared_active = _active(shared)
    assert list(shared_active) == ["current_user_condition"]
    assert "输出要求" in shared_active["current_user_condition"]
    slot_active = _active(slot)
    assert slot_active["condition:scope"] == "多数任务"
    assert slot_active["condition:output"] == "一句话"


def test_memory_revokes_requested_field_without_dropping_other_slots():
    entries = memory_entries_for_history(
        [
            {"turn_id": "h1", "message": "研究对象设置为 Self-RAG。"},
            {"turn_id": "h2", "message": "指标设置为检索阈值。"},
        ]
    )

    updated = memory_update_for_message(
        entries,
        "取消指标要求。",
        source_turn="h3",
    )

    active = _active(updated)
    assert active["condition:object"] == "Self-RAG"
    assert "condition:metric" not in active
    assert any(item["key"] == "condition:metric" for item in updated)


def test_ambiguous_correction_is_kept_as_unresolved_not_as_valid_slot():
    assignments, revocations, ambiguous = condition_memory_for_message(
        "不，刚才理解错了。"
    )

    assert assignments == {}
    assert revocations == set()
    assert ambiguous is True

    entries = memory_update_for_message(
        [], "不，刚才理解错了。", source_turn="h1"
    )
    assert any(
        item["kind"] == "unresolved"
        and item["key"] == "condition:unresolved:h1"
        for item in entries
    )
