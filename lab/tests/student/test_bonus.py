"""Bonus B1 (confidence threshold) và B2 (memory decay) — test xác định, offline."""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import UserProfileStore, extract_fact_candidates, extract_profile_updates, parse_profile


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: float):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "runtime", confidence_threshold=threshold)


# --- B1 -------------------------------------------------------------------------


def test_b1_hedged_statements_get_low_confidence() -> None:
    confident = {c.field: c.confidence for c in extract_fact_candidates("Mình đang sống ở Cần Thơ và làm data scientist.")}
    hedged = {c.field: c.confidence for c in extract_fact_candidates("Có lẽ tháng sau mình chuyển sang sống ở Đà Lạt.")}
    considering = {c.field: c.confidence for c in extract_fact_candidates("Mình đang cân nhắc chuyển sang làm product manager.")}
    assert confident["location"] >= 0.7 and confident["profession"] >= 0.7
    assert hedged["location"] < 0.7
    assert considering["profession"] < 0.7
    # Ngưỡng 0 giữ hành vi cũ; ngưỡng 0.7 lọc fact do dự.
    assert extract_profile_updates("Có lẽ tháng sau mình chuyển sang sống ở Đà Lạt.") == {"location": "Đà Lạt"}
    assert extract_profile_updates("Có lẽ tháng sau mình chuyển sang sống ở Đà Lạt.", min_confidence=0.7) == {}


def test_b1_threshold_before_after_on_agent(tmp_path: Path) -> None:
    script = [
        "Mình đang sống ở Cần Thơ và làm data scientist.",
        "Có lẽ tháng sau mình chuyển sang sống ở Đà Lạt.",
        "Mình đang cân nhắc chuyển sang làm product manager.",
    ]
    results = {}
    for threshold in (0.0, 0.7):
        cfg = make_config(tmp_path / str(threshold), threshold)
        agent = AdvancedAgent(cfg, force_offline=True)
        for turn in script:
            agent.reply("chau", "learn", turn)
        results[threshold] = norm(AdvancedAgent(cfg, force_offline=True).reply("chau", "fresh", "Mình đang ở đâu và làm nghề gì?")["response"])

    # Trước (tắt ngưỡng): câu do dự ghi đè fact thật.
    assert "đà lạt" in results[0.0] and "product manager" in results[0.0]
    # Sau (bật ngưỡng): giữ fact chắc chắn.
    assert "cần thơ" in results[0.7] and "data scientist" in results[0.7]
    assert "đà lạt" not in results[0.7] and "product manager" not in results[0.7]


def test_b1_clear_correction_still_passes_threshold(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path, 0.7), force_offline=True)
    agent.reply("chau", "t", "Mình đang sống ở Cần Thơ.")
    agent.reply("chau", "t", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.")
    assert agent.profile_store.facts("chau")["location"] == "Đà Lạt"


# --- B2 -------------------------------------------------------------------------


def _store_with(tmp_path: Path) -> UserProfileStore:
    store = UserProfileStore(tmp_path / "profiles")
    clock = store.tick("u")
    store.update_facts("u", {"name": "Bảo Châu", "location": "Cần Thơ", "interests": "RAG"}, clock=clock)
    clock = store.tick("u")
    store.update_facts("u", {"interests": "Python"}, clock=clock)
    clock = store.tick("u")
    store.update_facts("u", {"interests": "Python"}, clock=clock)  # Python được nhắc 2 lần
    return store


def test_b2_decay_is_deterministic_and_frequency_aware(tmp_path: Path) -> None:
    store = _store_with(tmp_path)  # clock = 3; RAG last_seen=1 (1 lần), Python last_seen=3 (2 lần)
    window = 5

    for _ in range(3):  # clock = 6: 6 - 1 = 5, chưa > 5
        store.tick("u")
    assert store.apply_decay("u", window) == []

    store.tick("u")  # clock = 7: RAG 7 - 1 = 6 > 5×1 → quên; Python 7 - 3 = 4 ≤ 10 → giữ
    assert store.apply_decay("u", window) == ["Mối quan tâm kỹ thuật: RAG"]
    assert store.facts("u")["interests"] == "Python"

    for _ in range(6):  # clock = 13: Python 13 - 3 = 10, chưa > 10
        store.tick("u")
    assert store.apply_decay("u", window) == []
    store.tick("u")  # clock = 14 → Python 11 > 10 → quên
    assert store.apply_decay("u", window) == ["Mối quan tâm kỹ thuật: Python"]


def test_b2_core_facts_never_decay_and_disabled_means_no_change(tmp_path: Path) -> None:
    store = _store_with(tmp_path)
    before = store.read_text("u")
    for _ in range(500):
        store.tick("u")
    assert store.apply_decay("u", 0) == []  # decay tắt → không đổi gì
    assert store.read_text("u") == before

    store.apply_decay("u", 5)
    facts = store.facts("u")
    assert facts["name"] == "Bảo Châu" and facts["location"] == "Cần Thơ"  # field đơn không decay
    assert "interests" not in facts


def test_b2_remention_restores_item_with_frequency_history(tmp_path: Path) -> None:
    store = _store_with(tmp_path)
    for _ in range(10):
        store.tick("u")
    assert "Mối quan tâm kỹ thuật: RAG" in store.apply_decay("u", 5)

    clock = store.tick("u")
    store.update_facts("u", {"interests": "RAG"}, clock=clock)
    assert "RAG" in store.facts("u")["interests"]
    assert store.read_meta("u")["items"]["interests::rag"]["mentions"] == 2


def test_b2_agent_decay_reduces_profile_but_keeps_recent_preference(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path, 0.7), force_offline=True)
    agent.decay_window_turns = 3
    agent.reply("chau", "t", "Mình tên là Bảo Châu. Mình đang học thêm về RAG.")
    for i in range(5):
        agent.reply("chau", "t", f"Ghi chú công việc số {i}.")
    agent.reply("chau", "t", "Mình thích Python.")

    facts = agent.profile_store.facts("chau")
    assert facts["name"] == "Bảo Châu"
    assert facts["interests"] == "Python"
    assert agent.decay_log and "RAG" in agent.decay_log[0][2][0]
