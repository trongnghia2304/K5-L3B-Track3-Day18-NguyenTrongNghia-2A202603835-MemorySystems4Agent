from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, parse_profile


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để nén xảy ra nhanh."""

    config = load_config(tmp_path)
    config.state_dir = tmp_path / "runtime"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 120
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại từ instance mới, edit đúng một lần, cập nhật fact có cấu trúc."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("lan") == "" and store.file_size("lan") == 0

    path = store.write_text("lan", "# User Profile\n\n- Nơi ở hiện tại: Huế\n- Ghi chú: Huế mưa nhiều\n")
    assert path == store.path_for("lan") and path.is_file()
    assert path.parent.name == "lan" and path.name == "User.md"

    # Edit chỉ thay lần xuất hiện đầu tiên; chuỗi không có → False và file giữ nguyên.
    assert store.edit_text("lan", "Huế", "Cần Thơ") is True
    assert store.read_text("lan").count("Cần Thơ") == 1 and store.read_text("lan").count("Huế") == 1
    before = store.read_text("lan")
    assert store.edit_text("lan", "Sài Gòn", "x") is False
    assert store.read_text("lan") == before

    # Correction qua update_facts: field đơn bị thay, field danh sách được gộp không trùng.
    store.update_facts("lan", {"location": "Đà Lạt", "interests": "Python"})
    store.update_facts("lan", {"interests": "Python, RAG"})
    reopened = UserProfileStore(tmp_path / "profiles")
    facts = parse_profile(reopened.read_text("lan"))
    assert facts["location"] == "Đà Lạt"
    assert facts["interests"] == "Python, RAG"
    assert reopened.file_size("lan") == len(reopened.read_text("lan").encode("utf-8"))

    # User khác không thấy hồ sơ này; ID thoát thư mục bị từ chối.
    assert store.read_text("khoa") == ""
    for bad in ("../lan", "..\\lan", "C:/x", "", ".hidden"):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_compact_trigger(tmp_path: Path) -> None:
    """Vượt ngưỡng thì nén, giữ đúng recent, summary kế thừa fact cũ, thread khác không bị ảnh hưởng."""

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("t", "user", "Mình tên là Bảo Châu.")
    assert manager.compaction_count("t") == 0  # chưa vượt ngưỡng → chưa nén

    filler = [f"Đoạn bối cảnh dài số {i}. " + "nội dung lặp lại " * 25 for i in range(8)]
    for text in filler:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # Fact từ message đầu tiên vẫn còn sau nhiều lần nén (summary kế thừa summary trước).
    assert "bảo châu" in norm(ctx["summary"])
    # Summary thực sự ngắn hơn phần lịch sử nó thay thế.
    replaced = "Mình tên là Bảo Châu." + "".join(filler[:-2])
    assert estimate_tokens(ctx["summary"]) < estimate_tokens(replaced) / 2

    assert manager.compaction_count("other") == 0
    assert manager.context("other") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới; Baseline nhớ trong thread nhưng quên ở thread mới."""

    config = make_config(tmp_path)
    learn = "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ. Món ăn yêu thích là bánh xèo."
    question = "Mình tên gì, đang ở đâu và món ăn yêu thích là gì?"

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("chau", "learn", learn)
    assert advanced.memory_file_size("chau") > 0

    restarted = AdvancedAgent(config, force_offline=True)  # không còn gì trên RAM
    answer = norm(restarted.reply("chau", "fresh", question)["response"])
    assert "bảo châu" in answer and "cần thơ" in answer and "bánh xèo" in answer

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("chau", "learn", learn)
    same_thread = norm(baseline.reply("chau", "learn", question)["response"])
    new_thread = norm(baseline.reply("chau", "fresh", question)["response"])
    assert "bảo châu" in same_thread and "cần thơ" in same_thread
    assert "bảo châu" not in new_thread and "cần thơ" not in new_thread
    assert baseline.memory_file_size("chau") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced nén và xử lý ít prompt hơn Baseline nhưng vẫn nhớ fact đầu thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    opening = "Mình tên là Bảo Châu và mình làm data scientist."
    for agent in (baseline, advanced):
        agent.reply("chau", "long", opening)
        for i in range(30):
            agent.reply("chau", "long", f"Ghi chú dài số {i} về pipeline dữ liệu. " + "chi tiết vận hành " * 20)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Agent tokens (user + assistant) không phụ thuộc compact → hai agent xấp xỉ nhau.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0

    answer = norm(advanced.reply("chau", "long", "Mình tên gì và làm nghề gì?")["response"])
    assert "bảo châu" in answer and "data scientist" in answer


# --- Ca bổ sung ngoài dataset ----------------------------------------------


def test_correction_noise_and_question_outside_dataset(tmp_path: Path) -> None:
    """Correction thay fact cũ; câu đùa, nơi đi công tác, câu hỏi không ghi đè hồ sơ."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("chau", "t1", "Mình đang sống ở Hải Phòng. Mình làm data scientist.")
    agent.reply("chau", "t1", "Mình không còn ở Hải Phòng nữa, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("chau", "t1", "Singapore chỉ là nơi đi họp tuần này thôi.")
    agent.reply("chau", "t1", "Có lúc mình đùa là sẽ làm product manager, nhưng nghề vẫn là data scientist.")
    agent.reply("chau", "t1", "Mình có sống ở Hải Phòng không?")
    agent.reply("chau", "t1", "Nhắc lại giúp mình con thú cưng của mình là gì.")

    facts = parse_profile(agent.profile_store.read_text("chau"))
    assert facts.get("location") == "Cần Thơ"
    assert facts.get("profession") == "data scientist"
    assert "pet" not in facts  # câu hỏi không được biến thành fact

    answer = norm(AdvancedAgent(config, force_offline=True).reply("chau", "t2", "Mình đang ở đâu và làm nghề gì?")["response"])
    assert "cần thơ" in answer and "data scientist" in answer
    for stale in ("hải phòng", "singapore", "product manager"):
        assert stale not in answer


def test_users_with_same_thread_name_are_isolated(tmp_path: Path) -> None:
    """Hai user dùng trùng tên thread không đọc lịch sử / hồ sơ của nhau."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("a", "shared", "Mình tên là Bảo Châu. Mình ở Vinh.")
    agent.reply("b", "shared", "Mình tên là Minh Khoa.")
    answer = norm(agent.reply("b", "shared", "Mình tên gì và ở đâu?")["response"])
    assert "minh khoa" in answer
    assert "bảo châu" not in answer and "vinh" not in answer
