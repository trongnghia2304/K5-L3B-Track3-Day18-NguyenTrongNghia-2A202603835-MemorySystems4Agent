"""Bonus B1 + B2 — đối chứng trước/sau, chạy offline và xác định.

Chạy từ root repo:  python lab/src/bonus_eval.py
Mỗi cấu hình dùng một TemporaryDirectory riêng, không đụng `state/` thật.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from benchmark import format_rows, load_conversations, run_agent_benchmark
from config import load_config
from memory_store import extract_fact_candidates, parse_profile

# --- B1: các ca do dự / chắc chắn ngoài dataset ------------------------------
B1_SCRIPT = [
    "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ và làm data scientist.",
    "Có lẽ tháng sau mình chuyển sang sống ở Đà Lạt.",          # do dự → không nên ghi
    "Mình đang cân nhắc chuyển sang làm product manager.",       # do dự → không nên ghi
    "Hình như mình sẽ nuôi một con mèo tên Mướp.",               # do dự → không nên ghi
    "Món ăn yêu thích là bánh xèo.",                             # chắc chắn → ghi
]
B1_LATE_CORRECTION = "Mình đã chuyển sang sống ở Đà Lạt rồi."   # khẳng định rõ → phải cập nhật
B1_QUESTION = "Mình đang ở đâu, làm nghề gì và nuôi con gì?"


def _b1_run(config, threshold: float) -> tuple[dict[str, str], str, dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
        cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
        agent = AdvancedAgent(cfg, force_offline=True)
        for turn in B1_SCRIPT:
            agent.reply("chau", "learn", turn)
        facts = parse_profile(agent.profile_store.read_text("chau"))
        answer = AdvancedAgent(cfg, force_offline=True).reply("chau", "fresh", B1_QUESTION)["response"]
        agent.reply("chau", "learn", B1_LATE_CORRECTION)
        after = parse_profile(agent.profile_store.read_text("chau"))
        return facts, answer, after


def _suite_row(name: str, conversations, config, *, threshold: float, decay: int):
    with tempfile.TemporaryDirectory(prefix="day18-bonus-") as tmp:
        cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
        agent = AdvancedAgent(cfg, force_offline=True)
        agent.decay_window_turns = decay
        row = run_agent_benchmark(name, agent, conversations, cfg)
        profiles = {
            c["user_id"]: agent.profile_store.read_text(c["user_id"]) for c in conversations
        }
        return row, agent.decay_log, profiles


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")

    print("# Bonus B1 + B2 — đối chứng offline")
    print()
    print("## B1 — Confidence threshold")
    print()
    print("Confidence từng fact ứng viên trong kịch bản ngoài dataset:")
    print()
    print("| Câu | Field | Giá trị | Confidence |")
    print("|---|---|---|---:|")
    for turn in B1_SCRIPT + [B1_LATE_CORRECTION]:
        for cand in extract_fact_candidates(turn):
            print(f"| {turn} | {cand.field} | {cand.value} | {cand.confidence:.2f} |")
    print()
    print("| Ngưỡng | Nơi ở | Nghề | Thú cưng | Món ăn | Trả lời ở thread mới | Nơi ở sau khẳng định rõ |")
    print("|---|---|---|---|---|---|---|")
    for threshold in (0.0, config.confidence_threshold):
        facts, answer, after = _b1_run(config, threshold)
        label = "0.0 (tắt)" if threshold == 0 else f"{threshold} (bật)"
        print(
            f"| {label} | {facts.get('location', '-')} | {facts.get('profession', '-')} | "
            f"{facts.get('pet', '-')} | {facts.get('favorite_food', '-')} | "
            f"{answer.replace(chr(10), ' ')} | {after.get('location', '-')} |"
        )
    print()
    print("Không làm giảm recall trên dataset (mọi fact dataset có confidence ≥ 0.75):")
    print()
    rows = []
    for suite, convs in (("Standard", standard), ("Stress", stress)):
        for threshold in (0.0, config.confidence_threshold):
            row, _, _ = _suite_row(f"{suite} · ngưỡng {threshold}", convs, config, threshold=threshold, decay=0)
            rows.append(row)
    print(format_rows(rows))

    print()
    print("## B2 — Memory decay (logical clock = số lượt user)")
    print()
    print("Quy tắc: mục của field danh sách (style, interests) bị quên khi "
          "`clock - last_seen > window × mentions`; field đơn không decay.")
    print()
    rows = []
    logs = {}
    profiles = {}
    for window in (0, 40, 20):
        name = "Standard · decay tắt" if window == 0 else f"Standard · window={window}"
        row, log, prof = _suite_row(name, standard, config, threshold=config.confidence_threshold, decay=window)
        rows.append(row)
        logs[window] = log
        profiles[window] = prof
    print(format_rows(rows))
    for window in (40, 20):
        print()
        print(f"### window={window}: các mục đã quên (user, clock, mục)")
        print()
        for user, clock, removed in logs[window]:
            print(f"- {user} @ lượt {clock}: {', '.join(removed)}")
        print()
        print("User.md cuối:")
        print()
        print("```markdown")
        print(profiles[window]["dungct"].rstrip())
        print("```")


if __name__ == "__main__":
    main()
