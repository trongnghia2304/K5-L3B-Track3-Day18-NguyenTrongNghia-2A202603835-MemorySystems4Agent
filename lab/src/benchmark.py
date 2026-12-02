from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) và kiểm tra các key bắt buộc."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of conversations")
    for conversation in data:
        for key in ("id", "user_id", "turns", "recall_questions"):
            if key not in conversation:
                raise ValueError(f"{path}: conversation missing {key!r}")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có / expected rỗng."""

    if not expected:
        return 0
    normalized = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


# Cụm từ cho thấy agent thừa nhận không biết / không có thông tin.
_UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "không nhớ", "không có thông tin")
QUALITY_FORMULA = (
    "quality = 3 × recall_points + 1 × (trả lời có nội dung, không thừa nhận thiếu thông tin) "
    "+ 1 × (ngắn gọn: 1–60 token ước lượng); chặn trong [0, 5], trung bình trên các câu recall"
)


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic offline trong [0, 5] — KHÔNG phải đánh giá ngữ nghĩa của model thật.

    - 3 điểm theo recall (0 / 1.5 / 3)
    - 1 điểm nếu câu trả lời có nội dung và không thừa nhận thiếu thông tin
    - 1 điểm nếu ngắn gọn (1–60 token ước lượng), khớp style "ngắn gọn" người dùng yêu cầu
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * recall_points(answer, expected)
    normalized = _norm(answer)
    if not any(marker in normalized for marker in _UNKNOWN_MARKERS):
        score += 1
    if 1 <= estimate_tokens(answer) <= 60:
        score += 1
    return float(max(0.0, min(5.0, score)))


def _thread_name(kind: str, conversation_id: str, index: int | None = None) -> str:
    safe = re.sub(r"[^\w-]", "_", str(conversation_id))
    return f"{safe}__{kind}" if index is None else f"{safe}__{kind}_{index}"


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên một suite theo giao thức thống nhất.

    1. Nạp `turns` của từng conversation vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall, mỗi câu một thread mới chưa có message.
       Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ đi vào hàm chấm.
    3. Cộng token / prompt / compaction của MỌI thread (training + recall).
    4. Memory growth = tổng kích thước profile của các user sau − trước.
    """

    users = sorted({str(c["user_id"]) for c in conversations})
    size_before = {user: agent.memory_file_size(user) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation in conversations:
        user_id = str(conversation["user_id"])
        train_thread = _thread_name("train", conversation["id"])
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)

        for index, item in enumerate(conversation["recall_questions"]):
            recall_thread = _thread_name("recall", conversation["id"], index)
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = result.get("response", "") if isinstance(result, dict) else ""
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = {user: agent.memory_file_size(user) for user in users}
    count = len(recall_scores) or 1
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / count, 4),
        response_quality=round(sum(quality_scores) / count, 4),
        memory_growth_bytes=sum(size_after[u] - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


COLUMNS = (
    ("Agent", "agent_name"),
    ("Agent tokens only", "agent_tokens_only"),
    ("Prompt tokens processed", "prompt_tokens_processed"),
    ("Cross-session recall", "recall_score"),
    ("Response quality", "response_quality"),
    ("Memory growth (bytes)", "memory_growth_bytes"),
    ("Compactions", "compactions"),
)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    header = "| " + " | ".join(label for label, _ in COLUMNS) + " |"
    divider = "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"
    lines = [header, divider]
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(getattr(row, attr)) for _, attr in COLUMNS) + " |")
    return "\n".join(lines)


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Mỗi agent dùng một state tạm mới → lần chạy sau không phụ thuộc lần chạy trước."""

    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def _describe(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c["recall_questions"]) for c in conversations)
    return f"{len(conversations)} conversation · {turns} lượt · {questions} câu recall"


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress, in hai bảng so sánh."""

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    suites = (
        ("Standard benchmark", data_dir / "conversations.json"),
        ("Long-Context Stress benchmark", data_dir / "advanced_long_context.json"),
    )

    print("# Day18 Track3 — Memory benchmark (offline)")
    print()
    print(
        f"Compact threshold = {config.compact_threshold_tokens} tokens, "
        f"keep recent = {config.compact_keep_messages} messages. "
        "Token = estimate_tokens (~4 ký tự/token), không phải hóa đơn API."
    )
    print(f"Response quality: {QUALITY_FORMULA}.")
    for title, path in suites:
        conversations = load_conversations(path)
        rows = run_suite(conversations, config)
        print()
        print(f"## {title} ({_describe(conversations)})")
        print()
        print(format_rows(rows))


if __name__ == "__main__":
    main()
