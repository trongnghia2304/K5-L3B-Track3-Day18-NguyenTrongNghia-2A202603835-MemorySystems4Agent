from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory.

    1. Within-session: các message gần nhất của thread (giữ nguyên văn).
    2. Persistent: `User.md` riêng cho từng user, đọc lại được sau khi tạo instance mới.
    3. Compact: phần lịch sử cũ của thread được nén vào summary khi vượt ngưỡng.

    Thread được khoá theo cặp (user_id, thread_id) để hai user dùng trùng tên thread
    không bao giờ đọc lịch sử của nhau. Counter công khai vẫn tra theo `thread_id`.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_keys: dict[str, set[str]] = {}

        # Bonus B1: chỉ ghi fact có confidence >= ngưỡng (LabConfig.confidence_threshold).
        self.confidence_threshold = float(getattr(self.config, "confidence_threshold", 0.0) or 0.0)
        # Bonus B2: decay tắt mặc định (0). Bật bằng env MEMORY_DECAY_TURNS=<số lượt>
        # hoặc gán `agent.decay_window_turns` sau khi tạo agent.
        self.decay_window_turns = int(os.getenv("MEMORY_DECAY_TURNS", "0") or 0)
        self.decay_log: list[tuple[str, int, list[str]]] = []

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode (live is an optional bonus).

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if self.langchain_agent is not None:  # live mode (bonus) — chưa bật
            raise NotImplementedError("Live mode is not implemented for the advanced agent.")
        return self._reply_offline(user_id, thread_id, message)

    @staticmethod
    def _thread_key(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self.thread_keys.get(thread_id, ()))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        key = self._thread_key(user_id, thread_id)
        self.thread_keys.setdefault(thread_id, set()).add(key)

        updates = extract_profile_updates(message, min_confidence=self.confidence_threshold)
        if self.decay_window_turns > 0:
            clock = self.profile_store.tick(user_id)
            if updates:
                self.profile_store.update_facts(user_id, updates, clock=clock)
            removed = self.profile_store.apply_decay(user_id, self.decay_window_turns)
            if removed:
                self.decay_log.append((user_id, clock, removed))
        elif updates:
            self.profile_store.update_facts(user_id, updates)

        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "profile_updates": updates,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        # Message hiện tại đã nằm trong recent messages → chỉ được tính đúng một lần.
        context = self.compact_memory.context(self._thread_key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(context["summary"]))
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        # Nguồn chính là User.md (đã cập nhật correction ở bước 2). Fact trong summary
        # của thread chỉ bổ sung field mà hồ sơ chưa có, không ghi đè giá trị hồ sơ.
        facts = self.compact_memory.summary_facts(self._thread_key(user_id, thread_id))
        facts.update(self.profile_store.facts(user_id))
        return answer_from_facts(message, facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
