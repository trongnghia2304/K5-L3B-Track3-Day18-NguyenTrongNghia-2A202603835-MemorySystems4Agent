from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được gộp (union) với fact cũ thay vì ghi đè.
LIST_FIELDS = {"response_style", "interests"}

PROFILE_HEADER = "# User Profile"


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự / token, làm tròn lên.

    Chuỗi rỗng hoặc chỉ có khoảng trắng → 0; chuỗi có nội dung → số nguyên dương.
    Cả hai agent và benchmark dùng chung hàm này để phép so sánh công bằng.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


# ---------------------------------------------------------------------------
# Persistent profile (User.md)
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[\w][\w.-]{0,127}$")


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<user_id>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        # Chỉ chấp nhận ID an toàn (chữ, số, `_`, `-`, `.`, không bắt đầu bằng `.`).
        # Từ chối thay vì "slugify" để hai user hợp lệ khác nhau không bao giờ dùng chung file.
        user_id = str(user_id or "")
        if not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        root = self.root_dir.resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để file giữ đúng nội dung (file_size khớp len(content.encode())).
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc (dùng ở CP3) ---------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def update_facts(self, user_id: str, updates: dict[str, str], clock: int | None = None) -> bool:
        """Gộp fact mới vào User.md. Trả True nếu file thực sự thay đổi.

        `clock` (bonus B2): khi có, ghi nhận lần nhắc của từng mục vào metadata decay.
        """

        if not updates:
            return False
        if clock is not None:
            self._touch_meta(user_id, updates, clock)
        current = self.read_text(user_id)
        merged = merge_facts(parse_profile(current), updates)
        rendered = render_profile(merged)
        if rendered == current:
            return False
        self.write_text(user_id, rendered)
        return True

    # --- Bonus B2: memory decay có kiểm soát -------------------------------
    # Metadata nằm ở file riêng `memory_meta.json` cạnh User.md để không làm phình
    # hồ sơ (và prompt). Đồng hồ là số lượt user (logical clock) → test xác định được.

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("memory_meta.json")

    def read_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {"clock": 0, "items": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_meta(self, user_id: str, meta: dict) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")

    def tick(self, user_id: str) -> int:
        """Tăng đồng hồ logic của user thêm 1 lượt và trả giá trị mới."""

        meta = self.read_meta(user_id)
        meta["clock"] = int(meta.get("clock", 0)) + 1
        self._write_meta(user_id, meta)
        return meta["clock"]

    def _touch_meta(self, user_id: str, updates: dict[str, str], clock: int) -> None:
        meta = self.read_meta(user_id)
        items = meta.setdefault("items", {})
        for key, value in updates.items():
            values = _split_items(value) if key in LIST_FIELDS else [value]
            for item in values:
                entry = items.setdefault(_meta_key(key, item), {"mentions": 0, "last_seen": clock})
                entry["mentions"] = int(entry["mentions"]) + 1
                entry["last_seen"] = clock
        self._write_meta(user_id, meta)

    def apply_decay(self, user_id: str, window_turns: int) -> list[str]:
        """Quên các mục của field danh sách không được nhắc lại đủ lâu.

        Mục bị xoá khi `clock - last_seen > window_turns × mentions`: càng được nhắc nhiều
        càng sống lâu. Field đơn (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) KHÔNG decay —
        chúng chỉ đổi qua correction, tránh quên một fact vẫn còn đúng chỉ vì ít được nhắc.
        Mục chưa có metadata được coi như vừa thấy (không bị xoá oan). Trả về danh sách mục đã xoá.
        """

        if window_turns <= 0:
            return []
        meta = self.read_meta(user_id)
        clock = int(meta.get("clock", 0))
        items_meta = meta.get("items", {})
        facts = self.facts(user_id)
        removed: list[str] = []
        for key in LIST_FIELDS:
            if not facts.get(key):
                continue
            kept = []
            for item in _split_items(facts[key]):
                entry = items_meta.get(_meta_key(key, item))
                if entry and clock - int(entry["last_seen"]) > window_turns * max(1, int(entry["mentions"])):
                    # Giữ lại `mentions` trong metadata: nếu user nhắc lại, mục quay về hồ sơ
                    # với lịch sử tần suất đầy đủ nên sống lâu hơn lần trước.
                    removed.append(f"{PROFILE_FIELDS[key]}: {item}")
                else:
                    kept.append(item)
            if kept:
                facts[key] = ", ".join(kept)
            else:
                facts.pop(key)
        if removed:
            self.write_text(user_id, render_profile(facts))
        return removed


def _meta_key(field_name: str, item: str) -> str:
    return f"{field_name}::{normalize_text(item).casefold()}"


_LABEL_TO_FIELD = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}


def parse_profile(markdown: str) -> dict[str, str]:
    """Đọc các dòng `- <Nhãn>: <giá trị>` trong User.md thành dict field → giá trị."""

    facts: dict[str, str] = {}
    for line in (markdown or "").splitlines():
        match = re.match(r"^\s*[-*]\s*([^:]+):\s*(.+?)\s*$", normalize_text(line))
        if not match:
            continue
        key = _LABEL_TO_FIELD.get(match.group(1).strip().casefold())
        if key:
            facts[key] = match.group(2)
    return facts


def render_profile(facts: dict[str, str]) -> str:
    """Ghi dict fact thành markdown ổn định (thứ tự theo PROFILE_FIELDS)."""

    lines = [PROFILE_HEADER, ""]
    for key, label in PROFILE_FIELDS.items():
        value = facts.get(key)
        if value:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines) + "\n"


def _split_items(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def merge_facts(old: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Field đơn (nơi ở, nghề...) bị fact mới thay thế; field danh sách được gộp không trùng."""

    merged = dict(old)
    for key, value in updates.items():
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = _split_items(merged[key])
            seen = {item.casefold() for item in items}
            for item in _split_items(value):
                if item.casefold() not in seen:
                    items.append(item)
                    seen.add(item.casefold())
            merged[key] = ", ".join(items)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction
# ---------------------------------------------------------------------------

# Câu điều kiện / mệnh lệnh / câu hỏi gián tiếp: không phải lời khẳng định về bản thân.
_SKIP_SENTENCE = re.compile(
    r"^(nếu|bạn có|bạn thử|có phải|nhắc lại|tóm tắt)\b|\blà gì\b|\bgì\s*[.!]?\s*$|\bở đâu\b"
    r"|\bkhông\s*[.!]?\s*$|\bđừng\b|\bhay không\b",
    re.IGNORECASE,
)

# Ngữ cảnh ngay trước một giá trị cho thấy đó là giá trị cũ / bị phủ nhận / chỉ là nhiễu.
_NEGATIVE_BEFORE = re.compile(
    r"(không còn|không sống|không phải|chứ không|lúc đầu|trước đó|(?<!cân )nhắc|đùa|\btừ\s*$)",
    re.IGNORECASE,
)
_NEGATIVE_AFTER = re.compile(r"^\W*(chỉ là|không phải|cũ\b)", re.IGNORECASE)
_LOCATION_CUE = re.compile(r"(\bở\b|sống|nơi ở|chuyển|\bsang\b)", re.IGNORECASE)

_NAME_PATTERN = re.compile(
    r"\btên (?:mình |tôi |em |của mình )?là\s+([^,.;!?]+?)(?=\s*(?:[,.;!?]|$|\svà\s|\shiện\s|\sđang\s))",
    re.IGNORECASE,
)
_ROLE_PATTERN = re.compile(
    r"\b([A-Za-z][A-Za-z+-]*\s"
    r"(?:engineer|manager|developer|scientist|designer|analyst|architect|researcher))\b",
    re.IGNORECASE,
)
_ROLE_CUE = re.compile(r"(\blàm\b|nghề|chuyển sang|\blà\b)", re.IGNORECASE)

_STYLE_CUE = re.compile(r"(trả lời|giải thích|style|câu trả lời)", re.IGNORECASE)
# (mẫu nhận diện, nhãn chuẩn lưu vào hồ sơ) — chuẩn hoá để recall khớp và hồ sơ gọn.
_STYLE_KEYWORDS = (
    (r"\b(\d+)\s*bullet", None),  # "3 bullet" → giữ nguyên số lượng
    (r"ngắn gọn|ngắn và|bullet ngắn|câu trả lời ngắn|trả lời ngắn|giữ câu trả lời gọn", "ngắn gọn"),
    (r"bullet", "bullet"),
    (r"ví dụ thực chiến", "ví dụ thực chiến"),
    (r"ví dụ thực tế", "ví dụ thực tế"),
    (r"trade-off", "so sánh trade-off"),
    (r"có cấu trúc", "có cấu trúc"),
    (r"rõ ý", "rõ ý"),
)

_INTEREST_CUE = re.compile(r"(thích|quan tâm|đang học|học thêm|đọc về)", re.IGNORECASE)
_INTEREST_KEYWORDS = (
    "Python", "AI ứng dụng", "AI agent", "MLOps", "RAG", "evaluation",
    "memory architecture", "benchmark memory",
)

_DRINK_PATTERN = re.compile(r"đồ uống yêu thích (?:của mình |là của mình )?là\s+([^,.;!?]+)", re.IGNORECASE)
_DRINK_KEYWORDS = ("cà phê sữa đá", "cà phê đen", "bạc xỉu", "trà sữa", "trà đá", "trà đào", "nước cam")
_DRINK_CUE = re.compile(r"(uống|thích)", re.IGNORECASE)

_FOOD_PATTERN = re.compile(r"món (?:ăn )?(?:yêu thích|ruột) (?:của mình )?là\s+([^,.;!?]+)", re.IGNORECASE)
_PET_PATTERN = re.compile(r"\bnuôi (?:một |hai |con |bé |chú )*([^,.;!?]+)", re.IGNORECASE)


def _is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_SKIP_SENTENCE.search(sentence))


def _clean_value(value: str, max_words: int = 6) -> str:
    value = normalize_text(value).strip(" .,:;-\"'")
    words = value.split()
    return " ".join(words[:max_words])


def _pick_positive(
    sentence: str, spans: list[tuple[str, int, int]], cue: re.Pattern[str]
) -> tuple[str, str] | None:
    """Chọn giá trị khẳng định cuối cùng trong câu, bỏ giá trị bị phủ nhận / chỉ là nhiễu.

    Trả (giá trị, ngữ cảnh mệnh đề phía trước) để tính confidence.
    """

    chosen = None
    previous_end = 0
    for value, start, end in spans:
        # Chỉ xét ngữ cảnh trong cùng mệnh đề (từ dấu , ; : gần nhất hoặc sau giá trị trước).
        clause_start = max(previous_end, max(sentence.rfind(p, 0, start) for p in ",;:") + 1)
        before = sentence[clause_start:start]
        after = sentence[end:end + 20]
        previous_end = end
        if _NEGATIVE_BEFORE.search(before) or _NEGATIVE_AFTER.search(after):
            continue
        if not cue.search(before):
            continue
        chosen = (value, before)
    return chosen


# --- Bonus B1: confidence -----------------------------------------------------
# Confidence nền theo độ rõ của cách nói; câu do dự bị trừ điểm. Agent chỉ ghi fact
# vào User.md khi confidence >= `config.confidence_threshold` (mặc định 0.7).
_STRONG_LOCATION_CUE = re.compile(r"(sống|nơi ở|chuyển|đang ở|vẫn ở|hiện ở|\bsang\b)", re.IGNORECASE)
_STRONG_ROLE_CUE = re.compile(r"(nghề|chuyển sang|vẫn là|đang làm|\blàm\b)", re.IGNORECASE)
_HEDGE = re.compile(
    r"(?<!\w)(có lẽ|hình như|chắc là|biết đâu|có khi|chưa chắc|đang cân nhắc|cân nhắc|"
    r"dự định|định chuyển|tính chuyển|sắp chuyển|muốn thử|nghĩ đến chuyện)(?!\w)",
    re.IGNORECASE,
)
HEDGE_PENALTY = 0.4
BASE_CONFIDENCE = {
    "name": 0.95,
    "favorite_drink_explicit": 0.9,
    "favorite_drink": 0.8,
    "favorite_food": 0.9,
    "pet": 0.85,
    "response_style": 0.8,
    "interests": 0.8,
    "strong_cue": 0.9,
    "weak_cue": 0.75,
}


def _extract_location(sentence: str) -> tuple[str, float] | None:
    spans = []
    for name, start in find_known_locations(sentence):
        # find_known_locations trả vị trí trên văn bản đã normalize; câu cũng đã normalize.
        match = re.compile(re.escape(name), re.IGNORECASE).match(sentence, start)
        end = match.end() if match else start + len(name)
        spans.append((name, start, end))
    picked = _pick_positive(sentence, spans, _LOCATION_CUE)
    if not picked:
        return None
    value, before = picked
    strong = _STRONG_LOCATION_CUE.search(before)
    return value, BASE_CONFIDENCE["strong_cue" if strong else "weak_cue"]


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    spans = [(m.group(1), m.start(1), m.end(1)) for m in _ROLE_PATTERN.finditer(sentence)]
    picked = _pick_positive(sentence, spans, _ROLE_CUE)
    if not picked:
        return None
    value, before = picked
    strong = _STRONG_ROLE_CUE.search(before)
    return value, BASE_CONFIDENCE["strong_cue" if strong else "weak_cue"]


def _extract_style(sentence: str) -> str | None:
    if not _STYLE_CUE.search(sentence):
        return None
    items: list[str] = []
    lowered = sentence.casefold()
    for pattern, label in _STYLE_KEYWORDS:
        match = re.search(pattern, lowered)
        if not match:
            continue
        item = f"{match.group(1)} bullet" if label is None else label
        if label == "bullet" and any(i.endswith("bullet") for i in items):
            continue
        if item not in items:
            items.append(item)
    return ", ".join(items) or None


def _extract_interests(sentence: str) -> str | None:
    if not _INTEREST_CUE.search(sentence):
        return None
    lowered = sentence.casefold()
    found = [kw for kw in _INTEREST_KEYWORDS if re.search(r"(?<!\w)" + re.escape(kw.casefold()) + r"(?!\w)", lowered)]
    return ", ".join(found) or None


def _extract_drink(sentence: str) -> str | None:
    match = _DRINK_PATTERN.search(sentence)
    if match:
        return _clean_value(match.group(1))
    if _DRINK_CUE.search(sentence):
        lowered = sentence.casefold()
        for drink in _DRINK_KEYWORDS:
            if drink in lowered:
                return drink
    return None


def _extract_food(sentence: str) -> str | None:
    match = _FOOD_PATTERN.search(sentence)
    return _clean_value(match.group(1)) if match else None


def _extract_pet(sentence: str) -> str | None:
    match = _PET_PATTERN.search(sentence)
    return _clean_value(match.group(1)) if match else None


@dataclass(frozen=True)
class FactCandidate:
    """Một fact trích được, kèm confidence trong [0, 1] và câu nguồn (bonus B1)."""

    field: str
    value: str
    confidence: float
    sentence: str


def _with_base(key: str, extractor):
    def run(sentence: str) -> tuple[str, float] | None:
        value = extractor(sentence)
        return (value, BASE_CONFIDENCE[key]) if value else None

    return run


def _extract_name(sentence: str) -> str | None:
    match = _NAME_PATTERN.search(sentence)
    return _clean_value(match.group(1), 4) if match else None


def _extract_drink_scored(sentence: str) -> tuple[str, float] | None:
    value = _extract_drink(sentence)
    if not value:
        return None
    explicit = bool(_DRINK_PATTERN.search(sentence))
    return value, BASE_CONFIDENCE["favorite_drink_explicit" if explicit else "favorite_drink"]


_EXTRACTORS = {
    "name": _with_base("name", _extract_name),
    "location": _extract_location,
    "profession": _extract_profession,
    "response_style": _with_base("response_style", _extract_style),
    "interests": _with_base("interests", _extract_interests),
    "favorite_drink": _extract_drink_scored,
    "favorite_food": _with_base("favorite_food", _extract_food),
    "pet": _with_base("pet", _extract_pet),
}


def extract_fact_candidates(message: str) -> list[FactCandidate]:
    """Mọi fact ứng viên theo thứ tự câu, kèm confidence (câu do dự bị trừ HEDGE_PENALTY)."""

    candidates: list[FactCandidate] = []
    for sentence in split_sentences(message or ""):
        if _is_question(sentence):
            continue
        penalty = HEDGE_PENALTY if _HEDGE.search(sentence) else 0.0
        for key, extractor in _EXTRACTORS.items():
            result = extractor(sentence)
            if not result:
                continue
            value, confidence = result
            candidates.append(FactCandidate(key, value, round(max(0.0, confidence - penalty), 2), sentence))
    return candidates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    1. Tách câu, bỏ câu hỏi / câu điều kiện / mệnh lệnh kiểu "đừng nói...".
    2. Mỗi field có một bộ nhận diện riêng; với nơi ở và nghề, giá trị đứng sau
       "không còn", "chứ không", "lúc đầu", "từ ...", "đùa" hoặc đứng trước "chỉ là"
       bị coi là cũ / nhiễu và bỏ qua. Trong một câu, giá trị khẳng định cuối cùng thắng.
    3. Fact ở câu sau ghi đè câu trước trong cùng message (correction trong một lượt).
    4. (Bonus B1) Bỏ fact có confidence < `min_confidence`. Mặc định 0.0 = giữ mọi fact.
    """

    updates: dict[str, str] = {}
    for candidate in extract_fact_candidates(message):
        if candidate.confidence < min_confidence:
            continue
        key, value = candidate.field, candidate.value
        if key in LIST_FIELDS and key in updates:
            updates[key] = merge_facts({key: updates[key]}, {key: value})[key]
        else:
            updates[key] = value
    return updates


# ---------------------------------------------------------------------------
# Offline responder dùng chung cho cả hai agent
# ---------------------------------------------------------------------------
# Hai agent dùng CÙNG một cách soạn câu trả lời; khác nhau chỉ ở nguồn fact
# (Baseline: lịch sử của thread hiện tại; Advanced: User.md + summary + recent).
# Responder không bao giờ đọc `expected_contains` của benchmark.

_FIELD_QUERY_PATTERNS = {
    "name": r"\btên\b|là ai",
    "location": r"ở đâu|nơi ở|\bsống\b|còn ở|đang ở",
    "profession": r"nghề|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|trả lời như thế nào|cách trả lời",
    "interests": r"quan tâm|là ai",
    "favorite_drink": r"đồ uống|uống gì",
    "favorite_food": r"món ăn|ăn gì",
    "pet": r"\bnuôi\b|thú cưng",
}
_QUESTION_CUE = re.compile(r"\?|\blà gì\b|nhắc lại|tóm tắt|ở đâu|\bkhông\s*[.!]?\s*$", re.IGNORECASE)


def is_question(message: str) -> bool:
    return bool(_QUESTION_CUE.search(normalize_text(message)))


def requested_fields(message: str) -> list[str]:
    lowered = normalize_text(message).casefold()
    return [key for key, pattern in _FIELD_QUERY_PATTERNS.items() if re.search(pattern, lowered)]


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời offline xác định, chỉ dùng giá trị HIỆN TẠI của từng field."""

    if not is_question(message):
        return "Đã ghi nhận."
    fields = requested_fields(message)
    if not fields:
        return "Bạn muốn mình nhắc lại thông tin nào?"
    lines = []
    missing = []
    for key in fields:
        if facts.get(key):
            lines.append(f"- {PROFILE_FIELDS[key]}: {facts[key]}")
        else:
            missing.append(PROFILE_FIELDS[key].casefold())
    if missing:
        lines.append("- Chưa có thông tin: " + ", ".join(missing))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------

_NOTE_CHARS = 60


def _snippet(message: dict[str, str]) -> str:
    sentences = split_sentences(message.get("content", ""))
    first = sentences[0] if sentences else ""
    if len(first) > _NOTE_CHARS:
        first = first[:_NOTE_CHARS].rstrip() + "…"
    return f"{message.get('role', 'user')}: {first}" if first else ""


def _facts_from_messages(messages: list[dict[str, str]], base: dict[str, str] | None = None) -> dict[str, str]:
    facts = dict(base or {})
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{PROFILE_FIELDS[k]}: {v}" for k, v in facts.items() if k in PROFILE_FIELDS))
    if notes:
        parts.append("Earlier: " + " | ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ lời user + vài đoạn trích ngắn gần nhất.

    Độ dài bị chặn (≤ max_items đoạn trích × ~60 ký tự + phần fact), nên summary ngắn hơn
    nhiều so với lịch sử dài mà nó thay thế.
    """

    facts = _facts_from_messages(messages)
    notes = [n for n in (_snippet(m) for m in messages) if n][-max_items:] if max_items > 0 else []
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens`, phần message cũ
      được gộp vào summary; fact và ghi chú của summary trước được kế thừa.
    - Đếm số lần compact theo từng thread.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_summary_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "notes": [],
            }
        return self.state[thread_id]

    def _load(self, thread: dict[str, object]) -> int:
        messages = thread["messages"]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        if self._load(thread) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return  # không có phần cũ để nén: ngưỡng chỉ là điều kiện kích hoạt
        old, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        thread["facts"] = _facts_from_messages(old, thread["facts"])
        new_notes = [n for n in (_snippet(m) for m in old) if n]
        thread["notes"] = (list(thread["notes"]) + new_notes)[-self.max_summary_notes:]
        thread["summary"] = _render_summary(thread["facts"], thread["notes"])
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def summary_facts(self, thread_id: str) -> dict[str, str]:
        thread = self.state.get(thread_id)
        return dict(thread["facts"]) if thread else {}

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
