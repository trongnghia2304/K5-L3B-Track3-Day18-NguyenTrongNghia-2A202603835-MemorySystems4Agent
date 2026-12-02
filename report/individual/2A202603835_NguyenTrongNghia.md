# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Trọng Nghĩa
- MSSV: 2A202603835
- Link repo: https://github.com/trongnghia2304/K5-L3B-Track3-Day18-NguyenTrongNghia-2A202603835-MemorySystems4Agent — commit code đã chạy: commit trên `main` chứa báo cáo này và các log trong `lab/results/` (code `lab/src/` không đổi giữa lúc chạy log và lúc commit).
- Môi trường: Python 3.11.4, Windows 11 Pro, chạy offline (`LAB_FORCE_OFFLINE` không cần; không đặt `LLM_PROVIDER`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
python lab/src/bonus_eval.py   # bonus B1 + B2
```

## Thiết kế CP1–CP3

**Ba lớp memory, tách biệt rõ:**

| Lớp | Nơi lưu | Phạm vi | Code |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[...]["messages"]`, RAM | một thread | `memory_store.py` |
| Compact summary | `state[...]["summary"]` + `facts` + `notes`, RAM | một thread | `CompactMemoryManager._compact` |
| Persistent | `<state_dir>/profiles/<user_id>/User.md` | một user, qua mọi thread/instance | `UserProfileStore` |

- **Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng → 0. Một hàm duy nhất được dùng cho cả hai agent, benchmark và heuristic quality nên mọi cột token so sánh được với nhau.
- **Hồ sơ `User.md`**: markdown có cấu trúc `- <Nhãn>: <giá trị>` theo `PROFILE_FIELDS` (tên, nơi ở, nghề, style trả lời, mối quan tâm, đồ uống, món ăn, thú cưng). `parse_profile` / `render_profile` / `merge_facts` chuyển qua lại; field đơn (nơi ở, nghề…) bị **thay** khi có fact mới, field danh sách (style, interests) được **gộp không trùng**. File chỉ được ghi lại khi nội dung thực sự đổi (`update_facts`).
- **Bảo vệ đường dẫn** (`path_for`): chỉ chấp nhận ID khớp `^[\w][\w.-]*$`, không chứa `..`, rồi kiểm tra lại `resolve()` nằm trong `root_dir`. Mình chọn **từ chối bằng `ValueError`** thay vì slugify, vì slugify có thể khiến hai user hợp lệ khác nhau (`a/b` và `a_b`) dùng chung một file.
- **Trích fact** (`extract_profile_updates`): tách câu bằng `split_sentences`, bỏ câu hỏi (dấu `?`, “là gì”, kết thúc bằng “gì”/“không”, “ở đâu”, bắt đầu bằng “Nhắc lại”, “Tóm tắt”, “Nếu”, “Bạn thử”) và câu mệnh lệnh “đừng…”. Mỗi field có một bộ nhận diện riêng (regex + danh sách từ khoá; địa danh dùng `find_known_locations`).
- **Correction và nhiễu** (`_pick_positive`): với nơi ở và nghề, xét ngữ cảnh **trong cùng mệnh đề** (tính từ dấu `, ; :` gần nhất). Giá trị bị bỏ nếu đứng sau “không còn / không sống / chứ không / lúc đầu / trước đó / nhắc / đùa / từ …” hoặc đứng trước “chỉ là / không phải”. Giá trị phải có tín hiệu khẳng định (“ở”, “sống”, “chuyển sang”, “làm”, “là”). Trong một câu, giá trị khẳng định cuối cùng thắng. Ví dụ “không còn ở Đà Nẵng, giờ… sống ở Huế” → Huế; “Hà Nội chỉ là nơi đi họp” → bỏ; “Product manager chỉ là câu đùa, nghề… vẫn là backend engineer” → backend engineer.
- **Compact** (`CompactMemoryManager`): sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold` và có nhiều hơn `keep_messages` message, phần cũ được nén: fact trích từ message user cũ được **gộp vào fact của summary trước**, cộng tối đa 6 đoạn trích ≤ 60 ký tự. Summary vì vậy bị chặn độ dài nhưng không mất fact đã có từ những lần nén trước. Counter chỉ tăng khi có message cũ thực sự bị nén; ngưỡng là điều kiện kích hoạt, không phải trần cứng.
- **Baseline** (`agent_baseline.py`): lịch sử theo `thread_id` trên RAM, không ghi file. Mỗi lượt “đọc” toàn bộ lịch sử thread (prompt = Σ mọi message của thread, message hiện tại tính một lần), trích fact từ chính lịch sử đó rồi trả lời.
- **Advanced** (`agent_advanced.py`): đúng thứ tự trích fact → cập nhật `User.md` → append user → đo prompt (`User.md` + summary + recent, message hiện tại đã nằm trong recent) → sinh response → append assistant → cộng counter. Thread nội bộ được khoá `user_id::thread_id` để hai user dùng trùng tên thread không đọc lịch sử của nhau. Câu trả lời ưu tiên `User.md`; fact trong summary chỉ bổ sung field hồ sơ chưa có.
- **Responder dùng chung** (`answer_from_facts`): cả hai agent dùng cùng hàm, chỉ khác **nguồn fact**, nên chênh lệch recall phản ánh đúng phạm vi memory. Hàm nhận diện field được hỏi và chỉ in **giá trị hiện tại**, không liệt kê cả giá trị cũ lẫn mới. Câu không phải câu hỏi được trả lời “Đã ghi nhận.” để giữ ngắn gọn.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Threshold = 600 token, keep recent = 4 message (mặc định của `config.py`).

**Standard benchmark** (10 conversation · 101 lượt · 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2259 | 10076 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2365 | 20228 | 1.00 | 5.00 | 491 | 0 |

**Long-Context Stress benchmark** (1 conversation · 16 lượt · 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2562 | 21158 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2603 | 8417 | 1.00 | 5.00 | 304 | 7 |

**Cách đo:**

- **Recall**: chuẩn hoá NFC + `casefold()` cho cả response và chuỗi kỳ vọng; đủ mọi chuỗi = 1, một phần = 0.5, không có hoặc expected rỗng = 0; lấy trung bình trên các câu recall.
- **Quality (0–5)** — heuristic offline, *không* phải đánh giá ngữ nghĩa của model thật:
  `quality = 3 × recall_points + 1 × [có nội dung và không thừa nhận thiếu thông tin] + 1 × [1 ≤ tokens ≤ 60]`, chặn trong [0, 5], trung bình trên câu recall. Baseline được 1.00 chỉ nhờ điểm “ngắn gọn”.
- **Agent tokens only** = Σ (tokens user + tokens assistant) của mọi lượt; **Prompt tokens processed** = Σ context thực sự dùng ở từng lượt. Cả hai cộng trên **mọi** thread của suite (training + từng thread recall); Compactions cũng vậy. Memory growth = Σ kích thước `User.md` của các user sau − trước.
- **Giao thức**: sau mỗi conversation hỏi ngay các câu recall, mỗi câu một thread mới (`<id>__recall_<i>`). Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ đi vào hàm chấm. Mỗi agent ở mỗi suite chạy trong một `TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), tự xoá khi xong, không đụng `state/` thật.
- **Tính lặp lại**: chạy `python lab/src/benchmark.py` hai lần, `diff` hai output → giống hệt (offline, xác định).

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced đọc lại `User.md` từ đĩa, nên tạo agent mới rồi hỏi ở thread mới vẫn trả lời đúng (recall 1.00 ở cả hai suite). Baseline chỉ có lịch sử thread, mà mọi câu recall đều ở thread mới → 0.00. Đây là đối chứng đúng thiết kế: trong cùng thread Baseline vẫn nhớ (test `test_cross_session_recall`).
- **Vì sao Advanced tốn prompt hơn ở Standard (20228 vs 10076)**: mỗi lượt Advanced phải nạp thêm `User.md` (~490 byte ≈ 120 token) và các conversation 10–11 lượt ngắn chưa lần nào vượt ngưỡng 600 token nên chưa compact (Compactions = 0). Thread recall của Baseline chỉ có đúng câu hỏi nên rất rẻ — nhưng đổi lại trả lời sai. Với hội thoại ngắn, persistent memory là **chi phí cố định mỗi lượt** mua lấy recall.
- **Compact ở thread dài (Stress: 8417 vs 21158, giảm ~60%)**: lượt rất dài làm prompt Baseline tăng tuyến tính theo lịch sử (tổng tăng gần bậc hai), còn Advanced nén 7 lần, mỗi lượt chỉ mang hồ sơ + summary bị chặn + 4 message gần nhất. Agent tokens gần như bằng nhau (2562 vs 2603) vì compact không đổi lượng user/assistant viết ra, chỉ đổi lượng context phải đọc lại.
- **Memory growth là chi phí thật**: hồ sơ Standard tăng 491 byte; field danh sách (style, interests) chỉ gộp thêm nên có thể phình ra theo thời gian (đã có 7 mục style). Chưa có decay hoặc giới hạn số mục.
- **Giới hạn**:
  - Trích fact là heuristic theo regex/từ khoá được viết khi nhìn dataset; cách nói khác (“mình dọn về Huế”, nghề tiếng Việt như “kỹ sư dữ liệu”, địa danh ngoài `KNOWN_LOCATIONS`) có thể bị bỏ sót hoặc hiểu sai. Recall 1.00 ở đây **không** chứng minh tổng quát hoá.
  - Summary chỉ giữ fact thuộc schema + vài đoạn trích; các ý trừu tượng của stress test (readiness, externality…) có thể mất sau compact.
  - Recall so khớp chuỗi không bắt được câu trả lời chứa thêm fact sai; vì vậy test correction kiểm tra cả chuỗi **không được** xuất hiện.
  - Token là ước lượng ~4 ký tự/token, không phải hoá đơn API.

**Test cá nhân** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py) + 7 test bonus trong [`test_bonus.py`](../../lab/tests/student/test_bonus.py), log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 13 passed; log core [`pytest-core.txt`](../../lab/results/pytest-core.txt): 27 passed; toàn bộ `python lab/tools/test_lab.py -q`: 60 passed):

1. `test_user_markdown_read_write_edit` — đọc user chưa có file, ghi, edit đúng một lần, edit chuỗi không có trả False và giữ file, correction qua `update_facts`, đọc lại từ instance mới, `file_size` khớp byte, từ chối 5 ID không an toàn.
2. `test_compact_trigger` — chưa vượt ngưỡng thì chưa nén; sau nhiều lần nén vẫn giữ đúng 2 message cuối, summary vẫn có tên ở message đầu, summary < ½ phần lịch sử bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall` — dữ liệu ngoài dataset (Bảo Châu, Cần Thơ, bánh xèo): Advanced nhớ sau instance mới; Baseline nhớ trong thread cũ, quên ở thread mới, không tạo file.
4. `test_compact_reduces_prompt_load_on_long_thread` — 31 lượt dài: Advanced có compact, prompt < ½ Baseline, và vẫn trả lời đúng tên + nghề nói ở lượt đầu tiên.
5. (ngoài dataset) `test_correction_noise_and_question_outside_dataset` — Hải Phòng → Cần Thơ, Singapore là nơi đi họp, product manager là câu đùa, câu hỏi “con thú cưng… là gì.” không được ghi thành fact; câu trả lời không chứa giá trị cũ/nhiễu.
6. (ngoài dataset) `test_users_with_same_thread_name_are_isolated` — hai user dùng chung tên thread không lẫn tên/nơi ở.

**Lỗi tìm được và cách sửa:**

- Khi mô phỏng benchmark, câu recall “Nhắc lại giúp mình: tên, món ăn yêu thích và mình nuôi con gì.” kết thúc bằng dấu chấm nên bị coi là câu khẳng định, ghi đè `Thú cưng: gì` vào `User.md` (recall Standard 0.96). Sửa: bộ lọc câu hỏi trong `_SKIP_SENTENCE` bỏ thêm câu bắt đầu bằng “Nhắc lại / Tóm tắt”, câu kết thúc bằng “gì” và câu có “ở đâu”. Kiểm lại: recall Standard 1.00, hồ sơ cuối có `Thú cưng: corgi tên Bơ`, và test số 5 khoá hành vi này.
- Regex nghề ban đầu cho phép một từ ASCII đứng trước nên “chuyển sang MLOps engineer” bị bắt thành “sang MLOps engineer”, làm mất tín hiệu “chuyển sang” và không cập nhật correction nghề. Sửa: chỉ lấy đúng một từ trước danh từ nghề và xét phủ định theo mệnh đề. Kiểm lại bằng cách in fact trích từ từng lượt của dataset.
- Khi làm bonus B1, câu “Mình đang cân nhắc chuyển sang làm product manager.” không sinh fact nào kể cả khi tắt ngưỡng: từ phủ định “nhắc” khớp nhầm vào “cân nhắc”. Kết quả tình cờ đúng nhưng sai lý do. Sửa thành `(?<!cân )nhắc`; giờ câu này sinh fact với confidence 0.50 và bị ngưỡng B1 chặn đúng cơ chế. Benchmark chính không đổi (so `diff` với `benchmark.txt`).

## Bonus và tự đánh giá

Thực hiện **B1** và **B2**, chạy offline, đối chứng trước/sau trong [`lab/results/bonus.txt`](../../lab/results/bonus.txt) (tái hiện: `python lab/src/bonus_eval.py`, chạy hai lần cho output giống hệt). **Không** làm B3 (live mode): live path của hai agent vẫn để `NotImplementedError` và không được gọi khi `langchain_agent is None`.

### B1 — Confidence threshold

- `extract_fact_candidates` trả mỗi fact kèm confidence: tên 0.95; nơi ở/nghề 0.9 khi có tín hiệu mạnh (“sống”, “nơi ở”, “chuyển sang”, “nghề”, “làm”…), 0.75 khi chỉ có “ở”; đồ uống/món ăn nói rõ “yêu thích là” 0.9, chỉ khớp từ khoá 0.8; thú cưng 0.85; style/interests 0.8. Câu do dự (“có lẽ”, “hình như”, “đang cân nhắc”, “dự định”, “có khi”…) bị trừ 0.4.
- `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (0.7, field có sẵn trong `LabConfig`). `extract_profile_updates(message)` mặc định `min_confidence=0.0` nên interface CP1 không đổi.
- Đối chứng (kịch bản ngoài dataset, cùng input, chỉ đổi ngưỡng):

| Ngưỡng | Nơi ở | Nghề | Thú cưng | Sau câu “Mình đã chuyển sang sống ở Đà Lạt rồi.” |
|---|---|---|---|---|
| 0.0 (tắt) | Đà Lạt ✗ | product manager ✗ | mèo tên Mướp ✗ | Đà Lạt |
| 0.7 (bật) | Cần Thơ ✓ | data scientist ✓ | (không ghi) ✓ | Đà Lạt ✓ |

  Ba câu do dự (0.45–0.50) không còn ghi đè fact thật; khẳng định rõ (0.90) vẫn cập nhật được. Trên dataset, mọi fact có confidence ≥ 0.75 nên hai bảng benchmark giống hệt khi bật/tắt ngưỡng (không làm mất recall).
- Rủi ro: danh sách từ do dự là heuristic; câu chắc chắn nhưng có chữ “có lẽ” ở mệnh đề khác sẽ bị bỏ (false negative), còn câu do dự diễn đạt lạ vẫn lọt. Ngưỡng 0.7 nằm giữa 0.5 (do dự) và 0.75 (khẳng định yếu) — đổi trọng số phải chạy lại đối chứng.

### B2 — Memory decay có kiểm soát

- Đồng hồ logic = số lượt user (`UserProfileStore.tick`), không dùng giờ hệ thống → test xác định. Metadata (`mentions`, `last_seen` cho từng mục) nằm ở `memory_meta.json` cạnh `User.md`, không làm phình hồ sơ/prompt.
- Quy tắc (`apply_decay`): mục của **field danh sách** (style, interests) bị quên khi `clock − last_seen > window × mentions` — càng hay được nhắc càng sống lâu; khi nhắc lại, mục quay về hồ sơ với lịch sử `mentions` cũ. **Field đơn** (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) không bao giờ decay, chỉ đổi qua correction — vì quên tên hay nơi ở chỉ do lâu không nhắc là sai nghiêm trọng hơn nhiều so với một hồ sơ hơi dài.
- Mặc định **tắt** (benchmark chính không đổi). Bật bằng env `MEMORY_DECAY_TURNS=<window>` hoặc `agent.decay_window_turns`.
- Đối chứng trên Standard (Advanced, cùng input):

| Cấu hình | Prompt tokens | Recall | Memory growth (bytes) |
|---|---:|---:|---:|
| Decay tắt | 20228 | 1.00 | 491 |
| window = 40 | 18848 | 1.00 | 358 |
| window = 20 | 17818 | 1.00 | 325 |

  Hồ sơ gọn hơn ~27–34%, prompt giảm ~7–12%, recall giữ 1.00.
- **Nguy cơ quên fact còn đúng** (thấy rõ trong log): với window=20, “Python” — sở thích thật — bị quên ở lượt 24 và 89 rồi chỉ quay lại nhờ người dùng nhắc lại trước câu recall; “bullet”, “ví dụ thực chiến” cũng bị xoá dù người dùng vẫn muốn. Nếu câu hỏi recall đến ngay sau khi decay, recall sẽ giảm. Vì vậy decay chỉ áp cho field danh sách, mặc định tắt, và window nên lớn (≥ 40 lượt) hoặc chỉ dùng để cắt mục nhắc một lần (“rõ ý”).
- Test: [`test_bonus.py`](../../lab/tests/student/test_bonus.py) — 3 test B1 (confidence câu do dự, trước/sau trên agent, correction rõ vẫn qua ngưỡng), 4 test B2 (thời điểm quên chính xác theo tần suất, field đơn không decay + tắt thì không đổi, nhắc lại khôi phục cùng `mentions`, agent dùng decay vẫn giữ tên và sở thích mới).

| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | estimator dùng chung |
| C2 | 10/10 | CRUD, isolation, path containment |
| C3 | 15/15 | trigger, recent, summary kế thừa, giảm prompt |
| C4 | 10/10 | |
| C5 | 15/15 | |
| C6 | 10/10 | trong phạm vi heuristic đã nêu |
| C7 | 10/10 | |
| C8 | 10/10 | |
| C9 | 5/5 | |
| C10 | 10/10 | đủ hai bảng, trade-off, memory growth, giới hạn, AI/nguồn, log thật |
| **Bắt buộc** | **100/100** | hạn chế của trích fact heuristic ghi ở mục “Giới hạn” |
| B1 | 3/3 | ngưỡng có tác dụng, có đối chứng trước/sau và test |
| B2 | 3/3 | decay xác định theo thời gian + tần suất, có giải thích rủi ro |
| B3 | 0/4 | không làm live mode |
| **Bonus** | **6/10** | |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code hỗ trợ đọc đề và tóm tắt, gợi ý cách làm CP1–CP5 và soạn bản nháp báo cáo này.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md` của đề; helper `vi_text.py` được cấp.
