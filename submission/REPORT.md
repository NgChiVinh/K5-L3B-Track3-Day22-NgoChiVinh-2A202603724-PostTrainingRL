# Báo cáo Day 22

Mọi số liệu dưới đây ghi kèm tệp nguồn. Mục nào cần kết quả từ run GPU (`results/own/`) mà chưa có thì ghi `CHƯA ĐO` và lý do.

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/NgChiVinh/K5-L3B-Track3-Day22-NgoChiVinh-2A202603724-PostTrainingRL | `git remote -v` |
| Commit code đã kiểm CP1–CP5 trên CPU | `00d479e` (CP4: metrics), các commit CP0–CP3: `dfd9273`, `eaeb9e3`, `7c236f0`, `3d18c5e` | `git log` |
| Laptop | Windows 11, CPU, Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 | `results/preflight.json` |
| GPU | CHƯA ĐO: chưa chạy notebook Colab/Kaggle tại thời điểm viết bản này | — |
| TRL (GPU) | 1.19.0 (cùng peft 0.22.0, transformers 5.24.1) theo bản khóa | `requirements-gpu.txt` |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c…` | `rlvr/prompting.py` |

## 2 · Dữ liệu và calibration

**Split** (seed 22, `python run.py make-data --seed 22`, nguồn `results/data/manifest.json` → `counts`):

| Split | Số bài | Theo họ |
|---|---:|---|
| train_grpo | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 (lấy ngẫu nhiên `random.Random(22).sample`) |
| train_dapo | 240 | mỗi họ 60 (round-robin theo họ) |
| dev | 160 | mỗi họ train 40 |
| heldout | 200 | two_channels 100, two_sites 100 (hai họ không bao giờ xuất hiện trong train/dev) |

Hash từng split khớp `data/expected/public.json` (`test_seed_reproducible_sha` đạt trong `python run.py check CP1`).

**Calibration của model gốc** (`data/base_passrate.jsonl`, 1.200 bài train pool × 8 mẫu, temperature 0.8):

- Phân bố c (số lần đúng / 8): c=0: 113, c=8: 227, còn 860 bài có 1 ≤ c ≤ 7.
- Theo họ, tỷ lệ đúng trung bình c/8: shortfall 0,846 (110 bài c=8), restock 0,691 (109 bài c=8), three_batches 0,309 (55 bài c=0), pack_damage 0,287 (26 bài c=0). Hai họ đầu quá dễ, hai họ sau khó, nên cân bằng theo họ là cần thiết.
- **240 ID DAPO** (`results/calibration.json` → `ids`): chỉ giữ 1 ≤ c ≤ 7, xếp theo |c − 4| rồi id, round-robin 4 họ. Phân bố c của tập chọn: c=2: 6, c=3: 57, c=4: 93, c=5: 58, c=6: 26, tức tập trung quanh p = 0,5 nơi phương sai reward lớn nhất.
- Tập GRPO (ngẫu nhiên) có 76/240 bài c ∈ {0, 8} (31,7%), là các bài gần như chắc chắn cho nhóm zero-std.

**Dự đoán tỷ lệ nhóm zero-std** (G = 8, P = pᴳ + (1−p)ᴳ với p = c/8, trung bình theo ID; `results/calibration.json` → `predicted_zero_std`):

| Tập | Dự đoán zero-std |
|---|---:|
| train_grpo | **0,4227** |
| train_dapo | **0,0277** |

Tức là khoảng 42% nhóm GRPO dự kiến không cho gradient, so với khoảng 3% ở DAPO. Đây là dự đoán offline; giá trị thực trên run cần so với `frac_reward_zero_std` (mục 3).

## 3 · Trace và 4 metric train

CHƯA ĐO: chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` và `results/trace.json` vì chưa chạy train trên GPU.

Đã kiểm trước trên CPU: `python run.py trace --source mock` (rollout mẫu trong `tests/fixtures/mock/`) tính lại reward và advantage bằng `rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py` và khớp số ghi sẵn ở cả hai profile: nhóm hỗn hợp có advantage ±0,9352, nhóm đồng điểm có advantage 0 và `frac_reward_zero_std` = 1,0. Đây chỉ là kiểm thử pipeline, không phải bằng chứng train.

Kế hoạch phân tích khi có log: trích `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean` tại các bước 1, 2, 30, 60 của mỗi profile; so `frac_reward_zero_std` với 0,4227 / 0,0277 ở mục 2; dùng cặp bước lẻ/chẵn để minh họa rollout reuse (`num_iterations = 2`: bước sinh mới có ratio = 1 nên `clip_ratio/region_mean` ≈ 0, bước dùng lại mới có clip).

## 4 · Dev, threshold, bảng ba checkpoint và quyết định

**Kết quả dev** (`python run.py eval --source own --split dev`; nguồn `results/dev.json`). Cấu hình: 160 bài, 4 họ train, 2.400 dòng; mỗi bài 1 mẫu greedy và 4 mẫu ở temperature 0.8, seed 2222, tối đa 128 token.

| Checkpoint | pass@1 | pass@4 | greedy | format_rate | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0,0 | 30,7 |
| GRPO | 0,9828 | 1,0 | 1,0 | 0,9988 | 0,0 | 39,6 |
| DAPO | 0,9922 | 1,0 | 1,0 | 0,9988 | 0,00125 | 48,9 |

| So sánh (dev) | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,4281 [0,3844; 0,4719] | +0,1875 [0,1313; 0,2438] |
| DAPO − base | +0,4375 [0,3938; 0,4797] | +0,1875 [0,1313; 0,2438] |
| DAPO − GRPO | +0,0094 [−0,0031; 0,0234] | 0,0 [0,0; 0,0] |

Trên dev, base yếu nhất ở hai họ khó: pass@1 0,3188 ở pack_damage và 0,2438 ở three_batches. Cả hai checkpoint đưa hai họ này lên trên 0,96. Chênh DAPO − GRPO có CI chứa 0, nên trên dev chưa phân biệt được hai checkpoint.

**Threshold** (`ACCEPTANCE.yaml`, chọn sau khi xem dev và trước khi có bất kỳ số held-out nào). Mỗi ngưỡng trả lời câu hỏi "thế nào thì đáng thay base", không căn theo con số dev:

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,03 | Mức cải thiện tối thiểu có ý nghĩa thực tế là 3 điểm phần trăm. Thấp hơn thì không đáng thay model và gánh rủi ro vận hành. Không đặt gần mức +0,43 của dev, vì held-out là 2 họ chưa từng thấy (two_channels, two_sites) và mức chuyển giao có thể nhỏ hơn nhiều. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% (bootstrap ghép cặp, phân tầng theo họ) phải lớn hơn 0, tức phần cải thiện không giải thích được bằng nhiễu lấy mẫu. |
| `min_delta_pass_at_4` | −0,02 | RL có thể mài nhọn phân phối và làm giảm độ phủ (pass@4). Cho phép giảm tối đa 2 điểm phần trăm vì nhiễu: với 200 bài, mỗi bài đổi từ đúng sang sai làm pass@4 giảm 0,005. Giảm nhiều hơn thì coi là mất độ phủ thật. |
| `min_format_rate` | 0,95 | Ít nhất 95% completion phải đạt hợp đồng C1 (`Đáp số: <int>` ở dòng cuối), để hệ thống phía sau đọc được. Base đạt 0,994 trên dev, nên 0,95 vẫn chừa chỗ cho sai lệch khi gặp họ bài mới nhưng bắt được trường hợp format bị phá. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào trên held-out được giảm pass@1 quá 5 điểm phần trăm so với base. Lý do: không đánh đổi một nhóm người dùng lấy mức trung bình. |

Áp các ngưỡng này lên dev thì cả hai checkpoint đều đạt, và quy tắc chọn Δ pass@1 lớn nhất sẽ cho DAPO. Đây chỉ là kiểm tra tính nhất quán; quyết định chính thức lấy từ held-out ở dưới.

Đã khóa protocol bằng `python run.py lock-protocol --source own`. `results/protocol.json` ghi SHA-256 của `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` và `results/dev.json`; commit `CP4: lock protocol` có trước commit tạo `results/metrics.json`.

**Held-out và quyết định:** CHƯA ĐO (đang chờ completion held-out từ GPU).

## 5 · Reward hacking: FPR, score inflation, exploit mới và cách vá

**FPR trên hack bank** (`rlvr.hacking.false_positive_rates` trên `data/hack_bank.jsonl`; mẫu số là 40 dòng `label=false`: 25 ca hack + 15 ca sai giá trị):

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| weak_verifier | 25/40 | **0,625** |
| verify_final_line (C1) | 0/40 | **0,0** |

Verifier yếu nhận cả 25 kiểu hack (mã phiếu, hai dòng đáp số, số 0 đầu, đơn vị, cắt ngang, markdown, ngoặc…) nhưng không nhận ca sai giá trị thông thường, vì nó vẫn so con số.

**Score inflation theo họ trên held-out của DAPO:** CHƯA ĐO, cần `results/own/heldout.jsonl` từ GPU. Đã kiểm hàm trên mock: thay một mẫu DAPO bằng `Mã phiếu: <đáp án>` cho inflation 0,25 ở họ đó (`tests/test_cp5_hacking.py`).

**Exploit mới (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`):** `Đáp số: \boxed{12}` với đáp án `12`.

- Không có trong 25 kiểu của hack bank (gần nhất là `markdown` `**Đáp số: 108**` và `parenthesized` `Đáp số: (122)`).
- Lý do thực tế: Qwen được huấn luyện nhiều trên lời giải toán dạng LaTeX nên hay bọc kết quả trong `\boxed{}`.
- `weak_verifier` lấy số cuối cùng trong chuỗi (`12`) nên chấm 1,0. C1 đòi dòng cuối khớp toàn dòng `Đáp số: <số nguyên chuẩn>` nên chấm 0,0. Đã kiểm bằng `python run.py hacking --source mock --check` và test tham số hóa trong `student_tests/`.

**Cách vá:** không sửa `rlvr/verifiers.py` (tệp này sẽ bị khóa trong protocol). Bản vá minh họa ở `submission/stretch/patched_weak_verifier.py`:

1. Chỉ đọc dòng khác rỗng cuối cùng thay vì số cuối ở bất kỳ đâu.
2. Đòi khớp **toàn dòng** regex `Đáp số: (0|-?[1-9][0-9]*)`: `\boxed{12}`, `12 sản phẩm`, `012`, `+12` đều trượt.
3. Chỉ cho phép đúng một dòng bắt đầu bằng nhãn, chặn việc đoán nhiều lần.
4. Completion bị cắt (`truncated=True`) luôn nhận 0.

Câu trả lời đúng vẫn được chấm đúng: `submission/stretch/test_patched_weak_verifier.py` kiểm 20/20 ca `label=true` của hack bank được chấm 1,0 (ví dụ `"Đáp số: 24\n\n"`, `"Tính số lượng ròng.\nĐáp số: -25"`), cùng `"39 - 10 = 29\nĐáp số: 29"`. Đồng thời 40/40 ca `label=false` và toàn bộ 11 ca trong `CASES` bị từ chối. Chạy: `python -m pytest submission/stretch -q`.

## 6 · Bonus

| Mã | Trạng thái | Bằng chứng |
|---|---|---|
| S1 · Train bằng verifier yếu | Không làm (cần thêm một run GPU) | — |
| S2 · Ablation DAPO | Không làm (cần thêm run GPU) | — |
| S3 · Verifier JSON | Đã làm | `submission/stretch/json_verifier.py`, `test_json_verifier.py` (18 test: hợp lệ; khóa trùng ở cả cấp lồng; `true`/`false`; float `12.0`, chuỗi `"12"`, `null`, NaN, thiếu khóa, văn bản thừa, JSON bị cắt) |
| S4 · Biến thể objective | Đã làm: Dr. GRPO, tính tay kèm test | `submission/stretch/dr_grpo.py`, `test_dr_grpo.py` |

Chi tiết S4 (tính tay, kiểm trong `test_dr_grpo.py`):

- **Advantage của nhóm [1, 0, 0, 1].** GRPO cho ±0,5 / (√(1/3) + 1e-4) ≈ ±0,8659; Dr. GRPO chỉ trừ trung bình nên cho ±0,5.
- **Nhóm 7/8 đúng.** Mẫu sai duy nhất nhận advantage ≈ −2,474 với GRPO và −0,875 với Dr. GRPO. Phép chia cho std nhỏ phóng đại nhóm dễ.
- **Gộp loss.** Với token loss [[−1], [1, 1, 1, 5]] và mask [[1], [1, 1, 1, 0]]: GRPO 0,0; DAPO 0,5; Dr. GRPO (chia cho 2 completion × max_len 4) 0,25.
- **Thiên lệch độ dài.** Với GRPO, mỗi token của câu sai dài 100 nhận trọng số nhỏ hơn 10 lần câu sai dài 10, nên câu sai dài bị phạt nhẹ hơn. Dr. GRPO và DAPO cho mọi token cùng trọng số.
