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

CHƯA ĐO: chưa có `results/dev.json`, `results/protocol.json`, `results/metrics.json` vì chưa có completion từ GPU. `ACCEPTANCE.yaml` để `null` như yêu cầu khi không có run GPU. Không chọn threshold khi chưa có số dev.

Code đánh giá đã kiểm: `python run.py eval --source mock --split dev` chạy hết pipeline (pass@k, bootstrap phân tầng theo họ với seed 2209 và 2.000 vòng, chỉ số phân vị 49 và 1949).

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
