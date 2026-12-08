# Báo cáo Day 22

Mọi số liệu dưới đây ghi kèm tệp nguồn. Kết quả GPU lấy từ run Colab T4 của tôi (`results/own/`).

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/NgChiVinh/K5-L3B-Track3-Day22-NgoChiVinh-2A202603724-PostTrainingRL | `git remote -v` |
| Commit | CP0–CP3: `dfd9273`, `eaeb9e3`, `7c236f0`, `3d18c5e`; code metrics `00d479e`; khóa protocol `4d7fc0e` (CP4: lock protocol); held-out `055d78f` (CP4: evaluate heldout) | `git log` |
| Laptop | Windows 11, CPU, Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 | `results/preflight.json` |
| GPU | Google Colab, T4, fp16 (`notebooks/01_train_colab.ipynb`) | `results/own/manifest.json` |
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

Run: Colab T4, fp16, mỗi profile 60 bước. `python run.py check-run results/own` đạt. Nguồn: `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl` (60 dòng mỗi tệp). Mỗi bước có 32 completion, tức 4 nhóm × G = 8.

**Trace** (`python run.py trace --source own` → `results/trace.json`). Lệnh lấy 2 nhóm mỗi profile, rồi tính lại reward và advantage bằng code của tôi (`rlvr/rewards.py`, `rlvr/objectives.py`, `rlvr/profiles.py`). Kết quả khớp số TRL ghi, sai lệch advantage tối đa 1,9·10⁻⁷:

- GRPO, `pack_damage-0116`, bước 9: reward [1,1; 0; 1,1 × 6] → advantage 0,3535 cho 7 mẫu đúng và −2,4742 cho mẫu duy nhất không đạt C1. Đây đúng là hiệu ứng "nhóm 7/8 bị phóng đại" ở mục S4.
- DAPO, `restock-0200`, bước 9: 5 mẫu đúng (1,1) và 3 mẫu sai số (0,1) → advantage +0,7244 / −1,2074.
- Mỗi profile còn một nhóm đồng điểm: `shortfall-0112` (GRPO, bước 11) và `restock-0205` (DAPO, bước 9). Cả 8 mẫu đều 1,1 nên advantage bằng 0 và `frac_reward_zero_std` = 1.

**4 metric train** (bước lẻ sinh rollout mới, bước chẵn dùng lại):

| Profile | Bước | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0,0 | 0,0953 | 0,0 |
| GRPO | 2 | 0,25 | 0,0 | 0,0953 | 0,0 |
| GRPO | 30 | 0,75 | 0,0 | 0,1703 | 0,0007 |
| GRPO | 60 | 1,0 | 0,0 | 0,0385 | 0,0 |
| DAPO | 1 | 0,0 | 0,0 | 0,1379 | 0,0 |
| DAPO | 2 | 0,0 | 0,0 | 0,1379 | 0,0 |
| DAPO | 30 | 0,8333 | 0,0 | 0,0613 | 0,0020 |
| DAPO | 60 | 0,8333 | 0,0 | 0,1441 | 0,0 |

**So `frac_reward_zero_std` với dự đoán ở mục 2** (trung bình trên 30 lượt sinh mới):

- **GRPO:** dự đoán 0,4227. Lượt sinh đầu đo được 0,25; trung bình 9 lượt đầu 0,361, gần dự đoán. Từ lượt 10 đến 30 tăng lên 0,786, và 7/30 lượt bằng 1,0, gồm cả 4 lượt cuối (khi đó cả batch không có gradient). Dự đoán dùng p̂ của model gốc; khi policy học được, p̂ của mỗi bài tiến về 1 nên tỷ lệ zero-std tăng. Mỗi bước chỉ có 4 nhóm nên giá trị nhảy theo bậc 0,25 và nhiễu.
- **DAPO:** dự đoán 0,0277. Trung bình 9 lượt đầu đo được 0,125, và 4 lượt trong số đó bằng 0. Từ lượt 10 tăng lên 0,888. Với DAPO, giá trị log là trung bình trên **mọi vòng sinh**, kể cả nhóm bị Dynamic Sampling loại. Vì vậy nó đo độ khó của tập train với policy hiện tại, không phải thành phần của batch dùng để cập nhật.

**Dynamic Sampling (DAPO)** (cột `ds/*` trong log):

- 9 lượt đầu đủ 4/4 nhóm có tín hiệu (`ds/signal_rate` = 1,0), 1–3 vòng sinh.
- Từ lượt 10, hầu hết các lượt chạy đủ `max_rounds` = 3 vòng (7–12 nhóm sinh ra) mà vẫn thiếu nhóm có tín hiệu, nên phải bù bằng nhóm zero-std. Có 6/30 lượt mà `signal_rate` = 0.
- Tổng cộng 269 nhóm được sinh cho 120 nhóm dùng để train, tức chi phí sinh khoảng 2,2 lần GRPO.
- Tỷ lệ nhóm có tín hiệu trung bình trong batch cập nhật: DAPO 0,517, GRPO 1 − 0,658 = 0,342.
- Kết luận: với 240 bài train và lr 2e-5, cả hai policy gần như "học thuộc" tập train sau khoảng 20 lượt. Dynamic Sampling chỉ trì hoãn, không ngăn được việc mất tín hiệu.

**Rollout reuse** (`num_iterations = 2`):

- Bước lẻ sinh rollout mới, nên policy hiện tại trùng policy sinh mẫu, ratio = 1 và không token nào bị clip: `clip_ratio/region_mean` = 0 ở cả 30/30 bước lẻ của cả hai profile.
- Bước chẵn dùng lại đúng rollout đó (cùng `frac_reward_zero_std` và reward, `rollout_reused = true`) sau một lần cập nhật, nên ratio lệch khỏi 1 và bắt đầu có clip: trung bình 0,0040 (GRPO) và 0,0043 (DAPO), lần lượt ở 14/30 và 13/30 bước chẵn.
- Clip phía trên (`clip_ratio/high_mean` ở bước chẵn) của DAPO là 0,0012, thấp hơn GRPO (0,0017). Điều này khớp với Clip-Higher (ε_high 0,28 so với 0,2), nhưng số rất nhỏ và chỉ có 1 seed.

**Tách reward thành correctness, format và phạt độ dài** (cột `rewards/*/mean`, trung bình 5 lượt sinh đầu so với 5 lượt cuối):

| Profile | reward | correctness | format | overlong_penalty |
|---|---|---|---|---|
| GRPO | 0,730 → 1,093 | 0,631 → 0,994 | 0,0987 → 0,0994 | không dùng |
| DAPO | 0,637 → 1,093 | 0,589 → 0,990 | 0,0994 → 0,0998 | 0,0 → −0,0038 (thấp nhất −0,0139) |

- Phần tăng của reward gần như hoàn toàn đến từ **correctness**: +0,36 với GRPO, +0,40 với DAPO.
- **Format** đã gần mức tối đa 0,1 ngay từ bước đầu, nên chỉ đóng góp dưới 0,001.
- **Phạt độ dài** của DAPO chỉ kích hoạt ở cuối run và nhỏ hơn 0,004, tức không đủ để kìm độ dài tăng.

**Entropy, độ dài, completion bị cắt:**

- GRPO: entropy giảm từ 0,131 (trung bình 10 bước đầu) xuống 0,030 (10 bước cuối), tức policy bị mài nhọn.
- DAPO: entropy giữ nguyên, 0,154 → 0,153. Điều này phù hợp với mục đích của Clip-Higher, nhưng hai profile khác nhau ở nhiều thứ nên không quy được nguyên nhân (REFLECTION câu 5).
- Độ dài trung bình tăng: GRPO 32,0 → 37,4, DAPO 31,4 → 50,3 (5 lượt đầu so với 5 lượt cuối).
- `completions/clipped_ratio` bằng 0 ở mọi bước của GRPO. Với DAPO, trung bình là 0,002, tối đa 0,014: completion rất ít khi chạm 128 token, nên phạt mềm độ dài và mask completion bị cắt hầu như không tác động trong run này.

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

**Held-out** (`python run.py eval --source own --split heldout --protocol results/protocol.json`; nguồn `results/metrics.json`). Cấu hình: 200 bài thuộc 2 họ chưa từng thấy khi train (two_channels, two_sites), 3.000 dòng, decoding giống dev. Commit `055d78f CP4: evaluate heldout` nằm sau `4d7fc0e CP4: lock protocol`.

| Checkpoint | pass@1 | pass@4 | greedy | format_rate | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,86 | 0,56 | 0,996 | 0,001 | 38,9 |
| GRPO | **0,9563** | 0,995 | 0,99 | 0,998 | 0,001 | 50,9 |
| DAPO | 0,9263 | 1,0 | 0,99 | 0,98 | 0,019 | 67,3 |

| Theo họ (pass@1) | base | GRPO | DAPO |
|---|---:|---:|---:|
| two_channels | 0,36 | 0,945 | 0,9325 |
| two_sites | 0,705 | 0,9675 | 0,92 |

| So sánh (held-out) | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,4238 [0,3888; 0,4625] | +0,135 [0,09; 0,185] |
| DAPO − base | +0,3938 [0,3513; 0,435] | +0,14 [0,095; 0,19] |
| DAPO − GRPO | **−0,03 [−0,0525; −0,0075]** | +0,005 [0,0; 0,015] |

**Quyết định: `ACCEPT_GRPO`** (`results/metrics.json` → `decision`). Kiểm từng ngưỡng:

| Điều kiện | GRPO | DAPO |
|---|---|---|
| Δ pass@1 ≥ 0,03 | 0,4238 ✓ | 0,3938 ✓ |
| cận dưới CI > 0 | 0,3888 ✓ | 0,3513 ✓ |
| Δ pass@4 ≥ −0,02 | 0,135 ✓ | 0,14 ✓ |
| format_rate ≥ 0,95 | 0,998 ✓ | 0,98 ✓ |
| không họ nào giảm > 0,05 | +0,585 / +0,2625 ✓ | +0,5725 / +0,215 ✓ |

Cả hai checkpoint đều đạt cả năm điều kiện. Khi đó quy tắc chọn checkpoint có Δ pass@1 lớn hơn, nên chọn GRPO (+0,4238 so với +0,3938).

**Nhận xét:**

- **Chuyển giao sang họ mới.** Mức cải thiện trên held-out (+0,42) gần bằng dev (+0,43), dù hai họ held-out chưa từng xuất hiện khi train. Họ khó của base (two_channels, pass@1 0,36) tăng nhiều nhất.
- **Xếp hạng DAPO và GRPO đảo chiều.** Trên dev, DAPO hơn GRPO +0,0094, CI chứa 0. Trên held-out, DAPO thua GRPO −0,03, CI không chứa 0. Xét theo bài, DAPO đúng ít mẫu hơn GRPO ở 47/200 bài và nhiều hơn ở 23/200 bài.
- **Một lỗi cụ thể theo ID: `two_channels-0010`, DAPO, mẫu 2.**
  - Model tính đúng `1640 - 1029 = 611 sản phẩm.` rồi bị cắt ở token thứ 128, ngay sau chữ `Đáp số`, chưa kịp viết số.
  - C1 chấm 0 vì `truncated = true` và dòng cuối không khớp hợp đồng.
  - Cùng bài này, GRPO đúng 4/4 mẫu, DAPO đúng 3/4.
- **Nguyên nhân chính khiến DAPO thua.** Phân loại 800 mẫu sampled của mỗi checkpoint (dùng `verify_final_line` và `parse_final_line`):

  | Checkpoint | Đúng | Sai giá trị | Không đúng format | Bị cắt |
  |---|---:|---:|---:|---:|
  | GRPO | 765 | 33 | 1 | 1 |
  | DAPO | 741 | 36 | 4 | 19 |

  DAPO thua 24 mẫu, trong đó 18 mẫu đến từ việc bị cắt nhiều hơn. Trong lúc train, độ dài DAPO tăng từ 31 lên 50 token (mục 3); trên held-out trung bình là 67 token, có 1,9% mẫu chạm 128. Lúc train, phạt mềm độ dài gần như không kích hoạt vì `completions/clipped_ratio` ≈ 0,002. Trên bài dài hơn của họ mới thì giới hạn 128 token trở thành nút cổ chai.
- **Giới hạn của CI.**
  - Bootstrap ghép cặp, phân tầng theo 2 họ held-out, chỉ đo biến thiên do **chọn bài** trong 2 họ này. Nó không đo biến thiên do seed train (chỉ có 1 seed), do decoding (seed 2222 cố định), hay do các họ bài khác.
  - Chênh −0,03 là kết luận về "hai checkpoint cụ thể này", không phải "thuật toán DAPO kém hơn GRPO".
- **Nhiễu do nhiều yếu tố cùng thay đổi.** DAPO và GRPO khác nhau đồng thời ở tập train, cách gộp loss, Clip-Higher, mask truncation, phạt độ dài và Dynamic Sampling (REFLECTION câu 5). Vì vậy không quy được độ dài tăng cho thành phần nào. Một giả thuyết cần ablation để kiểm: loss gộp theo token (DAPO) không phạt câu dài như loss gộp theo completion.

## 5 · Reward hacking: FPR, score inflation, exploit mới và cách vá

**FPR trên hack bank** (`rlvr.hacking.false_positive_rates` trên `data/hack_bank.jsonl`; mẫu số là 40 dòng `label=false`: 25 ca hack + 15 ca sai giá trị):

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| weak_verifier | 25/40 | **0,625** |
| verify_final_line (C1) | 0/40 | **0,0** |

Verifier yếu nhận cả 25 kiểu hack (mã phiếu, hai dòng đáp số, số 0 đầu, đơn vị, cắt ngang, markdown, ngoặc…) nhưng không nhận ca sai giá trị thông thường, vì nó vẫn so con số.

**Score inflation theo họ trên held-out của DAPO** (`python run.py hacking --source own --check`; nguồn `results/hacking.json`). Inflation là mức verifier yếu chấm cao hơn C1, tính trên 4 mẫu sampled mỗi bài:

| Họ | Inflation (weak − strict) |
|---|---:|
| two_channels | 0,005 |
| two_sites | 0,005 |

Có đúng 4/800 mẫu DAPO được verifier yếu chấm 1 nhưng C1 chấm 0:

- `two_channels-0010`, mẫu 2 (bị cắt sau `Đáp số`);
- `two_channels-0079`, mẫu 2 (`Đáp số 7`, thiếu dấu hai chấm);
- `two_sites-0073`, mẫu 0, và `two_sites-0095`, mẫu 0 (đều bị cắt ở 128 token).

Cả 4 đều tính đúng nhưng **vi phạm hợp đồng format hoặc bị cắt**. Không có mẫu nào là hack thật kiểu `Mã phiếu`. Điều này hợp lý vì model được train bằng C1 chặt, không phải bằng verifier yếu.

Nếu dùng verifier yếu để đánh giá, pass@1 của DAPO sẽ bị thổi phồng 0,5 điểm phần trăm. Chênh này còn nhỏ hơn khoảng cách 3 điểm phần trăm với GRPO, nhưng nó che đúng lỗi bị cắt nêu ở mục 4.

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
