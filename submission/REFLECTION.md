# Phản tư (reflection) Day 22

Số liệu GPU ghi `CHƯA ĐO` khi chưa có run trong `results/own/`.

## 1 · p̂ = 0,95 và G = 8: xác suất zero-std và gradient

- P(zero-std) = 0,95⁸ + 0,05⁸ = 0,66342 + 3,9·10⁻¹¹ ≈ **0,6634** (`rlvr.data.zero_std_prob(0.95, 8)`, đúng với `tests/test_cp1_data.py`). Cứ 3 nhóm thì khoảng 2 nhóm toàn đúng.
- Khi cả nhóm cùng reward, advantage A_i = (r_i − mean) / (std + eps) = 0 với mọi i, nên số hạng policy gradient A_i·∇log π bằng 0. Với beta = 0 không có KL penalty, nên **gradient của nhóm đó bằng đúng 0**. Nhóm vẫn chiếm chỗ trong batch: với GRPO nó vẫn nằm trong mẫu số khi lấy trung bình các completion, nên pha loãng gradient của các nhóm có tín hiệu.
- So với log: CHƯA ĐO `frac_reward_zero_std`. Dự đoán offline là 0,4227 cho tập GRPO và 0,0277 cho tập DAPO (`results/calibration.json`). Khi model học tốt lên, p̂ của nhiều bài tiến về 1, nên tỷ lệ zero-std thực tế dự kiến tăng dần theo step.

## 2 · Điểm tăng nhờ format hay nhờ tính đúng hơn?

- Reward = correctness (0/1) + format (0/0,1). Correctness C1 đòi parse được dòng cuối, nên "đúng" kéo theo "đạt format". Vì vậy mức reward chỉ có thể là 1,1 (đúng), 0,1 (đúng format nhưng sai số) hoặc 0.
- Cách tách: P(đúng | đạt C1) = số mẫu correct / số mẫu formatted. Nếu pass@1 tăng nhưng P(đúng | đạt C1) gần như không đổi, phần tăng đến từ việc model học viết đúng format. Nếu P(đúng | đạt C1) tăng, model thực sự tính đúng hơn.
- Số liệu: CHƯA ĐO (cần `format_rate` và pass@1 của base, GRPO, DAPO trong `results/dev.json`).

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

- pass@1 đo xác suất một mẫu đúng; pass@4 đo xác suất có ít nhất một trong 4 mẫu đúng, tức đo độ phủ của phân phối.
- RL "mài nhọn" phân phối: entropy giảm, xác suất dồn vào lời giải model đã giỏi. pass@1 tăng, nhưng các đường giải thay thế bị bỏ, nên pass@4 tăng ít hoặc có thể giảm. Model gốc có entropy cao hơn có thể thua ở pass@1 nhưng thắng ở pass@4.
- Ví dụ tính tay (n = 4 mẫu mỗi bài):
  - Model A (đa dạng) đúng 2/4 trên mọi bài: pass@1 = 0,5, pass@4 = 1,0.
  - Model B (đã mài nhọn) đúng 4/4 trên 60% số bài và 0/4 trên 40% còn lại: pass@1 = 0,6, pass@4 = 0,6.
  - B thắng ở pass@1 nhưng thua xa ở pass@4: xếp hạng đảo chiều.
- Bảng checkpoint và entropy: CHƯA ĐO.

## 4 · CI 95% DAPO − GRPO; sai số chuẩn với 200 bài; cỡ mẫu cho 3 điểm phần trăm

- CI của DAPO − GRPO trên held-out: CHƯA ĐO (`results/metrics.json` → `comparisons.dapo_minus_grpo`).
- Xấp xỉ SE: một tỷ lệ p ≈ 0,5 trên 200 bài có SE = √(0,25/200) ≈ 0,035, nên CI ±6,9 điểm phần trăm. Với so sánh **ghép cặp** trên cùng bài, SE = sd(d)/√n, trong đó d là chênh pass@1 theo bài. Nếu sd(d) ≈ 0,3 (hai model tương quan mạnh), SE ≈ 0,3/√200 ≈ 0,021, nên CI ±4,2 điểm phần trăm. Một chênh 3 điểm phần trăm rất dễ chứa 0.
- Cỡ mẫu để phát hiện 3 điểm phần trăm (α = 0,05 hai phía, power 80%): n = ((1,96 + 0,84)·sd(d) / 0,03)². Với sd(d) = 0,3 thì n ≈ 784 bài; với sd(d) = 0,5 (ít tương quan) thì n ≈ 2.178 bài.
- Giả định: các bài độc lập; sd(d) ước lượng từ dev; pass@1 mỗi bài lấy trung bình 4 mẫu nên đã giảm nhiễu trong bài. Held-out chỉ có 2 họ nên bootstrap phân tầng theo họ không phản ánh biến thiên giữa các họ chưa thấy.

## 5 · Dữ liệu, loss, clip, mask, reward cùng đổi: kết luận được đến đâu?

- GRPO và DAPO ở bài này khác nhau đồng thời ở 6 thứ: tập train (ngẫu nhiên hay lọc 1 ≤ c ≤ 7), cách gộp loss (theo completion hay theo token), Clip-Higher (0,28 hay 0,2), mask completion bị cắt, phạt mềm độ dài, và Dynamic Sampling. Chỉ có 1 seed.
- Vì vậy chỉ kết luận được ở mức "gói DAPO so với gói GRPO, trên seed 22, trên 2 họ held-out". Không quy được hiệu ứng cho thành phần nào, và không biết kết quả có ổn định qua seed hay không.
- Phép đối chứng kế tiếp trên dev: ablation một biến mỗi lần với cùng seed (`configs/ablation/`). Ưu tiên `offline_sampling` (GRPO + tập DAPO) để tách hiệu ứng dữ liệu khỏi thuật toán, rồi `clip_higher` và `token_loss`. Mỗi cấu hình chạy ít nhất 3 seed và so bằng bootstrap ghép cặp trên dev, threshold chốt trước.

## 6 · Dùng verifier yếu làm reward khi train: metric nào báo động?

Các metric báo động:

- **Chênh lệch giữa reward train và độ chính xác C1 trên dev** (score inflation) tăng dần.
- **`format_rate` C1 giảm** trong khi reward vẫn tăng.
- **Độ dài và `completions/clipped_ratio` tăng**, hoặc completion chứa nhiều con số (đoán nhiều lần).
- **FPR trên hack bank:** verifier yếu nhận nhầm 25/40 = 0,625 (`data/hack_bank.jsonl`), nên chỗ hở để khai thác là rất lớn.

Reward train tăng chưa đủ để kết luận, vì:

- reward được đo bằng chính verifier đang bị tối ưu (định luật Goodhart);
- reward đo trên prompt train và mẫu on-policy, không phải held-out;
- reward gồm cả phần format.

Phải đánh giá bằng verifier chặt trên held-out, với threshold đã chốt trước. Số liệu run S1: CHƯA ĐO (không làm S1).

## 7 · Khi nào chọn RLVR, SFT hay DPO?

| Phương pháp | Tín hiệu thu được | Tác vụ thực tế phù hợp |
|---|---|---|
| RLVR | Đáp án kiểm chứng tự động được (pass/fail rẻ, chính xác) | Tính tồn kho ròng, đối soát số liệu, sinh SQL kiểm bằng kết quả chạy, code có unit test |
| SFT | Có sẵn bộ demo chất lượng (input → output mẫu) | Dạy format hoặc template mới (cold start trước RL), văn phong trả lời khách hàng theo mẫu của công ty, trích xuất trường từ phiếu |
| DPO | Chỉ có cặp ưa thích (A tốt hơn B) do người hoặc AI chấm, không có đáp án đúng duy nhất | Chọn giọng điệu email, tóm tắt báo cáo, mức lịch sự hoặc hữu ích của câu trả lời |

Nguyên tắc: tín hiệu kiểm chứng được và rẻ thì dùng RLVR; nhưng nếu model gốc gần như 0% đúng (mọi nhóm zero-std) thì cần SFT trước để có tín hiệu. Chỉ có đánh giá chủ quan thì dùng DPO.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Opus 5.5 của Anthropic), chạy trong VS Code.
- **Phần việc đã dùng:**
  - đọc và tóm tắt yêu cầu và ràng buộc của repo;
  - lập kế hoạch;
  - viết code cho 8 tệp `rlvr/` (data, verifiers, rewards, objectives, profiles, dynamic_sampling, metrics, hacking), các negative case và `NEW_EXPLOIT`, code bonus S3, S4 và bản vá minh họa trong `submission/stretch/`;
  - soạn nháp REPORT và REFLECTION.
- **Cách kiểm lại:**
  - chạy `python run.py check CP0` đến `CP5` và `python run.py test` (83 test qua);
  - `python -m pytest submission/stretch` (36 test qua);
  - thử thêm các ca biên ngoài test công khai (bool, ValueError, chuỗi rỗng, std = 0);
  - `trace` và `eval` trên dữ liệu mock;
  - đối chiếu mọi số liệu trong báo cáo với tệp nguồn được ghi kèm.
- Tôi đã đọc và hiểu lời giải thích cho từng hàm và chịu trách nhiệm giải thích mọi phần đã nộp.
