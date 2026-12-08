"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO mà bài báo chỉ ra là gây thiên lệch:
1. Chia advantage cho std nhóm → nhóm gần như toàn đúng/toàn sai (std nhỏ) bị phóng đại.
   Dr. GRPO chỉ trừ trung bình: A_i = r_i - mean(r).   (= group_advantages(scale="none"))
2. Chia loss mỗi completion cho độ dài |o_i| → với advantage âm, completion sai càng dài
   thì mỗi token bị phạt càng nhẹ, nên model có xu hướng sinh câu sai dài hơn.
   Dr. GRPO chia tổng loss cho hằng số (số completion x max_completion_length),
   giống loss_type="dr_grpo" của TRL.
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask) or any(len(a) != len(b) for a, b in zip(per_token, mask)):
        raise ValueError("per_token và mask phải cùng hình dạng.")
    if not per_token:
        return 0.0
    kept = math.fsum(x for row, flags in zip(per_token, mask) for x, m in zip(row, flags) if m == 1)
    return kept / (len(per_token) * max_len)


def token_weight(loss_type: str, length: int, n_completions: int, max_len: int, total_tokens: int) -> float:
    """Trọng số gradient của một token trong completion dài `length` theo từng cách gộp."""
    if loss_type == "grpo":
        return 1 / (n_completions * length)
    if loss_type == "dapo":
        return 1 / total_tokens
    if loss_type == "dr_grpo":
        return 1 / (n_completions * max_len)
    raise ValueError(loss_type)
