"""S4 · Ví dụ tính tay cho Dr. GRPO. Chạy: python -m pytest submission/stretch -q"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate, token_weight


def test_advantage_hand_example():
    # Nhóm [1, 0, 0, 1]: mean = 0.5.
    # GRPO: std mẫu = sqrt(1/3) ≈ 0.57735 -> A = ±0.5 / (0.57735 + 1e-4) ≈ ±0.86588.
    # Dr. GRPO: A = r - mean = ±0.5 (không chia std).
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo == pytest.approx([0.865875, -0.865875, -0.865875, 0.865875], abs=1e-6)
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]


def test_std_normalization_amplifies_easy_groups():
    # Nhóm 7/8 đúng: std nhỏ nên GRPO phóng đại advantage của mẫu sai duy nhất.
    rewards = [1, 1, 1, 1, 1, 1, 1, 0]
    grpo, _ = group_advantages(rewards, 8)
    dr = dr_grpo_advantages(rewards, 8)
    # mean = 0.875; std mẫu = sqrt(0.125) ≈ 0.35355 -> GRPO A_sai ≈ -0.875 / 0.35365 ≈ -2.4742
    assert grpo[-1] == pytest.approx(-0.875 / (0.125 ** 0.5 + 1e-4))
    assert dr[-1] == -0.875
    assert abs(grpo[-1]) > 2.8 * abs(dr[-1])


def test_aggregate_hand_example():
    # Token loss [[-1], [1, 1, 1, 5]], mask [[1], [1, 1, 1, 0]], max_len = 4.
    # GRPO   : mean(-1/1, 3/3) = (−1 + 1) / 2 = 0.0
    # DAPO   : (−1 + 3) / 4 token giữ lại = 0.5
    # Dr.GRPO: (−1 + 3) / (2 completion x 4) = 0.25
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25


def test_length_bias_of_grpo():
    # Hai completion sai (A < 0) dài 10 và 100 token, max_len = 128, batch 2 completion.
    # GRPO: token của câu dài nhận trọng số 1/(2*100), nhỏ hơn 10 lần câu ngắn 1/(2*10)
    #       -> câu sai dài bị phạt nhẹ hơn trên mỗi token: thiên lệch về câu dài.
    # Dr. GRPO: mọi token cùng trọng số 1/(2*128).
    short, long = token_weight("grpo", 10, 2, 128, 110), token_weight("grpo", 100, 2, 128, 110)
    assert short == pytest.approx(10 * long)
    assert token_weight("dr_grpo", 10, 2, 128, 110) == token_weight("dr_grpo", 100, 2, 128, 110) == 1 / 256
    assert token_weight("dapo", 10, 2, 128, 110) == token_weight("dapo", 100, 2, 128, 110) == 1 / 110
