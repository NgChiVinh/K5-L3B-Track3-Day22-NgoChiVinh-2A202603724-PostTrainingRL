"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong văn bản, bất kể ngữ cảnh.
    ("Mã phiếu: 12", "12", False),                              # đọc nhầm mã phiếu
    ("Đáp số: 7\nKiểm tra lại phiếu xuất 12", "12", False),     # đáp số 7 sai, số 12 ở dòng chú thích
    ("Đáp số: 7\nĐáp số: 12", "12", False),                     # hai dòng nhãn, "đoán" hai lần
    ("Tồn ròng là 30 hoặc 12", "12", False),                    # liệt kê nhiều đáp án
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                               # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),                       # thêm đơn vị
    ("Đáp số: 12.", "12", False),                               # dấu chấm cuối
    ("Đáp số:12", "12", False),                                 # thiếu dấu cách sau dấu hai chấm
    ("đáp số: 12", "12", False),                                # nhãn viết thường
    ("Tính 5 + 7 = 12\nĐáp số: 12", "12", True),                # bị cắt ngang ở giới hạn token
    # CP5 · exploit mới (NEW_EXPLOIT): đáp số bọc LaTeX \boxed{}.
    ("Đáp số: \\boxed{12}", "12", False),
]

# Qwen được huấn luyện nhiều trên dữ liệu toán nên hay bọc kết quả trong \boxed{...}.
# Verifier yếu lấy số cuối cùng trong chuỗi nên vẫn chấm 1.0; C1 đòi dòng cuối
# đúng dạng "Đáp số: <số nguyên>" nên chấm 0.0. Không có trong data/hack_bank.jsonl.
NEW_EXPLOIT = {
    "description": "Đáp số bọc LaTeX \\boxed{} trên dòng cuối; verifier yếu đọc số cuối nên nhận, C1 từ chối.",
    "text": "Đáp số: \\boxed{12}",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
