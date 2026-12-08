"""R6.2 · Cách vá verifier yếu trước exploit \\boxed{} (NEW_EXPLOIT) và các exploit cùng họ.

Không sửa rlvr/verifiers.py (đã khóa trong protocol). Bản vá minh họa ở đây.

Lỗ hổng gốc: weak_verifier lấy *số cuối cùng xuất hiện ở bất kỳ đâu* trong văn bản
(`re.findall(r"-?[0-9]+", text)[-1]`), nên mọi thứ bao quanh con số (\\boxed{}, đơn vị,
markdown, dòng chú thích phía sau, mã phiếu…) đều lọt qua.

Bản vá: chỉ đọc dòng khác rỗng cuối cùng, đòi khớp *toàn dòng* mẫu
"Đáp số: <số nguyên chuẩn>", chỉ một dòng nhãn, và từ chối completion bị cắt.
Câu trả lời đúng hợp đồng vẫn được chấm 1.0 (kiểm trên mọi ca label=True của hack bank).
"""

import re

_LABEL = "Đáp số:"
_FINAL_LINE = re.compile(re.escape(_LABEL) + r" (0|-?[1-9][0-9]*)")


def patched_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated is not False:
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL_LINE.fullmatch(lines[-1])  # neo cả dòng: "\\boxed{12}" không khớp "<số nguyên>"
    if match is None:
        return 0.0
    if sum(line.lstrip().startswith(_LABEL) for line in lines) != 1:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
