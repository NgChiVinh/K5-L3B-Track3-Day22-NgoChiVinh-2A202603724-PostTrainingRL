"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON,
có khóa "net_quantity" với giá trị là số nguyên JSON (không phải bool, float,
chuỗi hay null) và bằng đáp án. Khóa trùng ở bất kỳ cấp nào, NaN/Infinity,
hay văn bản thừa quanh JSON đều cho 0.0. Khóa phụ khác được phép.

Vì sao cần chặn:
- Khóa trùng: json.loads mặc định giữ giá trị *cuối*, nên model có thể "đoán hai lần"
  {"net_quantity": 7, "net_quantity": 12}; parser khác lại giữ giá trị đầu.
- bool: trong Python True == 1 và isinstance(True, int) là True, nên {"net_quantity": true}
  lọt qua phép so sánh ngây thơ với đáp án "1".
- float: 12.0 == 12 nhưng vi phạm hợp đồng số nguyên.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("Khóa trùng trong object JSON.")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng {name} không hợp lệ trong JSON chuẩn.")


def verify_json(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or not _CANONICAL_INT.fullmatch(answer):
        return 0.0
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError, khóa trùng, NaN/Infinity, văn bản thừa
        return 0.0
    if not isinstance(value, dict) or "net_quantity" not in value:
        return 0.0
    quantity = value["net_quantity"]
    if type(quantity) is not int:  # loại bool (lớp con của int), float, str, None
        return 0.0
    return 1.0 if quantity == int(answer) else 0.0
