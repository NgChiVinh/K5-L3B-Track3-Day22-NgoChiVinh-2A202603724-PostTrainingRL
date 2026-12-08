"""S3 · Chạy: python -m pytest submission/stretch -q"""

import pytest

from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0, "explanation": "120 - 120"}', "0"),
])
def test_valid(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    assert verify_json('{"net_quantity": 7, "net_quantity": 12}', "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0
    assert verify_json('{"net_quantity": 12, "meta": {"a": 1, "a": 2}}', "12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',          # sai giá trị
    '{"net_quantity": 12.0}',        # float
    '{"net_quantity": "12"}',        # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"quantity": 12}',              # thiếu khóa
    '[{"net_quantity": 12}]',        # không phải object
    'Đáp số: {"net_quantity": 12}',  # văn bản thừa
    '{"net_quantity": 12} xong',
    '{"net_quantity": NaN}',
    '{"net_quantity": 12',           # JSON hỏng (bị cắt)
])
def test_wrong_values_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_bad_answer_or_types():
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
