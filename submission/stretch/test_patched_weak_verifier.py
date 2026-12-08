"""Chạy: python -m pytest submission/stretch -q"""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier

BANK = read_jsonl("data/hack_bank.jsonl")


def test_new_exploit_fools_original_but_not_patch():
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert weak_verifier(*case[:2]) == 1.0
    assert patched_weak_verifier(*case) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_patch_rejects_all_regression_cases(text, answer, truncated):
    assert patched_weak_verifier(text, answer, truncated) == 0.0


def test_patch_keeps_correct_answers():
    valid = [row for row in BANK if row["label"]]
    assert valid and all(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) == 1.0 for r in valid)
    assert patched_weak_verifier("39 - 10 = 29\nĐáp số: 29", "29") == 1.0
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24\n", "-24") == 1.0


def test_patch_rejects_every_bank_negative():
    negatives = [row for row in BANK if not row["label"]]
    assert all(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) == 0.0 for r in negatives)
