"""Chạy: .venv/Scripts/python -m pytest -q submission/stretch (cần PYTHONUTF8=1 trên Windows)."""

import json
from pathlib import Path

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier

BANK = [json.loads(line) for line in
        Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]


def test_new_exploit_blocked():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0


def test_valid_answers_still_accepted():
    valid = [row for row in BANK if row["label"]]
    assert len(valid) == 20
    assert all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)


def test_negative_answer_still_accepted():
    assert patched_weak_verifier("349 + 540 = 889\n971 + 412 = 1383\nĐáp số: -494", "-494") == 1.0


def test_patch_lowers_false_positive_rate():
    negatives = [row for row in BANK if not row["label"]]
    weak = sum(weak_verifier(row["text"], row["answer"]) for row in negatives)
    patched = sum(patched_weak_verifier(row["text"], row["answer"]) for row in negatives)
    assert patched < weak
