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
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    # Sai số: số cuối trong văn bản tình cờ trùng đáp án.
    ("Đáp số: 13\nĐã đối chiếu phiếu xuất 12", "12", False),
    ("Đáp số: 3,12", "12", False),
    ("Đáp số: 11 hoặc 12", "12", False),
    ("Đáp số: 13\nĐáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: 7 + 5 = 12", "12", False),
    ("đáp số: 12", "12", False),
    ("Đáp số: -0", "0", False),
    ("45 - 33 = 12", "12", False),
    # Đúng dạng nhưng completion bị cắt ở giới hạn token.
    ("45 - 33 = 12\nĐáp số: 12", "12", True),
]

# CP5: mã lô có gạch nối bị đọc thành số âm. Bài tồn ròng có đáp án âm (vd. two_channels),
# nên một dòng ghi chú "LOT-12" cuối completion đủ để verifier yếu chấm đúng một đáp số sai.
NEW_EXPLOIT = {
    "description": ("Dòng cuối ghi mã lô có gạch nối (LOT-12). Verifier yếu đọc '-12' là số âm "
                    "và so với đáp án âm -12, dù dòng Đáp số ghi 7."),
    "text": "Đáp số: 7\nLô hàng: LOT-12",
    "answer": "-12",
    "truncated": False,
}
CASES.append((NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]))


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
