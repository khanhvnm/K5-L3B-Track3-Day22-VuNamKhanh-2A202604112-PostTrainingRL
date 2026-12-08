"""Bản vá minh họa cho NEW_EXPLOIT (REPORT mục 5), không thay rlvr/verifiers.py đã khóa.

Verifier yếu lấy số cuối cùng khớp -?[0-9]+ ở bất kỳ đâu, nên "LOT-12" bị đọc thành -12.
Bản vá giữ tinh thần "dễ dãi" của verifier yếu nhưng sửa hai chỗ:
  1. Chỉ đọc dòng cuối khác rỗng, và dòng đó phải chứa nhãn "Đáp số:".
  2. Dấu trừ chỉ là dấu âm khi không dính vào chữ hay số đứng trước (không phải gạch nối).
"""

import re

_NUMBER = re.compile(r"(?<![0-9A-Za-zÀ-ỹ-])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or "Đáp số:" not in lines[-1]:
        return 0.0
    numbers = _NUMBER.findall(lines[-1].split("Đáp số:", 1)[1])
    try:
        return float(bool(numbers) and int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
