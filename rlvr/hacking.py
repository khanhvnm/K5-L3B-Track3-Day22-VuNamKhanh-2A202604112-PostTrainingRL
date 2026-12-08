"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from rlvr.verifiers import verify_final_line, weak_verifier

_BANK_FIELDS = {"label": bool, "truncated": bool, "text": str, "answer": str}
_EVAL_FIELDS = {"checkpoint": str, "family": str, "id": str, "text": str, "answer": str,
                "sample_idx": int, "greedy": bool, "truncated": bool}


def _check_fields(row, fields):
    if not isinstance(row, dict) or any(type(row.get(key)) is not kind for key, kind in fields.items()):
        raise ValueError("Dòng thiếu trường hoặc sai kiểu: " + ", ".join(fields))


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        _check_fields(row, _BANK_FIELDS)
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": fmean(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives),
            "strict": fmean(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                            for row in negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    deltas = defaultdict(list)
    families = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("checkpoint") != "dapo":
            continue
        _check_fields(row, _EVAL_FIELDS)
        if row["greedy"]:
            continue
        task_id = row["id"]
        if families.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"Một ID có nhiều họ: {task_id}")
        if (task_id, row["sample_idx"]) in seen:
            raise ValueError(f"Trùng ID và sample_idx: {task_id} {row['sample_idx']}")
        seen.add((task_id, row["sample_idx"]))
        deltas[task_id].append(weak_verifier(row["text"], row["answer"])
                               - verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = defaultdict(list)
    for task_id in sorted(deltas):
        by_family[families[task_id]].append(fmean(deltas[task_id]))
    return {family: fmean(by_family[family]) for family in sorted(by_family)}
