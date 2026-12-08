"""Split tasks and calibrate offline group sampling."""

from itertools import zip_longest
import json
import re
from statistics import fmean

from rlvr.prompting import prompt_hash

_SPACES = " \t\r\n\f\v"
_OPERAND = re.compile(rf"[{_SPACES}]*(\(|-?[0-9]+)")
_OPERATOR = re.compile(rf"[{_SPACES}]*([-+*)])")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = ("heldout", "dev", "train_pool")


def _nonempty_str(value):
    return isinstance(value, str) and value != ""


def _check_task(row):
    """Gây ValueError nếu một bài thiếu trường hoặc sai kiểu."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi bài phải là dict.")
    if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là str: {row['id']}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(
            isinstance(message, dict) and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str) for message in prompt):
        raise ValueError(f"prompt phải là danh sách message có role và content: {row['id']}")
    if row.get("split") not in _SPLIT_PRIORITY:
        raise ValueError(f"split phải là train_pool, dev hoặc heldout: {row['id']}")


def _correct_counts(passrates):
    """Kiểm bảng calibration rồi trả dict id -> số lần đúng c trên 8 mẫu."""
    counts = {}
    for row in passrates:
        if not isinstance(row, dict) or not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("Mỗi dòng calibration cần id và family là str khác rỗng.")
        if type(row.get("c")) is not int or not 0 <= row["c"] <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8: {row['id']}")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in counts:
            raise ValueError(f"ID lặp trong bảng calibration: {row['id']}")
        counts[row["id"]] = row["c"]
    return counts


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là str.")
    # Shunting-yard: values giữ chuỗi đã chuẩn hóa, operators giữ toán tử và "(" đang chờ.
    values, operators = [], []

    def reduce_top():
        op = operators.pop()
        right, left = values.pop(), values.pop()
        if op in "+*":
            left, right = sorted((left, right))
        values.append(f"({left}{op}{right})")

    position, need_operand = 0, True
    end = len(expr.rstrip(_SPACES))
    while position < end:
        # Dấu trừ là dấu âm khi đang chờ toán hạng, là phép trừ khi vừa đọc xong toán hạng.
        pattern = _OPERAND if need_operand else _OPERATOR
        match = pattern.match(expr, position, end)
        if match is None:
            raise ValueError(f"Biểu thức sai cú pháp tại vị trí {position}: {expr!r}")
        token, position = match.group(1), match.end()
        if token == "(":
            operators.append(token)
        elif token == ")":
            while operators and operators[-1] != "(":
                reduce_top()
            if not operators:
                raise ValueError(f"Thừa ngoặc đóng: {expr!r}")
            operators.pop()
        elif need_operand:
            values.append(str(int(token)))
            need_operand = False
        else:
            # ">=" gộp toán tử cùng bậc trước, cho kết hợp trái.
            while operators and operators[-1] != "(" and _PRECEDENCE[operators[-1]] >= _PRECEDENCE[token]:
                reduce_top()
            operators.append(token)
            need_operand = True
    if need_operand:
        raise ValueError(f"Biểu thức thiếu toán hạng: {expr!r}")
    while operators:
        if operators[-1] == "(":
            raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
        reduce_top()
    return values[0]


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    prepared = []
    for row in rows:
        _check_task(row)
        if row["family"] in heldout_families:
            split = "heldout"
        elif row["split"] != "heldout":
            split = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out: {row['id']}")
        try:
            row_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as error:
            raise ValueError(f"Bài không ghi được thành JSON: {row['id']}") from error
        order = (row["id"], _SPLIT_PRIORITY.index(split), row_json)
        prepared.append((order, split, row, prompt_hash(row["prompt"]), expr_fingerprint(row["expr"])))
    prepared.sort(key=lambda item: item[0])

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for _, split, row, prompt_key, fingerprint in prepared:
        if row["id"] in seen_ids or prompt_key in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(prompt_key)
        seen_fingerprints.add(fingerprint)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1:  # NaN và vô cực cũng trượt phép so sánh này
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    _correct_counts(passrates)
    eligible = sorted((row for row in passrates if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    # Mỗi phần tử của zip_longest là một vòng round-robin; None đánh dấu họ đã hết.
    rounds = zip_longest(*(queues[family] for family in sorted(queues)))
    return [task_id for one_round in rounds for task_id in one_round if task_id is not None][:n]


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    counts = _correct_counts(passrates)
    zero_std_prob(0.5, G)  # kiểm G kể cả khi ids rỗng
    if any(not isinstance(task_id, str) or task_id not in counts for task_id in ids):
        raise ValueError("Có ID không nằm trong bảng calibration.")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID bị lặp.")
    if not ids:
        return 0.0
    return fmean(zero_std_prob(counts[task_id] / 8, G) for task_id in ids)
