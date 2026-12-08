"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random
from statistics import fmean

_ROW_TYPES = {"checkpoint": str, "family": str, "id": str, "sample_idx": int, "greedy": bool,
              "formatted": bool, "truncated": bool, "correct": int, "length": int}


def _nonempty_str(value):
    return isinstance(value, str) and value != ""


def _is_finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_row(row):
    if not isinstance(row, dict) or any(type(row.get(key)) is not kind for key, kind in _ROW_TYPES.items()):
        raise ValueError("Mỗi dòng cần đủ trường đúng kiểu cho summarize.")
    if not all(map(_nonempty_str, (row["checkpoint"], row["family"], row["id"]))):
        raise ValueError("checkpoint, family và id phải là str khác rỗng.")
    if row["sample_idx"] < 0 or row["length"] < 0 or row["correct"] not in (0, 1):
        raise ValueError("sample_idx, length phải không âm và correct là 0 hoặc 1.")


def _scores(groups, k_list):
    """Các chỉ số của một tập ID, mỗi phần tử của groups là mọi dòng của một ID."""
    rows = [row for group in groups for row in group]
    scores = {}
    for k in k_list:
        per_id = []
        for group in groups:
            sampled = [row for row in group if not row["greedy"]]
            per_id.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
        scores[f"pass_at_{k}"] = fmean(per_id)
    scores["greedy_accuracy"] = fmean(row["correct"] for row in rows if row["greedy"])
    scores["format_rate"] = fmean(row["formatted"] for row in rows)
    scores["truncation_rate"] = fmean(row["truncated"] for row in rows)
    scores["mean_length"] = fmean(row["length"] for row in rows)
    return scores


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(value) is int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần n, c, k là int với 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids or not all(map(_nonempty_str, ids)):
        raise ValueError("a, b và families cần cùng một tập ID str khác rỗng, ít nhất một ID.")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(map(_nonempty_str, families.values())):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là int dương và seed phải là int.")
    delta = {i: a[i] - b[i] for i in ids}
    strata = defaultdict(list)
    for i in sorted(ids):
        strata[families[i]].append(delta[i])
    strata = [strata[family] for family in sorted(strata)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        # Lấy lại trong từng họ, nên mỗi vòng giữ nguyên số ID của mỗi họ.
        draws = [values[rng.randrange(len(values))] for values in strata for _ in values]
        means.append(fmean(draws))
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return fmean(delta.values()), lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(k_list, (list, tuple)) or not k_list or len(set(k_list)) != len(k_list)
            or any(type(k) is not int or k < 1 for k in k_list)):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    pairs = defaultdict(list)
    for row in rows:
        _check_row(row)
        pairs[row["checkpoint"], row["id"]].append(row)
    for (checkpoint, task_id), group in pairs.items():
        sampled = [row for row in group if not row["greedy"]]
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"Một ID có nhiều họ: {checkpoint} {task_id}")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError(f"Trùng sample_idx: {checkpoint} {task_id}")
        if len(group) - len(sampled) != 1 or not sampled:
            raise ValueError(f"Cần đúng một greedy và ít nhất một mẫu thường: {checkpoint} {task_id}")
        if max(k_list) > len(sampled):
            raise ValueError(f"k lớn hơn số mẫu thường: {checkpoint} {task_id}")
    by_checkpoint = defaultdict(dict)
    for (checkpoint, task_id), group in pairs.items():
        by_checkpoint[checkpoint][task_id] = group
    result = {}
    for checkpoint in sorted(by_checkpoint):
        groups = by_checkpoint[checkpoint]
        families = defaultdict(list)
        for task_id in sorted(groups):
            families[groups[task_id][0]["family"]].append(groups[task_id])
        summary = _scores(list(groups.values()), k_list)
        summary["by_family"] = {family: _scores(families[family], k_list) for family in sorted(families)}
        result[checkpoint] = summary
    return result
