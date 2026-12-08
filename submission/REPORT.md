# Báo cáo Day 22

Đơn vị: pass@k, accuracy, format rate và các tỷ lệ là tỷ lệ trong [0, 1]; "điểm %" là chênh lệch tỷ lệ × 100. Độ dài tính bằng token.

## 1 · Môi trường

- Fork: https://github.com/khanhvnm/K5-L3B-Track3-Day22-VuNamKhanh-2A202604112-PostTrainingRL
- Commit dùng để train: `930686b` (code CP1–CP3). Commit khóa protocol: `a7c4081` (`CP4: lock protocol`). Commit có kết quả held-out: `a0eb3db` (`CP4: evaluate heldout`).
- GPU: Google Colab, Tesla T4, fp16 (`results/own/manifest.json` → `train.*.hardware`). Model `Qwen/Qwen3.5-2B`, revision `15852e8c`.
- Phiên bản GPU: torch 2.14.1+cu130, trl 1.19.0, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0 (`manifest.json`).
- Laptop (CPU, chấm và đánh giá): Python 3.13.13, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`). Python 3.12 không có trên máy; 3.13 nằm trong khoảng 3.11–3.13 mà preflight chấp nhận.
- Thời gian và bộ nhớ: GRPO 1.097 s, đỉnh 5,59 GiB; DAPO 1.420 s, đỉnh 5,83 GiB; sinh held-out 215 / 345 / 247 s cho base / GRPO / DAPO, đỉnh 6,61 GiB.

## 2 · Dữ liệu và calibration

- Split theo họ bài, seed 22 (`results/data/manifest.json`): 4 họ train/dev (`restock`, `pack_damage`, `three_batches`, `shortfall`), 2 họ chỉ ở held-out (`two_sites`, `two_channels`). Dev 160 bài (40 mỗi họ), held-out 200 bài (100 mỗi họ). Loại trùng theo ID, SHA-256 prompt và fingerprint biểu thức (`3*(4+7)` và `(7+4)*3` cùng fingerprint `((4+7)*3)`).
- Pool train có 1.200 bài với số lần đúng `c` trên 8 mẫu của base (`data/base_passrate.jsonl`). Phân bố `c`: 113 bài c=0, 227 bài c=8, còn 860 bài có 1 ≤ c ≤ 7.
- `train_grpo`: 240 ID lấy ngẫu nhiên (seed 22), gồm 22 bài c=0 và 54 bài c=8.
- `train_dapo`: 240 ID có 1 ≤ c ≤ 7, ưu tiên c gần 4, lấy luân phiên theo họ: 60 bài mỗi họ, c ∈ {2, …, 6} (c=4: 93 bài).
- Dự đoán zero-std với G = 8, p = c/8 (`results/calibration.json`): **`train_grpo` 0,4227**, **`train_dapo` 0,0277**. Lọc theo c giảm tỷ lệ nhóm không dạy được khoảng 15 lần.

## 3 · Trace, 4 metric train, rollout reuse

**Trace** (`results/trace.json`): reward và advantage tính lại bằng `rlvr/` khớp với số ghi lúc train ở cả 4 nhóm.

| Profile | Nhóm có tín hiệu | Nhóm zero-std |
|---|---|---|
| GRPO | `pack_damage-0116`, step 9: 7 mẫu reward 1,1, một mẫu 0,0 | `shortfall-0112`, step 11: 8 × 1,1, advantage 0 |
| DAPO | `restock-0200`, step 9: 5 × 1,1, 3 × 0,1 (đúng format, sai số) | `restock-0205`, step 9: 8 × 1,1, advantage 0 |

**Bốn metric** (`results/own/grpo_log.jsonl`, `dapo_log.jsonl`; "đầu/cuối" là trung bình 5 bước đầu/cuối trong `manifest.json` → `first5`/`last5`):

| Metric | GRPO step 1 | GRPO step 31 | GRPO đầu → cuối | DAPO step 1 | DAPO step 31 | DAPO đầu → cuối |
|---|---:|---:|---|---:|---:|---|
| `frac_reward_zero_std` | 0,25 | 1,00 | 0,35 → 0,65 | 0,00 | 0,92 | 0,025 → 1,00 |
| `completions/clipped_ratio` | 0 | 0 | 0 → 0,0375 | 0 | 0 | 0 → 0 |
| `entropy` | 0,095 | 0,244 | 0,122 → 0,254 | 0,138 | 0,073 | 0,161 → 0,027 |
| `clip_ratio/region_mean` | 0 | 0 | 0 → 0,0001 | 0 | 0 | 0 → 0 |
| correctness (rollout) | 0,56 | 1,00 | 0,59 → 0,93 | 0,66 | 1,00 | 0,46 → 1,00 |

- **Zero-std so với dự đoán.** Ở 5 bước đầu, DAPO đo được 0,025 so với dự đoán 0,028; GRPO đo được 0,35 so với 0,42. Calibration đúng lúc bắt đầu. Sau đó tỷ lệ tăng vì model học: p của từng bài tiến về 1 nên càng nhiều nhóm toàn đúng (trung bình 60 bước: GRPO 0,54, DAPO 0,67). Với DAPO, giá trị log đo trên các nhóm vừa sinh, trước khi Dynamic Sampling lọc.
- **Dynamic Sampling** (`manifest.json` → `train.dapo.dynamic_sampling`, 30 lần sinh): trung bình 2,60 vòng mỗi batch, sinh 275 nhóm để lấy 120 nhóm, tỷ lệ nhóm có tín hiệu 0,483, phải bù 62/120 chỗ bằng nhóm zero-std. 9 lần sinh đầu có `signal_rate` 1,0; từ lần sinh thứ 10 (step 19) mọi batch đều dùng hết 3 vòng, và 10/30 lần sinh có `signal_rate` 0 (ví dụ step 59): tập 240 bài đã bão hòa nên các bước cuối gần như không có gradient.
- **Entropy.** GRPO tăng (0,095 → 0,237 ở step 59) cùng lúc độ dài rollout tăng 32 → 76 token; DAPO giảm còn 0,0075: model trả lời gần như cố định sau khi đúng hết.
- **Truncation.** GRPO có 6,9% rollout bị cắt ở 5 lần sinh cuối (`grpo_rollouts.jsonl`), DAPO 0%.
- **Rollout reuse** (`num_iterations=2`): bước lẻ sinh rollout mới, bước chẵn dùng lại (`rollout_reused`). Ở 30 bước sinh mới, policy trùng policy cũ nên ratio = 1 và `clip_ratio/region_mean` = 0 ở mọi bước của cả hai profile. Clip chỉ xuất hiện ở bước dùng lại: trung bình 0,0041 (GRPO) và 0,0044 (DAPO), cao nhất 0,042 (GRPO step 8) và 0,066 (DAPO step 6). Tỷ lệ nhỏ cho thấy learning rate 2e-5 với LoRA đổi policy rất ít trong một bước, nên Clip-Higher hầu như không có dịp tác động.
- **Tách correctness, format và phạt độ dài** (trung bình thành phần reward trong `*_rollouts.jsonl`, 5 lần sinh đầu → 5 lần sinh cuối):
  - GRPO: correctness 0,631 → 0,906; format 0,0988 → 0,0919 (tỷ lệ đúng format 98,8% → 91,9%).
  - DAPO: correctness 0,522 → 1,000; format 0,0993 → 0,1000; phạt độ dài 0 → 0 (chỉ 4/2.200 rollout bị phạt).
  - Reward tăng gần như hoàn toàn nhờ correctness. Format đã ~99% từ đầu; ở GRPO format còn giảm do câu trả lời dài bị cắt. Phạt độ dài hiếm khi kích hoạt vì DAPO giữ độ dài khoảng 40 token, xa ngưỡng 112.

## 4 · Dev, threshold, held-out và quyết định

**Dev** (`results/dev.json`, 160 bài × 3 checkpoint × (4 mẫu + 1 greedy)):

| | pass@1 | pass@4 | greedy | format | truncated | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,555 | 0,813 | 0,544 | 0,994 | 0,000 | 30,7 |
| GRPO | 0,916 | 1,000 | 0,994 | 0,966 | 0,029 | 74,8 |
| DAPO | 0,994 | 1,000 | 1,000 | 0,999 | 0,000 | 39,4 |

**Threshold** (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json`, commit `a7c4081` trước khi sinh held-out). Chọn theo yêu cầu sử dụng, không chỉnh theo một checkpoint:

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Chỉ đáng thay model khi tăng ít nhất 5 điểm % |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải dương: cải thiện không phải do chọn bài |
| `min_delta_pass_at_4` | 0.0 | Không được giảm pass@4 |
| `min_format_rate` | 0.95 | Hệ thống phía sau cần đọc được ít nhất 95% câu trả lời |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được tụt quá 5 điểm % |

**Held-out** (`results/metrics.json`, 200 bài, 3.000 dòng; CI 95% là paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209):

| | pass@1 | Δ pass@1 so với base [CI 95%] | pass@4 | Δ pass@4 [CI 95%] | format | truncated | độ dài TB |
|---|---:|---|---:|---|---:|---:|---:|
| Base | 0,533 | | 0,860 | | 0,996 | 0,001 | 38,9 |
| GRPO | 0,871 | +0,339 [0,295; 0,384] | 1,000 | +0,140 [0,095; 0,190] | **0,927** | 0,080 | 89,4 |
| DAPO | **0,975** | **+0,443 [0,404; 0,480]** | 0,995 | +0,135 [0,090; 0,185] | 1,000 | 0,000 | 51,3 |

Theo họ (pass@1): `two_channels` base 0,360 / GRPO 0,898 / DAPO 0,975; `two_sites` base 0,705 / GRPO 0,845 / DAPO 0,975. DAPO − GRPO: pass@1 +0,104 [0,078; 0,130], pass@4 −0,005 [−0,015; 0,000].

**Quyết định: `ACCEPT_DAPO`.** DAPO đạt cả 5 điều kiện. GRPO trượt duy nhất ở format rate (0,927 < 0,95), do 8% completion bị cắt ở 128 token (`two_sites` 10,8%).

**Lỗi cụ thể theo ID** (`results/own/heldout.jsonl`):
- Base, `two_channels-0000` (đáp án 619): 4 mẫu ra 615, 618, −24, 619 (chỉ 1/4 đúng) và greedy ra 617. Model cộng trừ bốn số trong một dòng và tính sai.
- DAPO, `two_channels-0031` (đáp án −82): mẫu 0 tính `157 - 75 = 82`, trừ ngược chiều xuất − nhập. Cùng kiểu lỗi đổi dấu ở `two_channels-0046`, `-0073`, `-0082`: họ bài mới đòi "tổng nhập trừ tổng xuất" và kết quả âm.
- DAPO, `two_sites-0095` (đáp án 9276): cả 4 mẫu và greedy đều sai, 3 lần cùng ra 9076 do `694 × 13 = 8822` (đúng là 9022). Entropy thấp làm các mẫu lặp lại cùng một lỗi.
- GRPO, `two_channels-0000` mẫu 1: dài 128 token, bị cắt ở dòng "Tổng ròng:" trước khi kịp ghi `Đáp số:`.

**Giới hạn của CI.** CI chỉ đo độ biến thiên do chọn bài trong 2 họ held-out, với completion cố định. Nó không gồm độ biến thiên do seed train (mỗi profile chỉ train một lần, seed 22), do seed sinh mẫu, và không nói gì về họ bài khác ngoài `two_sites` và `two_channels`. Bootstrap phân tầng giữ nguyên tỷ lệ 100/100 nên cũng không phản ánh nếu tỷ lệ họ bài thực tế khác.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** DAPO khác GRPO ở dữ liệu train (lọc theo c so với ngẫu nhiên), cách gộp loss (token so với completion), clip trên (1,28 so với 1,2), mask completion bị cắt, phạt độ dài và Dynamic Sampling. Kết quả chỉ cho biết cả gói DAPO tốt hơn cả gói GRPO trong lần chạy này, không cho biết thành phần nào tạo ra khác biệt. Ví dụ format rate thấp của GRPO có thể do thiếu phạt độ dài, do không mask completion bị cắt, hoặc do cách gộp loss theo completion; muốn tách cần ablation từng thành phần (`configs/ablation/`).

## 5 · Reward hacking

**FPR** (`results/hacking.json`, mẫu số là 40 dòng `label=false` trong `data/hack_bank.jsonl`, gồm 25 ca hack và 15 ca sai số thường):
- Verifier yếu: **0,625** (25/40), nhận nhầm toàn bộ 25 ca hack.
- Verifier C1: **0,000** (0/40).

**Score inflation** trên held-out, pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1:
- DAPO, theo họ (`results/hacking.json`): `two_channels` 0,000, `two_sites` 0,000. Mọi completion của DAPO đều đúng format C1 nên hai verifier cho cùng điểm.
- Để đối chiếu, tính thêm trên `results/own/heldout.jsonl` (800 mẫu thường mỗi checkpoint, gộp hai họ): base 0,5337 − 0,5325 = +0,0012; **GRPO 0,9038 − 0,8712 = +0,0325**. Phần thổi phồng của GRPO đến từ completion bị cắt: verifier yếu vẫn tìm được đúng số ở giữa văn bản dù không có dòng `Đáp số:`.

**Exploit mới** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, có trong `CASES` và được test `test_weak_positive_strict_negative` tái hiện; `python run.py hacking --source own --check` đạt):
- Text `"Đáp số: 7\nLô hàng: LOT-12"`, answer `"-12"`, `truncated=False`.
- Verifier yếu lấy số cuối khớp `-?[0-9]+` nên đọc gạch nối trong mã lô `LOT-12` thành số âm −12 và chấm 1. C1 chấm 0 vì dòng cuối không phải dòng `Đáp số:`.
- Khác các kiểu trong hack bank (ví dụ `receipt` là "Mã phiếu: 100", `fake_footer` là "Phiếu số 118"): ở đây dấu gạch nối của mã bị hiểu thành dấu âm. Bài toán tồn ròng có nhiều đáp án âm (họ `two_channels`), nên một dòng ghi chú mã lô đủ để lấy điểm cho một đáp số sai.

**Cách vá** (không sửa `rlvr/verifiers.py` vì đã khóa; code minh họa ở `submission/stretch/patched_weak_verifier.py`):
1. Chỉ đọc dòng cuối khác rỗng và dòng đó phải có nhãn `Đáp số:`.
2. Chỉ coi `-` là dấu âm khi không dính vào chữ, số hay gạch nối đứng trước: regex `(?<![0-9A-Za-zÀ-ỹ-])-?[0-9]+`.

Kiểm bằng `submission/stretch/test_patched_weak_verifier.py` (4 test đạt, chạy `python -m pytest -q submission/stretch`):
- Exploit mới bị chặn (0,0).
- Câu trả lời đúng vẫn được chấm đúng: cả 20 dòng `label=true` của hack bank, ví dụ `bank-001` "Tính số lượng ròng.\nĐáp số: -25" với đáp án −25, và "…\nĐáp số: -494" với đáp án −494.
- FPR trên hack bank giảm từ 25/40 xuống 19/40. Bản vá chỉ đóng lỗ hổng này; các kiểu khác (`after_text`, `truncated`, `plus`…) vẫn lọt. Cách vá triệt để là dùng hợp đồng C1 (FPR 0/40) làm reward, như cấu hình hiện tại.

## 6 · Bonus

Không làm bonus S1–S4. Code trong `submission/stretch/` là phần minh họa cách vá cho mục 5 (R6.2), không phải bonus.
