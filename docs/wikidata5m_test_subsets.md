# Tập con test wikidata5m: cách tạo, độ tin cậy và cách báo cáo

Ghi chú này phục vụ việc lí giải trong paper khi đánh giá trên tập con của test wikidata5m thay vì toàn bộ test.
Các số liệu đo ngày 2026-11-16 trên các file hiện có.

## 1. Các tập dữ liệu

| File | Số câu | Lấy từ | Dùng cho |
|---|---|---|---|
| `brink_dataset/wikidata5m/test.tsv` | 3464 | toàn bộ test | số cuối cùng nếu ngân sách cho phép |
| `brink_dataset/wikidata5m/test_subset_1000.tsv` | 1000 | test | so sánh với baseline, chênh khoảng 5 đến 7 điểm |
| `brink_dataset/wikidata5m/test_subset_500.tsv` | 500 | `test_subset_1000` | so sánh khi chênh từ 8 điểm trở lên |
| `brink_dataset/wikidata5m/smoke_val.tsv` | 500 | val | phát triển, dò lỗi; không báo cáo trong paper |
| `brink_dataset/wikidata5m/val_calibration.tsv` | val trừ smoke | val | fit calibration |

Tạo lại tập con test bằng `python create_smoke_subset.py --split test --n 500 1000 --seed 42`. Cùng tham số thì ra
cùng file.

- **Lồng nhau:** `test_subset_500` ⊂ `test_subset_1000` ⊂ `test`. Kết quả đã chạy trên 500 câu được dùng lại
  khi mở rộng lên 1000 câu, chỉ cần chạy thêm 500 câu còn lại.
- **Tách biệt:** không câu nào trùng với `smoke_val`, vì smoke lấy từ val.
- **Không tinh chỉnh trên tập con test.** Mọi lựa chọn siêu tham số, prompt và ngưỡng làm trên val/`smoke_val`.
  Tập con test được cố định trước khi xem bất kỳ kết quả nào, nên nó vẫn là dữ liệu test thật sự.

## 2. Thiết kế lấy mẫu

`create_smoke_subset.py` lấy mẫu **systematic có thứ tự (implicit stratification)**:

1. Xáo ngẫu nhiên test theo seed, để thứ tự bên trong một tầng là ngẫu nhiên.
2. Sắp xếp ổn định theo `(target_relation, rule_index, direction, q_degree)`. Mỗi đặc trưng lấy từ phần kết luận
   của `grounding`; `q_degree` là bậc của `q_entity` trên `incomplete_facts.tsv`, đồ thị mà agent thực sự đi.
3. Chọn các vị trí `⌊u + k·N/n⌋` với `k = 0..n−1` và `u ~ U[0, N/n)`.

Mỗi tầng nhận số câu tỉ lệ với kích thước của nó, giống phân tầng tỉ lệ (proportional stratified sampling).
Xác suất chọn từng câu gần như bằng nhau: với n = 500, đo trên 2000 seed được 0.122 đến 0.175, trong khi mục tiêu
là n/N = 0.144. Phần lệch đến từ việc cắt số nguyên ở biên tầng, và sai lệch nó gây ra không đáng kể.

**Độ đại diện, đo bằng khoảng cách TV giữa tập con và toàn test (0 là giống hệt):**

| Đặc trưng | 1000 câu | 500 câu | 500 câu ngẫu nhiên đơn giản (trung bình 200 seed) |
|---|---|---|---|
| target_relation | 0.020 | 0.038 | 0.151 |
| rule_index | 0.028 | 0.059 | 0.207 |
| hops | 0.001 | 0.007 | 0.020 |
| direction | 0.000 | 0.005 | 0.008 |
| degree_bin | 0.007 | 0.016 | 0.032 |
| Relation được phủ | 96/102 | 92/102 | |
| Rule được phủ | 162/174 | 153/174 | |

Câu có gold edge theo chiều ngược (`q` là tail của cạnh gold, câu hỏi hỏi chiều ngược với gold) chiếm 240/3464
(6.9%) trong test, 69/1000 (6.9%) và 37/500 (7.4%) trong hai tập con. Đây là đặc điểm của benchmark và được giữ
nguyên, nên tỉ lệ này ảnh hưởng tới tập con giống như tới toàn test.

## 3. Công thức

Ký hiệu: `N = 3464` (toàn test), `n` là cỡ tập con, `f = (N − n)/(N − 1)` là hệ số hiệu chỉnh tổng thể hữu hạn
(finite population correction, FPC). Ta có f = 0.856 với n = 500 và f = 0.712 với n = 1000.

### 3.1 Khoảng tin cậy của một metric trên tập con so với giá trị trên toàn test

Metric nhị phân theo câu (Hits@Any, Hits@Hard), với p̂ là giá trị đo trên tập con:

```
SE(p̂) = sqrt( p̂(1 − p̂) / n · f )
CI95  = p̂ ± 1.96 · SE(p̂)
```

Metric liên tục theo câu (Precision, Recall, F1 trung bình theo câu), với s là độ lệch chuẩn mẫu của metric theo
từng câu trên tập con:

```
SE = s / sqrt(n) · sqrt(f)
```

**HHR = Hits@Hard / Hits@Any** là tỉ số của hai trung bình, nên dùng bootstrap theo câu: lấy lại mẫu có hoàn lại
từ n câu khoảng 10 000 lần, tính HHR mỗi lần, rồi lấy phân vị 2.5% và 97.5%. Hướng khác là phương pháp delta. HHR
nhiễu hơn từng thành phần của nó.

Các công thức trên giả định lấy mẫu ngẫu nhiên đơn giản. Lấy mẫu systematic không có ước lượng phương sai không
chệch, nhưng phân tầng ngầm chỉ làm phương sai **nhỏ hơn hoặc bằng** mức ngẫu nhiên đơn giản (xem §4). Vì vậy
khoảng tin cậy theo công thức này là **thận trọng** và được dùng để báo cáo.

**Nửa độ rộng khoảng 95%, đơn vị điểm phần trăm:**

| p | n = 500 | n = 1000 |
|---|---|---|
| 0.5 | ±4.1 | ±2.6 |
| 0.7 hoặc 0.3 | ±3.7 | ±2.4 |
| 0.9 hoặc 0.1 | ±2.4 | ±1.6 |

### 3.2 So sánh ghép cặp: hai hệ thống chạy trên cùng tập con

Với mỗi câu i, đặt `d_i = y_A,i − y_B,i ∈ {−1, 0, 1}`. Gọi `b` là tỉ lệ câu A đúng mà B sai, `c` là tỉ lệ câu B
đúng mà A sai. Tỉ lệ bất đồng là `b + c`.

```
Δ̂        = b − c                              (= Hits_A − Hits_B)
SE(Δ̂)    = sqrt( ((b + c) − (b − c)²) / n · f )
CI95      = Δ̂ ± 1.96 · SE(Δ̂)
Kiểm định = McNemar trên số câu bất đồng (exact binomial nếu số câu bất đồng < 25)
```

Với metric liên tục (F1), dùng paired t-test hoặc paired bootstrap trên hiệu theo câu.

**Cỡ mẫu để phát hiện chênh lệch Δ** với α = 0.05 hai phía và power 80% (`(1.96 + 0.84)² = 7.84`):

```
n0 = 7.84 · (b + c) / Δ²
n  = n0 / (1 + (n0 − 1) / N)        (hiệu chỉnh tổng thể hữu hạn)
```

| Tỉ lệ bất đồng b + c | Δ = 5 điểm | Δ = 8 điểm | Δ = 10 điểm |
|---|---|---|---|
| 0.15 | ~390 | ~170 | ~115 |
| 0.20 | ~530 | ~230 | ~150 |
| 0.30 | ~740 | ~330 | ~220 |

Với K baseline, nếu muốn khẳng định "hơn từng baseline", hãy dùng Bonferroni α/K, hoặc Holm. Khi đó 1.96 trong
công thức thành `z_{1−α/(2K)}`, ví dụ 2.39 với K = 3.

**Tham chiếu thực nghiệm (fb15k_237, 540 câu, gpt-4o-mini, kết quả thật từng câu):**
- Hai biến thể prior gần nhau (finetune và pretrain) bất đồng 13.9% số câu, Δ = +1.3 điểm. Không tập nào trong
  các tập ở đây phát hiện được mức chênh này.
- Hai cấu hình khác nhau rõ (finetune và run 20261109) bất đồng 28.7%, Δ = +17.6 điểm.

Các hệ thống khác loại nên được giả định bất đồng ở mức khoảng 0.3. Tốt nhất là đo trực tiếp `b + c` trên
`smoke_val` trước khi chọn cỡ tập con.

### 3.3 So sánh với số liệu đã công bố trên toàn test

Số của các work khác được đo trên toàn test nên **không có sai số lấy mẫu**. Ta không có dự đoán từng câu của họ,
nên phép so sánh **không ghép cặp được**. Sai số của hiệu `p̂_ours − p_theirs` chính bằng SE(p̂_ours) ở §3.1.
Chênh lệch nhỏ hơn nửa độ rộng khoảng tin cậy (khoảng ±4 điểm với 500 câu, ±2.6 điểm với 1000 câu) không được
diễn giải là khác biệt.

## 4. Bằng chứng mô phỏng: phân tầng giúp được bao nhiêu

Mô phỏng với outcome tổng hợp có hiệu ứng theo relation, rule, hướng và bậc, `p ≈ 0.5`, 1000 lần lấy mẫu. Bảng
dưới là nửa độ rộng 95% của |tập con − toàn test|, đơn vị điểm phần trăm, dạng systematic / ngẫu nhiên đơn giản:

| Tầng giải thích metric (R²) | n = 500 | n = 1000 |
|---|---|---|
| ~0.06 (không có tín hiệu) | ~4 / 3.8 | ~2.7 / 2.7 |
| 0.26 | 3.5 / 3.9 | 2.4 / 2.5 |
| 0.47 | 2.5 / 4.1 | 1.9 / 2.6 |

Kết luận: lợi ích thu hẹp khoảng tin cậy phụ thuộc vào mức metric thật biến thiên theo tầng. Trên trung bình,
systematic không bao giờ tệ hơn ngẫu nhiên đơn giản. Một lần lấy mẫu cụ thể có thể lệch hơn: với outcome không
có tín hiệu, độ lệch chuẩn của systematic dao động 1.67 đến 2.84 điểm quanh mức lý thuyết 2.07 điểm. Đây là lý
do §3 dùng công thức ngẫu nhiên đơn giản.

Sau lần chạy đầu tiên trên toàn test, đo R² của metric theo tầng
`(target_relation, rule_index, direction)` để biết mức thu hẹp thực tế.

## 5. Lưu ý khi báo cáo

1. **Chạy mọi hệ thống mình so sánh trên cùng một tập con**, cả work của mình lẫn baseline tự chạy, để có so
   sánh ghép cặp (§3.2). Không trộn kết quả 500 câu với kết quả 1000 câu trong cùng một phép so sánh.
2. **Tách bảng thành hai nhóm.** Một nhóm là các hệ thống chạy trên tập con, kèm CI95 và cỡ n. Nhóm kia là các work
   tham khảo trên toàn test, ghi chú "full test, reported" và đặt sau một đường kẻ ngang. Nói rõ trong chú thích
   rằng hai nhóm khác category và không được so trực tiếp.
3. **Kiểm tra định nghĩa metric của các work tham khảo** trước khi đặt cạnh số của mình. Ví dụ: Hits@Hard tính trên
   đáp án hard hay tất cả đáp án, xử lý câu nhiều đáp án thế nào, có lọc đáp án dễ không. `evaluation.py` là định
   nghĩa của ta. Metric nào không trùng định nghĩa thì ghi chú hoặc bỏ khỏi bảng.
4. **Nếu có dự đoán từng câu của một work tham khảo**, tính lại metric của nó trên chính tập con của ta. Khi đó nó
   thành so sánh ghép cặp.
5. **Không báo cáo breakdown theo relation hoặc rule từ tập con.** Phần lớn tầng chỉ có 0 đến vài câu: 24.5% số
   tầng `(relation, rule, direction)` có dưới 7 câu trong toàn test. Breakdown theo `hops`, `direction` hoặc
   `degree_bin` thì được, vì các nhóm này lớn, nhưng vẫn phải kèm CI.
6. **Nhiễu giữa các lần chạy của LLM chưa được tính** trong các công thức trên. Nếu có ngân sách, chạy lại hệ thống
   chính 2 đến 3 lần trên tập con và báo cáo trung bình ± độ lệch chuẩn giữa các lần chạy, bên cạnh CI lấy mẫu.
7. **Ghi rõ seed và lệnh tạo tập con** để người đọc tái lập được.

## 6. Gợi ý câu chữ cho paper

> Due to the cost of LLM-agent inference, we evaluate on a fixed subset of n = 1000 (resp. 500) questions drawn
> from the Wikidata5M test split (N = 3464) by systematic sampling over questions ordered by target relation, rule,
> query direction and query-entity degree (implicit proportional stratification; seed 42). The subset was fixed
> before any system was evaluated on it, and all tuning used the validation split. The subset matches the full test
> distribution closely (total variation distance 0.020 over target relations and 0.028 over rules for n = 1000).
> All systems we run are evaluated on the same subset, and differences are tested with paired McNemar tests.
> We report 95% confidence intervals using the finite-population-corrected binomial standard error, which is
> conservative under stratified sampling. Results of prior work are reported on the full test set for reference only
> and are not directly comparable.
