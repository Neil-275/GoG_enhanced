# Thống kê trajectory của agent Propose/Collect/Finish

Khảo sát ngày 2026-11-08 trên các file prediction mới nhất. Mục đích: xem agent chạy bao nhiêu iteration trước khi dừng,
gọi Propose (công cụ chính để khai thác đồ thị) bao nhiêu lần và Collect (công cụ thu thập đáp án) bao nhiêu lần.

## 1. Các run được khảo sát

Hai run dưới đây là run đầy đủ mới nhất. Cả hai dùng `gpt-4o-mini`, `--propose_mode prob` (mặc định), `max_steps = 6`
(mặc định) và các cờ `--collect_predict --representative_only --local_ppr`.

| Dataset | File | Số câu | Hits@Any | Hits@Hard | HHR |
|---|---|---|---|---|---|
| fb15k_237 | `results/deprecated/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_20261107_232348.jsonl` | 540 | 0.939 | 0.694 | 0.740 |
| family | `results/deprecated/gpt-4o-mini/family/1_5_3_0.0_test_predictions_20261107_220309.jsonl` | 198 | 0.879 | 0.667 | 0.759 |

Run family `..._20261107_155341.jsonl` (151 câu, không có `--local_ppr`) cho số liệu gần như giống hệt nên không liệt
kê riêng. Cả ba file đều không có câu nào mang `error`.

## 2. Cách đếm

- **Iteration** = `len(records)`. Mỗi record là một cặp Thought/Action, kể cả bước `Finish`.
- **Propose / Collect** = số record có `action` bắt đầu bằng `Propose[` / `Collect[`.
- `generate_call_count` khớp với số action Propose ở mọi câu trong cả ba file, nên có thể dùng trường này để đếm Propose.
- **Hết `max_steps`** = câu có 6 record và record cuối không phải `Finish`.
- **Nhóm kết quả**: trúng hard (`prediction` giao `hard_answer`), trúng đáp án khác nhưng trượt hard, trượt hoàn toàn.

## 3. Số iteration

| | fb15k_237 | family |
|---|---|---|
| Trung bình / trung vị | 3.94 / 3 | 3.58 / 3 |
| Phân bố 3 / 4 / 5 / 6 bước | 306 / 64 / 64 / 106 | 143 / 14 / 22 / 19 |
| Kết thúc bằng `Finish` | 471 (87%) | 184 (93%) |
| Hết `max_steps` | 69, trong đó 47 câu dừng sau một Propose | 14, trong đó 10 câu dừng sau một Propose |

Trajectory phổ biến nhất có đúng ba bước **Propose → Collect → Finish**, chiếm 57% số câu ở fb15k_237 và 72% ở family.

## 4. Số lần Propose và Collect

| | fb15k_237 | family |
|---|---|---|
| Propose trung bình mỗi câu | 1.82 | 1.48 |
| Câu chỉ Propose 1 lần | 316 (59%) | 145 (73%) |
| Câu Propose từ 4 lần trở lên | 54 | 12 |
| Collect trung bình mỗi câu | 1.26 | 1.17 |
| Số Propose trước Collect đầu tiên | 1.10 | 1.03 |
| Câu không Collect lần nào | 15 | 3 |

### Theo kết quả

| fb15k_237 | n | Iteration | Propose | Collect |
|---|---|---|---|---|
| Trúng hard | 375 | 3.93 | 1.71 | 1.33 |
| Trúng đáp án khác, trượt hard | 132 | 3.85 | 1.83 | 1.17 |
| Trượt hoàn toàn | 33 | 4.45 | 3.03 | 0.73 |

| family | n | Iteration | Propose | Collect |
|---|---|---|---|---|
| Trúng hard | 132 | 3.55 | 1.39 | 1.20 |
| Trúng đáp án khác, trượt hard | 42 | 3.57 | 1.48 | 1.19 |
| Trượt hoàn toàn | 24 | 3.79 | 2.00 | 0.96 |

## 5. Hard answer xuất hiện ở bước nào

| | fb15k_237 | family |
|---|---|---|
| Câu có hard answer hiện trong Observation của một Propose | 197 | 55 |
| ... hiện ngay ở Propose đầu tiên | 180 | 52 |
| ... hiện ra nhưng không có trong prediction cuối | 19 | 8 |
| Câu có hard answer được gọi tên trong `Collect[...]` | 154 (142 câu ở bước 2) | 44 (43 câu ở bước 2) |

Đây là cận dưới. Hard answer chỉ được tính khi id của nó xuất hiện dưới dạng chuỗi trong Observation hoặc trong
action. Phần lớn số câu trúng hard (375 câu ở fb15k_237) lấy được đáp án qua fan-out của Collect hoặc qua
`--collect_predict`, nên agent không hề gọi tên hard answer. `--representative_only` cũng chỉ hiển thị một entity
đại diện cho mỗi slot.

## 6. Nhận xét

- **Agent gần như chỉ khai thác 1 hop.** Trung bình agent Propose khoảng một lần rồi Collect. Hard answer, nếu được
  hiển thị, gần như luôn xuất hiện ở Propose đầu tiên và được Collect ở bước 2.
- **Propose nhiều lần đi kèm thất bại, không phải khai thác sâu hơn.** Ở fb15k_237, câu trượt hoàn toàn Propose 3.03
  lần, so với 1.71 lần ở câu trúng hard, và Collect ít hơn. 47 câu fb15k_237 hết 6 bước khi vừa Propose xong, tức là
  hết ngân sách trước khi kịp Collect.
- **Agent bỏ qua hard answer dù đã thấy nó**: 19 câu ở fb15k_237 và 8 câu ở family. Điều này khớp với vấn đề Evidence
  Policy của `prompts_v4`, khiến agent loại các dự đoán GNN đúng. Cần đọc trajectory của các câu này
  (`view_traces.py`) trước khi kết luận.

## 7. Chạy lại

Đọc từng dòng của file `.jsonl` và áp dụng các định nghĩa ở mục 2. Hard answer được khớp theo token: id không được
dính với ký tự chữ, số hay `/` ở hai bên (regex `(?<![\w/])<id>(?![\w/])`), để id `14` không khớp nhầm vào `1445`.
