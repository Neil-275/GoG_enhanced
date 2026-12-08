# Quyết định cho dàn ý paper

Sổ ghi các quyết định đã chốt khi lên dàn ý cho work mới (Propose/Collect/Finish). Paper cũ là bản thảo GoG-SP
(`thesis/ref/GoG_SP.pdf`). Mỗi mục ghi ngày chốt. Chữ "luận văn" trong các mục bên dưới nghĩa là bài paper này.

## Hình thức (chốt 2026-11-18)

Đây là một **paper tạp chí**, dự định nộp **IEEE Transactions on Knowledge and Data Engineering (TKDE)**. Viết bằng
tiếng Anh, theo template IEEE journal. Không phải luận văn tốt nghiệp.

## Điểm yếu của GoG-SP mà luận văn phải trả lời (chốt 2026-11-18)

Thầy hướng dẫn chỉ ra ba điểm yếu chí mạng, và work mới phải khắc phục chính các điểm này:

| Mã | Điểm yếu trong GoG-SP | Bằng chứng trong paper |
|---|---|---|
| W1 | Generate (GNN) hầu như không được gọi, nên đóng góp chính gần như không thể hiện ở cấp pipeline | Kích hoạt khoảng 12% câu ở FB15K-237 (§5.3, §6.1); bỏ Generate chỉ làm Hits@Hard giảm 0.02 đến 0.04 (Bảng 4) |
| W3 | LLM chọn sai relation và hướng truy vấn | Độ chính xác 0.56 trên Family, 0.81 trên FB15K-237 (Bảng 5) |
| W5 | Không mở rộng được lên đồ thị lớn; chưa đánh giá Wikidata5m | §4.1, §6.2 |

W2 (điểm mù với câu nhiều đáp án) và W4 (top-K che mất các entity anh em) là điểm phụ. Work mới vẫn xử lý được, nhưng
luận văn không đặt chúng làm trục chính.

## Cách kể quan hệ giữa paper cũ và work mới (chốt 2026-11-18)

Các điểm yếu trên là những đánh đổi đã biết trước của thiết kế GoG-SP: chúng được lường trước và chấp nhận khi viết
paper. Thầy yêu cầu khắc phục đúng các điểm này, và để làm được, gần như toàn bộ hệ thống phải xây lại. Vì vậy luận
văn trình bày work mới là một **thiết kế lại**, không phải một bản vá tăng dần trên GoG-SP.

## Multi-hop (W6) (chốt 2026-11-18)

Bù cạnh thiếu ở hop sâu hơn vẫn chưa được kiểm chứng. Lý do là giới hạn của benchmark chứ không phải của hệ thống:
BRINK chỉ xóa cạnh ở hop đầu tính từ `e_topic`, và hiện chưa có benchmark nào khác có cạnh bị xóa ở hop sâu hơn. Luận
văn ghi W6 là hạn chế còn tồn tại, kèm lý do này.

## Propose và Predict luôn chạy (chốt 2026-11-18)

- **Định nghĩa Propose:** chọn các slot `(r, d)` vừa được câu hỏi cần đến (bi-encoder), vừa có khả năng bị thiếu ở
  entity đang xét (relation prior). Không viết rằng Propose "phát hiện" chỗ thiếu.
- **Phản biện rủi ro "khớp với BRINK":** dùng ablation prior ba tầng (finetune / pretrain tự giám sát / noprior)
  ở cấp module. Tỷ lệ hard answer nằm trong các entity dự đoán trên test (xem "Đánh giá module Propose xác suất trên
  test"): family .636/.616/.606, fb15k_237 .546/.498/.452; wikidata5m 0.73/0.71/0.66 vẫn là số eval bundle trên
  `smoke_val` (lạc quan, chưa chạy trên `test_subset_500`). Cấp agent trên fb15k (2026-12-03),
  Hits@Hard 0.704 / 0.681 / 0.626, F1 0.734 / 0.679 / 0.680; xem "Ablation relation prior ở cấp agent" (con số "+1.3"
  cũ không dùng). Propose được gọi tại bất kỳ entity nào agent chọn.
- **Lập luận cho Predict luôn chạy:** trục chính gồm (1) chỗ thiếu không quan sát được dưới giả định thế giới mở, nên
  trigger nào cũng chỉ là ước lượng thay thế, và trigger của GoG-SP đã thất bại (kích hoạt 12%, Hits@Hard có điều kiện
  52.3% so với 19.6%); (2) chuyển cửa lọc từ đầu vào (có gọi hay không) sang đầu ra (ngưỡng θ trên `P(e)` đã
  calibrate; kết quả dự đoán đi vào cùng không gian bằng chứng với cạnh observed, không nhãn, theo Q21). Luận điểm hỗ trợ: existence filtering, chi phí GNN thấp. Mô tả cửa lọc theo
  chế độ `prob`; spec §7 ("không lọc theo độ tin cậy") chỉ đúng với chế độ `llm`.
- **Thí nghiệm bổ sung cần làm:**
  1. Ablation tắt Predict (chỉ dùng cạnh observed) trên cả ba dataset. Đây là bằng chứng trực tiếp cho W1. `--ablate`
     hiện không có tác dụng, phải cài lại.
  2. Độ chính xác top-1 của `P(r,d)`, để so cùng điều kiện với con số 0.56 của GoG-SP (W3). "Chọn đúng slot" hiện được
     đo khi chọn 1.3–2.9 slot.
  3. Latency của mỗi lần Propose.

## Quan hệ với GoG-SP trong văn bản luận văn (chốt 2026-11-18)

GoG-SP chỉ là bản thảo gửi thầy, chưa công bố, nên không có ràng buộc trích dẫn hay tự trùng lặp. Luận văn trình bày
work mới như một **work độc lập** và không nhắc tới GoG-SP như một công trình riêng. Các ý tưởng của GoG-SP xuất hiện
dưới dạng phương án thiết kế đã cân nhắc và bị loại, được chứng minh bằng ablation bên trong hệ thống mới:

- W1: bảng ba dòng: tắt Predict, Predict theo trigger, Predict luôn chạy. Biến thể theo trigger (chốt 2026-11-18)
  là một cờ trong `KGEnv`: chỉ Predict khi slot không có cạnh observed nào, mô phỏng breakpoint "relation hoàn toàn
  vắng mặt" của GoG-SP. Cần cài.
- W3: so `--propose_mode llm` với `prob` trong cùng điều kiện. **Hạ xuống ưu tiên thấp 2026-12-03**, xem "So sánh
  Propose `llm` với `prob`: ưu tiên thấp".
- W5: kết quả trên wikidata5m.

### Biến thể No-Predict (chốt 2026-11-26)

Dòng đầu của bảng W1 là **No-Predict**: agent chỉ dựa trên cạnh observed. Không gọi `predict_topk` ở Propose (mỗi
slot chỉ còn cạnh observed, `ranked`/`kept` rỗng) và không bật `--collect_predict` (Collect chỉ replay trên `G_inc`).
Phần còn lại giữ như cấu hình chính. Chạy trên cả ba dataset. Cần cài thành một cờ.

**Bộ chọn slot (chốt 2026-11-27): No-Predict giữ prior `finetune`**, tức giữ nguyên `P(r,d)` của cấu hình chính.
Lý do gốc là nguyên tắc ablation đổi một biến; kiểm tra dưới đây chỉ xác nhận rằng giữ prior không làm baseline yếu đi
một cách không công bằng (trên fb15k còn mạnh hơn `noprior`; trên family `noprior` nhỉnh khoảng 3 điểm recall, không
phải do slot rỗng). Câu chữ trong paper: "No-Predict giữ nguyên bộ chọn slot; bỏ prior không làm baseline mạnh hơn",
kèm tỷ lệ slot rỗng và độ phủ observed. Không làm breakdown Hits@Hard theo nhóm hard reachable/không reachable qua
observed (chốt 2026-11-27).

Kiểm tra 2026-11-26 (Propose đầu tiên tại `q_entity`, không LLM, không GNN; slot chọn khớp 100% với run `20261126`
khi dùng `q_sub` của run). Giả thuyết "prior đẩy vào slot rỗng" bị bác:

| | family ft | family noprior | fb15k ft | fb15k noprior |
|---|---|---|---|---|
| Tỷ lệ slot được chọn mà rỗng | 0.221 | 0.243 | 0.231 | 0.369 |
| Câu có gold trong far-end observed | 0.677 | 0.702 | 0.781 | 0.750 |
| Recall gold TB | 0.387 | 0.419 | 0.695 | 0.653 |

Prior gần như không tự đưa slot rỗng vào C (family 0/118, fb15k 18/303 slot rỗng chỉ đến từ prior). Ngược lại, nó
phạt các hướng/kiểu vô lý mà bi-encoder đưa vào (bi-encoder không phân biệt hướng). Ở family, `noprior` nhỉnh hơn
khoảng 3 điểm recall, nhưng không phải vì slot rỗng.

**Slot của cạnh gold thường vẫn còn cạnh khác tại `q_entity`** (đo 2026-11-27 trên complete − incomplete): 165/198
(0.83, trung vị còn 2 cạnh) ở family, 391/540 (0.72, trung vị còn 10 cạnh) ở fb15k. Chỗ khuyết của BRINK là *thiếu
một phần* trong slot, không phải slot vắng mặt. Vì vậy prior (học để đoán slot của cạnh bị xóa) chủ yếu trỏ vào slot
đang có mặt, và đây là bằng chứng định lượng cho luận điểm trigger thất bại: trigger "relation vắng mặt hoàn toàn"
chỉ có thể bắt được gold ở tối đa 17% (family) / 28% (fb15k) số câu, và biến thể "Predict theo trigger" có cùng trần
này.

**Vai trò của γ (điểm thưởng slot present) khi đã có prior** (đo 2026-11-27, prior finetune, λ = 1, γ ∈ {0,1,2,4},
`T_propose` fit lại trên val; γ = 2 tái hiện đúng calibration đang dùng):
- Chọn slot hard: γ thừa, ở nhóm absent còn có hại. `rd@1` absent family 0.667/0.576/0.424/0.333, fb15k
  0.799/0.765/0.738/0.691 theo γ 0/1/2/4; nhóm present gần như phẳng. Trong Propose thật (khoảng 3 slot, mass 0.95),
  gold slot nằm trong tập chọn gần như không đổi theo γ (chênh 2–13 câu). γ lấy bớt `P(r,d)` của gold slot ở câu absent
  (fb15k 0.706 → 0.589 khi γ 0 → 2).
- Đáp án dễ: γ có ích trên fb15k (non-hard hit 0.931 → 0.967, 14 câu chỉ γ = 2 phủ được, 0 câu ngược lại), gần như
  không đổi trên family.
- Ý nghĩa khi viết: semantic chọn relation (không phân biệt hướng); prior chọn hướng và slot có khả năng bị xóa cạnh,
  là thành phần duy nhất đúng ở nhóm absent; γ phục vụ bằng chứng observed (đáp án dễ), không phục vụ tìm chỗ khuyết.
  Giữ γ = 2 trong cấu hình chính.
- Lệch gold: `calibration.gold_slot` chỉ lấy cạnh drop `q → hard` (outgoing, duy nhất), nên bỏ qua khoảng 18% câu
  family có cạnh drop theo chiều `hard → q`. Ảnh hưởng `T_propose` của mọi file calibration hiện có.

**Hard answer thường vẫn là láng giềng 1-hop của `q_entity` trong `G_inc`** qua một cạnh khác cạnh bị xóa: 70/198
(family, thường là quan hệ nghịch như `son_of` khi `father_of` bị xóa) và 434/540 (fb15k, quan hệ song song như
`places_lived` khi `place_of_birth` bị xóa). Đã kiểm lại trực tiếp trên `knowledge_graph_incomplete.tsv`. Hệ quả:
No-Predict không có Hits@Hard bằng 0 theo thiết kế, và paper không được viết rằng hard answer "chỉ đến được qua cạnh
bị xóa"; đúng là "cạnh gold bị xóa", còn entity có thể đến được qua quan hệ khác.

### Biến thể Predict theo trigger (chốt 2026-11-27)

Dòng giữa của bảng ba dòng. Mục đích: kiểm tra luận điểm "phải gọi GNN ở mọi cặp (quan hệ, hướng) được chọn, vì chỗ
thiếu không quan sát được". Nếu biến thể này giữ được gần hết Hits@Hard của cấu hình chính thì luận điểm sai.

- **Quy tắc:** tại entity `e`, với mỗi cặp `(r, d)` Propose đã chọn, chỉ gọi GNN khi `e` không có cạnh nào của
  `(r, d)` trong `G_inc` (cạnh nối trực tiếp với `e`). Cặp có cạnh thì chỉ trả cạnh observed. Kiểm tra theo cặp, không
  theo quan hệ ở cả hai chiều, vì đây là phiên bản dễ dãi nhất cho trigger.
- **Áp cho cả Collect** (`--collect_predict`): khi replay đường quan hệ, tại mỗi node của mỗi bước chỉ gọi GNN nếu node
  đó không có cạnh `(r, d)`. Nếu không, GNN trong Collect sẽ phục hồi lại các đáp án Propose bỏ và thí nghiệm không còn
  đo quy tắc trigger.
- **Giữ nguyên mọi thứ khác** của cấu hình chính. Bộ chọn slot không phụ thuộc kết quả GNN (`propose_question` chọn
  slot chỉ theo `P(r,d)` và mass), nên hai biến thể chọn cùng các cặp; `P(e)` không chuẩn hóa lại; θ giữ nguyên.
- **Chạy trên cả ba dataset.** Báo cáo kèm số lượt gọi GNN và thời gian (trigger gọi ít hơn), McNemar với run chính.
- **Cờ:** `--predict_mode {always, trigger, off}` trong `GoG.py`, mặc định `always`. `off` là No-Predict (không gọi GNN
  ở Propose, không `--collect_predict`). Một cờ thay cho hai cờ boolean để tránh tổ hợp vô nghĩa; `--ablate` để nguyên.
  Chỉ áp cho `--propose_mode prob`.
- **Ước lượng offline** (2026-11-27, trajectory hai run chính `20261126`, không chạy lại agent): cặp được chọn mà rỗng,
  tức lần trigger còn gọi GNN, chiếm 158/813 = 19% (family) và 413/2376 = 17% (fb15k). Trong các đáp án cứng do GNN tìm
  ra ở run chính, trigger chỉ giữ 15/126 (family) và 121/301 (fb15k); phần còn lại nằm ở cặp vẫn còn cạnh khác. Nếu
  agent đi y như cũ, Hits@Hard còn 0.13 / 0.37 (so với 0.687 / 0.704). Đây là mức sàn: agent có thể đổi đường và tìm lại
  một phần.
- **Phạm vi khi viết:** "a structural trigger that predicts only where the slot is empty", không viết "any trigger".
  Ghi hai giới hạn: hai lần chạy rẽ nhánh sau lượt Propose đầu (một lần chạy mỗi cấu hình, nên dùng McNemar), và
  `max_steps`, prompt, θ được chọn cho cấu hình chính. Lập luận cho các trigger khác: trigger chỉ nhìn `G_inc` không
  phân biệt được slot đủ và slot thiếu một phần; trigger theo xác suất thiếu chính là relation prior, vốn đã nằm trong
  bộ chọn slot.

### Kết quả bảng ba dòng: không Predict / theo trigger / luôn chạy (chạy 2026-11-29)

Code commit `16a113f`, cấu hình chính (`--representative_only --local_ppr`, gpt-4o-mini), không câu nào lỗi. Mốc
"luôn chạy" là run chính `20261126`. File: `results/gpt-4o-mini/<dataset>/1_5_3_0.0_test_predictions_<ts>.jsonl`.

| Dataset | Biến thể | ts | Hits@Any | Hits@Hard | F1 | GNN/câu | GNN s/câu | Wall s/câu |
|---|---|---|---|---|---|---|---|---|
| family | không Predict | `20261129_193357` | 0.646 | 0.056 | 0.405 | 0 | 0 | 7.49 |
| family | theo trigger | `20261129_190752` | 0.778 | 0.167 | 0.472 | 0.75 | 0.02 | 7.80 |
| family | luôn chạy | `20261126_104036` | 0.864 | 0.687 | 0.558 | 4.14 | 0.12 | 6.85 |
| fb15k_237 | không Predict | `20261129_211800` | 0.739 | 0.281 | 0.553 | 0 | 0 | 8.76 |
| fb15k_237 | theo trigger | `20261129_195857` | 0.933 | 0.493 | 0.733 | 1.27 | 0.21 | 8.72 |
| fb15k_237 | luôn chạy | `20261126_110356` | 0.928 | 0.704 | 0.734 | 13.89 | 2.57 | 9.49 |

McNemar exact ghép cặp theo id, so với luôn chạy (số câu chỉ luôn-chạy đúng / chỉ biến thể đúng):

| Dataset | Biến thể | Hits@Any | Hits@Hard |
|---|---|---|---|
| family | theo trigger | 22 / 5, p = 1.5e-3 | 110 / 7, p = 6.4e-25 |
| family | không Predict | 44 / 1, p = 2.6e-12 | 127 / 2, p = 2.5e-35 |
| fb15k_237 | theo trigger | 10 / 13, p = 0.68 | 143 / 29, p = 2.6e-19 |
| fb15k_237 | không Predict | 113 / 11, p = 1.8e-22 | 250 / 22, p = 3.9e-50 |

Đọc kết quả:
- Luận điểm "phải gọi GNN ở mọi cặp được chọn" đứng vững trên trục tìm đáp án cứng: trigger mất phần lớn Hits@Hard ở
  cả hai dataset, có ý nghĩa rất mạnh. Family: trigger gần mức không Predict (0.167 so với 0.056), sát mức sàn offline
  0.13. Fb15k: trigger giữ được nhiều hơn (0.493, trên mức sàn 0.37), vì agent tìm lại qua quan hệ khác.
- Fb15k: trigger không làm hại Hits@Any và F1 (p = 0.68), với số lượt GNN ít hơn khoảng 11 lần. Khi viết, đặt luận
  điểm vào Hits@Hard, không vào F1; bảng phải có cột lượt GNN để thể hiện đánh đổi.
- Không Predict tụt cả Hits@Any trên fb15k (0.928 → 0.739), nên GNN còn đóng góp cho đáp án nói chung. Hits@Hard của
  không Predict khác 0 (0.056 / 0.281) vì hard answer có thể đến qua quan hệ khác, đúng như dự đoán.
- Chi phí: bỏ hẳn GNN chỉ giảm wall time khoảng 8% trên fb15k (9.49 → 8.76 s/câu); trên family trigger và không
  Predict còn chậm hơn luôn chạy. LLM chiếm phần lớn thời gian, nên viết "chi phí GNN nhỏ so với LLM".
- Script: `scratchpad/mcnemar_predict.py` của session 2026-11-29 (dùng `load_predictions`/`evaluate` của
  `evaluation.py` trên các file `.json` đã postprocess).

**Wikidata5m `test_subset_500`** (vast.ai 2026-12-03, RTX 3060 6 GB, 62 GiB RAM; code commit `e88d07c`, chưa có sửa
`THETA` của 2026-12-03, giống các run family/fb15k ở trên). Cờ chung `--propose_mode prob --representative_only`
(`local_ppr` bật mặc định cho wd5m). Run chính được chạy lại cùng đợt để có `cost`; khớp run cũ `20261117` (0.820 /
0.736 / 0.726; McNemar 3/2 và 3/3 câu, p = 1). Log và số đo `time -v`: `results/wd5m_vast_logs_20261203/`.

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | GNN/câu | GNN s/câu | Wall s/câu | RAM đỉnh | Thời gian run |
|---|---|---|---|---|---|---|---|---|---|
| không Predict | `20261203_075153` | 0.378 | 0.082 | 0.306 | 0 | 0 | 6.27 | 48.1 GB | 64 phút |
| theo trigger | `20261203_085602` | 0.788 | 0.500 | 0.695 | 0.90 | 0.04 | 5.31 | 48.1 GB | 56 phút |
| tắt `--collect_predict` | `20261203_095207` | 0.792 | 0.554 | 0.699 | 1.55 | 0.09 | 5.47 | 48.1 GB | 57 phút |
| luôn chạy (chạy lại) | `20261203_065730` | 0.822 | 0.736 | 0.730 | 2.80 | 0.18 | 5.10 | 48.2 GB | 54 phút |

Thời gian run gồm khoảng 7 phút load đồ thị (hai đồ thị NetworkX, 4.59M node, 20.5M cạnh). McNemar exact so với luôn
chạy (chỉ luôn-chạy đúng / chỉ biến thể đúng): không Predict Any 224/2 (p = 5e-64), Hard 328/1 (p = 6e-97); trigger Any
20/3 (p = 5e-4), Hard 121/3 (p = 3e-32); tắt `--collect_predict` Any 17/2 (p = 7e-4), Hard 94/3 (p = 2e-24).

Đọc kết quả wd5m:
- Cùng chiều với family và fb15k: Hits@Hard không Predict < trigger < luôn chạy, đều có ý nghĩa rất mạnh. Khác fb15k,
  trigger trên wd5m làm tụt cả Hits@Any (20/3 câu).
- Không Predict sụp cả Hits@Any (0.822 → 0.378) vì 268/500 câu trả lời rỗng hoặc "unknown": ở lượt Propose đầu tại
  `q_entity`, mọi slot được chọn đều không có cạnh observed ở 280/500 câu (đo trên `prob_propose.slots`). Trên wd5m,
  slot cần thiết thường rỗng hẳn; trên family/fb15k nó thường còn cạnh khác. Vì vậy trigger trên wd5m giữ được nhiều
  hơn (0.500), nhưng vẫn mất 121 câu hard.
- Tắt GNN ở Collect: Hits@Hard 0.736 → 0.554, tức GNN trong Collect phục hồi thêm khoảng 18 điểm đáp án cứng.
- Chi phí: GNN chỉ 0.18 s/câu trên đồ thị 20.5M cạnh (local push); bỏ GNN không làm run nhanh hơn (không Predict còn
  chậm nhất vì agent đi thêm bước). RAM đỉnh khoảng 48 GB không phụ thuộc biến thể, do hai đồ thị NetworkX chiếm phần lớn.

### So sánh Propose `llm` với `prob`: ưu tiên thấp (chốt 2026-12-03)

Thí nghiệm này kiểm tra luận điểm "chọn cặp (quan hệ, hướng) bằng `P(r,d)` đã calibrate tốt hơn để LLM tự chọn". Nó
không bị bỏ hẳn, nhưng xếp cuối danh sách và chỉ làm khi reviewer yêu cầu. Lý do:
- Cách chọn của chế độ `llm` (LLM chọn quan hệ, rồi một prompt riêng chọn hướng) là thiết kế tự làm của bản cũ, chưa
  có paper nào công bố. Thắng một baseline tự dựng thì reviewer có thể xem là đánh hình nộm, nên không chứng minh được
  nhiều. Paper cũng không nhắc bản cũ như một công trình riêng.
- Việc LLM chọn quan hệ đã được kiểm tra ở cấp hệ thống qua các baseline đã công bố trong bảng chính: ToG, PoG, GoG đều
  cho LLM chọn hoặc cắt tỉa quan hệ. Giới hạn: bảng chính không tách được phần chênh lệch do chọn quan hệ, vì các
  baseline đó còn không có GNN.
- Muốn chạy thì phải sửa code trước (xem bên dưới), và tốn khoảng 30 phút (family) cộng 2 giờ (fb15k) chạy agent.

**Hệ quả khi viết đóng góp 2 (Propose xác suất):** không viết "chọn slot chính xác hơn LLM". Viết bằng số tuyệt đối của
đánh giá module (`eval_prob_propose`: `rd@1`, tỷ lệ gold slot nằm trong tập slot được chọn, tỷ lệ hard answer nằm trong
các entity dự đoán) cùng ablation prior ba tầng. Lợi thế so với LLM chỉ nêu ở dạng tính chất thiết kế: không gọi LLM,
tất định, xác suất đã calibrate nên đặt được ngưỡng θ ở đầu ra.

**Nếu reviewer hỏi "sao không để LLM chọn":** phương án rẻ là so `rd@1` ở cấp module với prompt cắt tỉa quan hệ kiểu ToG
(đã công bố, không bị coi là tự chế), chạy vài phút, không cần GPU cho phần LLM.

**Hai lỗi của nhánh `llm`** (chứng minh 2026-12-03 bằng stub trên CPU, không LLM/GNN):
1. `KGEnv.propose_action` có hai dòng `return` test đang chạy: dòng `return (self.propose(q_sub, e_current))` (đã biết)
   và dòng `return candidates ## Uncomment this line for testing type-checking` nằm trong vòng lặp quan hệ. Chỉ comment
   dòng đầu thì hàm trả về list entity dự đoán của quan hệ đầu tiên, không có Observation, không ghi
   `selected_relations`. Dòng `return type_check_candidates` ngay trên cũng là test, chạy khi bật `--type_check`.
   Không sửa, vì nhánh `llm` được giữ làm khung ablation; ai chạy nhánh này phải bỏ cả hai.
2. θ của Collect replay lấy từ `ProbabilisticPropose.theta`, mà hằng số `THETA` là 1 và chỉ `propose_question` (chế độ
   `prob`) hạ nó xuống 0.1. Ở chế độ `llm`, `--collect_predict` vì vậy bị tắt gần hết suốt run (replay với ngưỡng 1 không
   giữ được entity dự đoán nào). **Đã sửa 2026-12-03: `THETA = 0.1`** trong `GoG/prob_propose.py`. Các run `prob` đã có
   không bị ảnh hưởng: `KGEnv` dùng chung cho mọi câu, và câu đầu tiên của cả năm run (hai run chính, hai run trigger,
   wikidata5m `20261117`) đều Propose trước khi Collect, nên θ đã là 0.1 trước lần replay đầu tiên.

### Ablation relation prior ở cấp agent (chốt 2026-12-03)

Luận điểm: relation prior (khả năng slot bị thiếu cạnh) đóng góp cho agent chạy trọn vòng, không chỉ ở cấp module. Thí
nghiệm cũng trả lời phản biện "prior khớp với cách BRINK xóa cạnh": nếu `noprior` gần bằng cấu hình chính thì hệ thống
không phụ thuộc prior học từ BRINK; nếu thấp hơn rõ thì prior có đóng góp, và so `pretrain` (tự giám sát, không dùng
nhãn BRINK) với `finetune` cho biết phần đóng góp đó có đến từ nhãn BRINK không.

**Số cũ không dùng được** (kiểm tra 2026-12-03): "+1.3 điểm" là Hits@Hard 0.691 / 0.678 của
`results/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_{finetune,pretrain}.jsonl` (chạy 2026-10-14 và 2026-10-25),
tức trước khi train lại prior (2026-10-27) và trước calibration `_localpush` (2026-11-09); record không lưu lệnh chạy.
McNemar Hits@Hard 41/34, p = 0.49. Trên family hai run tương ứng cho pretrain 0.697 > finetune 0.672 (p = 0.33).
Độ dao động giữa hai lần chạy cùng prior finetune (run chính `20261126_110356` so với run finetune cũ) là 36/29 câu
lệch ở Hits@Hard, nên chênh lệch dưới khoảng 3 điểm Hits@Hard khó đạt p < 0.05. Đây là ước lượng thô: hai run này khác
cả code và calibration, không phải nhiễu thuần giữa hai lần chạy cùng cấu hình (chưa đo). Kết luận dựa vào McNemar.

**Số cấp module dùng được:** eval bundle `results/eval_bundle/NOTE_20261109_022826.md` dùng weight hiện tại
(`relation_inference/model/*.pt` ngày 2026-10-27) và calibration `_localpush`; số ở mục "Propose và Predict luôn chạy".

**Quyết định:**
- Chạy `--prior_variant noprior` ở cấp agent trên fb15k_237, cấu hình chính giữ nguyên (`--collect_predict
  --representative_only --local_ppr`). Bắt đầu 2026-12-03 14:52, file `1_5_3_0.0_test_predictions_20261203_145217.jsonl`.
  Code: commit `e88d07c` cộng thay đổi chưa commit của `GoG/prob_propose.py` (`THETA = 0.1`, bỏ hai dòng gán cứng
  theta/mass); với Propose `prob` giá trị θ = 0.1 và mass = 0.95 giống run chính. Chạy bằng `python -m GoG.GoG`
  (gọi `GoG/GoG.py` theo đường dẫn từ shell báo lỗi import).
- Thêm run `--prior_variant pretrain` ở cấp agent trên fb15k_237 bằng weight hiện tại vào danh sách việc cần làm.
- Bỏ ô "không Predict + noprior": phép kiểm tra slot 2026-11-26 đã trả lời.
- Wikidata5m: ban đầu chỉ báo prior ba tầng ở cấp module. **Đổi 2026-12-04:** chạy `noprior` và `pretrain` ở cấp agent
  trên `test_subset_500` (vast.ai, `scripts/prior_ablation/run_wd5m_prior_vast.sh`, code `df19b50`), để có điểm dữ
  liệu thứ ba cho câu "prior có lợi trên KG nhiều quan hệ".

**Kết quả `noprior` trên fb15k_237 (chạy 2026-12-03, 69 phút, không câu nào lỗi):**

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | Propose/câu | Slot/Propose | Tỷ lệ slot rỗng | Wall s/câu | Token vào |
|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261126_110356` | 0.928 | 0.704 | 0.734 | 1.76 | 2.51 | 0.191 | 9.49 | 4.72M |
| noprior | `20261203_145217` | 0.878 | 0.626 | 0.680 | 1.66 | 2.78 | 0.378 | 7.67 | 4.42M |

McNemar exact so với run chính (chỉ run chính đúng / chỉ `noprior` đúng): Hits@Any 43 / 16, p = 5.8e-4; Hits@Hard
66 / 24, p = 1.1e-5.

Đọc kết quả:
- Prior đóng góp ở cấp agent, có ý nghĩa: Hits@Hard giảm 7.8 điểm, Hits@Any giảm 5 điểm. Mức giảm Hits@Hard gần bằng mức
  giảm ở cấp module (tỷ lệ hard trong entity dự đoán 0.573 → 0.502, 7.1 điểm), nên agent không bù được phần prior mất.
- Cơ chế (giải thích theo tương quan, chưa tách nhân quả): bi-encoder không phân biệt hướng, nên khi bỏ prior, `P(r,d)`
  chia đều cho hai hướng của cùng quan hệ (ví dụ câu 0: 0.499 / 0.499). Ở lượt Propose đầu, tỷ lệ câu chọn cả hai hướng
  của một quan hệ là 0.757 so với 0.428; slot rỗng tăng gấp đôi; tỷ lệ câu có hard answer nằm trong pool ứng viên của
  lượt Propose đầu giảm từ 0.794 xuống 0.685. "Pool" = cạnh observed cộng top-`k_predict` GNN của các slot được chọn,
  trước θ và trước khi rút đại diện (agent chỉ thấy một đại diện mỗi slot), nên đây không phải tỷ lệ agent "thấy" hard
  answer.
- Hệ quả: lời phản biện "prior khớp với BRINK" giờ cần trả lời ở cấp agent, nên việc 1b (`pretrain` cấp agent) trở thành
  cần thiết, không còn là tùy chọn.
- Ghi chú cho việc efficiency: trung vị lượt GNN mỗi câu là 3 ở cả hai run. Trung bình 13.89 của run chính bị kéo bởi
  vài câu Collect replay nhiều hop (một câu 2786 lượt; năm câu lớn nhất chiếm khoảng 4.6k trên 7.5k lượt), nên bảng chi
  phí phải báo cả trung vị và tách Propose/Collect. Lượt GNN đếm số lần cache `predict_cache` (dùng chung giữa các câu)
  không trúng, nên phụ thuộc thứ tự câu.
- Script: `scratchpad/noprior_analysis.py` và `scratchpad/mcnemar_prior.py` của session 2026-12-03.

**Kết quả ba tầng trên fb15k_237** (thêm `pretrain` chạy 2026-12-03 21:36, 95 phút, không câu nào lỗi, cùng code và lệnh
với `noprior`, chỉ đổi `--prior_variant pretrain`):

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | Precision | Recall | Propose/câu | Slot/Propose | Slot rỗng | Hard trong pool Propose đầu | \|R_t\| TB | Wall s/câu | Token vào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261126_110356` | 0.928 | 0.704 | 0.734 | 0.705 | 0.867 | 1.76 | 2.51 | 0.191 | 0.794 | 42.3 | 9.49 | 4.72M |
| pretrain | `20261203_213632` | 0.906 | 0.681 | 0.679 | 0.650 | 0.831 | 1.96 | 2.74 | 0.202 | 0.767 | 50.0 | 10.60 | 4.97M |
| noprior | `20261203_145217` | 0.878 | 0.626 | 0.680 | 0.661 | 0.785 | 1.66 | 2.78 | 0.378 | 0.685 | 36.1 | 7.67 | 4.42M |

Kiểm định ghép cặp (McNemar exact cho Hits; F1: chênh trung bình, CI95 bootstrap 5000 lần, Wilcoxon):

| Cặp | Hits@Any | Hits@Hard | F1 |
|---|---|---|---|
| finetune vs pretrain | 26 / 14, p = 0.081 | 38 / 26, p = 0.17 | +0.055 [0.028, 0.082], p = 8.5e-5 |
| pretrain vs noprior | 39 / 24, p = 0.077 | 61 / 31, p = 2.3e-3 | −0.001 [−0.030, 0.028], p = 0.72 |
| finetune vs noprior | 43 / 16, p = 5.8e-4 | 66 / 24, p = 1.1e-5 | +0.054 [0.023, 0.084], p = 4.9e-3 |

Đọc kết quả:
- **Tìm đáp án cứng chủ yếu nhờ phần cấu trúc của prior.** `pretrain` (tự giám sát trên chính đồ thị, không dùng nhãn
  cạnh bị xóa của BRINK) lấy lại 5.5 trong 7.8 điểm Hits@Hard mà `noprior` mất, có ý nghĩa (p = 2.3e-3). Phần còn lại,
  finetune hơn pretrain 2.3 điểm, không có ý nghĩa (p = 0.17; CI95 −0.7 đến +5.2 điểm,
  xem "Ý nghĩa thống kê" bên dưới). Câu chữ: "most of the prior's gain in hard-answer recovery is obtained without benchmark labels"; không viết
  "finetune bằng pretrain".
- **Finetune giúp ở độ chính xác của tập đáp án.** F1 của pretrain bằng noprior (0.679 / 0.680) và thấp hơn finetune 5.5
  điểm, có ý nghĩa. Pretrain gọi Propose nhiều hơn (1.96 so với 1.76), chọn nhiều slot hơn và gom nhiều entity hơn (50
  so với 42), nên precision giảm (0.650 so với 0.705). Đây là phần đóng góp gắn với nhãn kiểu BRINK, phải nêu thẳng
  trong mục phản biện "khớp với BRINK".
- Pretrain chọn hướng gần như finetune (chọn cả hai hướng 0.472 so với 0.428, slot rỗng 0.202 so với 0.191), khác hẳn
  noprior (0.757, 0.378): chọn đúng hướng là thứ prior học được từ cấu trúc.
- Chi phí: pretrain đắt nhất (10.6 s/câu, 4.97M token) vì nhiều lượt Propose hơn; trung vị lượt GNN vẫn là 3 ở cả ba.
- Script: `scripts/prior_ablation/prior3_fb15k.py` (F1 test: `prior3_stats.py`).

**Kết quả ba tầng trên family** (người dùng yêu cầu 2026-12-04; `noprior` và `pretrain` chạy nối tiếp 2026-12-04, mỗi
run khoảng 22 phút, không câu nào lỗi, cùng code và lệnh như fb15k với `--dataset brink_dataset/family/test.tsv`).
Hits@Any, Hits@Hard, F1 tính bằng `evaluation.py` trên gold có sẵn của `test.tsv`, như mọi run khác. Hai cột "gold mở
rộng" là kiểm tra phụ, tính ngoài `evaluation.py`, không dùng làm số chính: gold mở rộng = gold có sẵn ∪ mọi entity của
slot ở `q_entity` trong `knowledge_graph_complete.tsv` (slot lấy từ kết luận của `grounding`). Gold có sẵn và slot đó
lệch nhau theo cả hai chiều (kiểm tra 2026-12-04): 43/198 câu slot có entity ngoài gold, 53/198 câu gold có entity ngoài
slot, 144/198 trùng khớp; ví dụ câu 130 "Who is 84's nephew?" có gold `102, 25, 39, 79, 83, 85, 86` còn slot
`nephew_of 84` là `102, 103, 461, 50, 80, 81`. Vì vậy cột này chỉ là cách chấm dễ dãi hơn, không phải "gold đúng".
Cả 53 câu lệch kiểu "gold có entity ngoài slot" đều nằm trong 56 câu mà `q_entity` là đuôi của kết luận `grounding`
(câu hỏi theo chiều nghịch); 142 câu `q_entity` là đầu đều khớp. Gold của 53 câu này không bằng slot ở chiều nào (kể cả
hợp hai chiều); nguồn gốc chưa rõ, chưa điều tra. Hard answer luôn nằm trong slot đúng chiều (56/56), nên Hits@Hard không
bị ảnh hưởng; Hits@Any, precision, F1 của 56 câu này đo trên gold khó giải thích.

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | F1 (gold mở rộng) | Precision (gold mở rộng) | Propose/câu | Slot/Propose | Slot rỗng | Chọn cả hai hướng | Hard trong pool Propose đầu | Wall s/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261126_104036` | 0.864 | 0.687 | 0.558 | 0.607 | 0.604 | 1.48 | 2.77 | 0.213 | 0.889 | 0.672 | 6.85 |
| pretrain | `20261204_082910` | 0.884 | 0.682 | 0.546 | 0.595 | 0.585 | 1.59 | 2.88 | 0.219 | 0.884 | 0.601 | 6.42 |
| noprior | `20261204_080649` | 0.848 | 0.697 | 0.551 | 0.593 | 0.581 | 1.58 | 2.93 | 0.289 | 0.990 | 0.657 | 6.64 |

Kiểm định ghép cặp: không cặp nào khác nhau có ý nghĩa. Hits@Hard finetune/pretrain 14/13 (p = 1), pretrain/noprior
17/20 (p = 0.74), finetune/noprior 17/19 (p = 0.87); Hits@Any mọi cặp p ≥ 0.30; F1 và F1 gold mở rộng mọi cặp chênh
≤ 0.014, CI95 chứa 0, p ≥ 0.58.

Đọc kết quả:
- **Trên family, prior không đóng góp ở cấp agent.** Ba tầng ngang nhau trên mọi chỉ số, kể cả theo gold mở rộng. Khớp
  với các phép đo trước: cấp module chênh nhỏ (tỷ lệ hard trong entity dự đoán 0.626 / 0.609 / 0.575) và phép kiểm tra
  slot 2026-11-26 (`noprior` nhỉnh 3 điểm recall). Agent bù được khoảng chênh 5 điểm ở cấp module.
- **Lý do có thể: không gian slot nhỏ.** Family có 12 quan hệ (24 slot), Propose chọn khoảng 2.8 slot, và ngay cả với
  prior finetune, 89% lượt Propose đầu đã chọn cả hai hướng của một quan hệ; prior không còn chỗ để lọc. Fb15k có 237
  quan hệ, prior lọc hướng mạnh (0.43 so với 0.76) và đóng góp 7.8 điểm Hits@Hard. Đây là giải thích, chưa kiểm chứng
  riêng.
- **Câu chữ cho paper:** "the prior's benefit grows with the size of the relation space": không có trên family, lớn trên
  fb15k. Wikidata5m (822 quan hệ) chỉ có bằng chứng cấp module (chọn đúng slot 0.996 / 0.979 / 0.816), nên phải ghi rõ
  là cấp module. Phản biện "khớp với BRINK" trên family: finetune không hơn pretrain hay noprior, không có dấu hiệu khớp.
- Script: `scripts/prior_ablation/prior3_family.py`.

**Ý nghĩa thống kê của ablation prior (kiểm tra 2026-12-04).** Chênh lệch (điểm) với CI95 bootstrap ghép cặp 10000 lần;
p của McNemar exact (Hits) hoặc Wilcoxon (F1), hiệu chỉnh Holm trên 9 phép kiểm định mỗi dataset:

| Cặp | fb15k Hits@Any | fb15k Hits@Hard | fb15k F1 | family Hits@Hard | family F1 |
|---|---|---|---|---|---|
| finetune − pretrain | +2.2 [0.0, 4.4], Holm 0.31 | +2.2 [−0.7, 5.2], Holm 0.34 | **+5.5 [2.8, 8.2], Holm 7e-4** | +0.5 [−4.5, 5.6] | +1.2 [−1.6, 4.0] |
| pretrain − noprior | +2.8 [0.0, 5.6], Holm 0.31 | **+5.6 [2.0, 9.1], Holm 0.014** | −0.1 [−3.1, 2.8] | −1.5 [−7.6, 4.5] | −0.4 [−3.5, 2.7] |
| finetune − noprior | **+5.0 [2.2, 7.8], Holm 4e-3** | **+7.8 [4.4, 11.1], Holm 1e-4** | **+5.4 [2.3, 8.4], Holm 0.025** | −1.0 [−7.1, 5.1] | +0.8 [−2.1, 3.6] |

Family: mọi Holm p = 1. In đậm là các chênh còn ý nghĩa sau Holm.
- Fb15k: không phải nhiễu, đứng vững sau Holm, là finetune và pretrain hơn noprior ở Hits@Hard, và finetune hơn hai biến
  thể kia ở F1. Finetune hơn pretrain ở Hits@Hard (+2.2) chưa phân biệt được với nhiễu; CI cho phép từ −0.7 đến +5.2
  điểm, nên không được viết là "bằng nhau".
- Family: không phân biệt được với nhiễu, nhưng CI Hits@Hard rộng khoảng ±6 điểm (198 câu). Viết "không thấy khác biệt;
  loại được chênh lệch lớn hơn khoảng 6–7 điểm", không viết "prior vô dụng trên family".
- Giới hạn: mỗi cấu hình một run. McNemar vẫn hợp lệ với tính ngẫu nhiên của LLM giữa các lần chạy, vì nếu hai cấu hình
  thực chất như nhau thì số câu lệch hai phía đối xứng. Đơn vị lấy mẫu là câu hỏi, nên kết luận áp cho tập test này.
- Script: `scripts/prior_ablation/prior3_stats.py` (thêm wikidata5m vào `RUNS` khi có run).

**Kết quả ba tầng trên wikidata5m `test_subset_500`** (vast.ai 2026-12-04, RTX 3060 12 GB, 251 GB RAM; code `df19b50`
upload bằng `git archive`; `scripts/prior_ablation/run_wd5m_prior_vast.sh`; cờ như run chính `20261203_065730`, chỉ thêm
`--prior_variant`; không câu nào lỗi). Log và số đo `time -v`: `results/wd5m_vast_logs_20261204/`. Load đồ thị trên máy
này mất 14 phút (máy 2026-12-03: 7 phút); RAM đỉnh 47.9 GB.

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | Precision | Propose/câu | Slot/Propose | Slot rỗng | Chọn cả hai hướng | Hard trong pool Propose đầu | Wall s/câu TB / trung vị | Thời gian run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261203_065730` | 0.822 | 0.736 | 0.730 | 0.735 | 1.13 | 1.42 | 0.581 | 0.198 | 0.744 | 5.10 / 4.61 | 54 phút |
| pretrain | `20261204_045417` | 0.812 | 0.738 | 0.700 | 0.691 | 1.19 | 1.94 | 0.554 | 0.474 | 0.754 | 53.6 / 5.15 | 7 giờ 48 phút |
| noprior | `20261204_031405` | 0.744 | 0.652 | 0.607 | 0.604 | 1.18 | 2.61 | 0.693 | 0.998 | 0.700 | 9.15 / 5.15 | 1 giờ 40 phút |

Kiểm định ghép cặp (chênh lệch điểm, CI95 bootstrap 10000 lần theo `scripts/prior_ablation/prior3_stats.py`, McNemar exact cho Hits / Wilcoxon cho F1, Holm trên 9
phép): finetune − pretrain: Hits@Any +1.0 [−0.6, 2.6] (10/5, Holm 0.6), Hits@Hard −0.2 [−2.2, 1.6] (11/12, Holm 1),
**F1 +3.0 [1.6, 4.6], Holm 1.3e-5**. pretrain − noprior: **Hits@Any +6.8 [4.4, 9.4]** (39/5), **Hits@Hard +8.6
[5.8, 11.4]** (49/6), **F1 +9.3 [6.9, 11.8]**, mọi Holm ≤ 6e-7. finetune − noprior: **Hits@Any +7.8 [5.2, 10.6]**
(43/4), **Hits@Hard +8.4 [5.6, 11.4]** (50/8), **F1 +12.3 [9.7, 14.9]**, mọi Holm ≤ 8e-8.

Đọc kết quả:
- **Cùng mẫu với fb15k, rõ hơn.** Bỏ prior mất 8.4 điểm Hits@Hard và 7.8 điểm Hits@Any; pretrain (không nhãn BRINK)
  lấy lại toàn bộ phần Hits@Hard (−0.2, CI −2.2 đến +1.6 điểm). Đây là bằng chứng mạnh nhất cho phản biện "khớp với BRINK":
  trên KG lớn nhất, nhãn kiểu BRINK không thêm gì cho việc tìm đáp án cứng. Finetune vẫn hơn ở F1 (+3.0), như fb15k.
- Cơ chế chọn hướng (tương quan): không prior thì 99.8% lượt Propose đầu chọn cả hai hướng của một quan hệ; pretrain
  0.474; finetune 0.198.
- **Chi phí tệ nhất của Collect fan-out.** Hai câu của run pretrain tốn hàng giờ: "What is the legislative body of
  Q142?" (11 761 s, 59 196 lượt GNN, gom 35 013 entity) và "What is the currency of Q36?" (10 998 s, 60 883 lượt GNN,
  gom 5 525 entity). Cả hai đều do agent đi vào slot `country` chiều vào của một quốc gia (khoảng 60 nghìn cạnh) rồi
  Collect một entity ở cuối đường; fan-out replay cả frontier và `--collect_predict` gọi GNN ở từng node. Hai run kia
  không đi vào slot này ở hai câu đó. Hai câu được tính trúng Hits@Any và Hits@Hard (F1 gần 0) trong khi finetune trượt
  cả hai, nên Hits@Hard của pretrain được cộng 0.4 điểm nhờ gom ồ ạt. Trung vị thời gian vẫn 5.15 s/câu. Cần ghi trong
  phần efficiency/hạn chế, và cân nhắc giới hạn kích thước frontier khi Collect (thay đổi thiết kế, phải hỏi người dùng).
- Câu chữ cho paper, cập nhật: "Removing the relation prior lowers Hits@Hard by 7.8 (FB15k-237) and 8.4 points
  (Wikidata5M); a self-supervised prior trained without benchmark labels recovers 5.6 and the full 8.6 points,
  respectively. On Family (12 relations) the three variants are indistinguishable." Điều kiện có ích vẫn viết ở dạng mô
  tả (KG thật, nhiều quan hệ), không nhân quả.

## Baseline (chốt 2026-11-18)

Số của StructGPT, ToG, PoG, GR-Agent và GoG trong bản thảo là kết quả thật do tác giả tự đo trên family và fb15k_237.
Luận văn dùng lại chúng làm kết quả tự đo, không trích dẫn bản thảo.

## Cấu hình chính (chốt 2026-11-18)

`--collect_predict --representative_only --local_ppr --propose_mode prob`, gpt-4o-mini, dùng chung cho cả ba dataset.
Wikidata5m bật `local_ppr` mặc định trong `gnn_config.py`.

| Dataset | Run chính | Hits@Any | Hits@Hard | F1 |
|---|---|---|---|---|
| family | `results/gpt-4o-mini/family/1_5_3_0.0_test_predictions_20261126_104036.jsonl` (chạy lại 2026-11-26; bản cũ `20261107_220309`: 0.879 / 0.667 / 0.565) | 0.864 | 0.687 | 0.558 |
| fb15k_237 | `results/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_20261126_110356.jsonl` (chạy lại 2026-11-26; bản cũ `20261107_232348`: 0.939 / 0.694 / 0.718) | 0.928 | 0.704 | 0.734 |
| wikidata5m (`test_subset_500`) | `results/gpt-4o-mini/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_065730.jsonl` (chạy lại 2026-12-03 trên vast.ai để có `cost`; bản cũ `20261117_094402`: 0.82 / 0.736 / 0.726, McNemar p = 1) | 0.822 | 0.736 | 0.730 |

Ablation đã có: tắt `--collect_predict` (run 20261109) trên family (Hits@Hard 0.268, F1 0.478) và fb15k_237
(Hits@Hard 0.515, Hits@Any 0.906, F1 0.715); wikidata5m `20261203_095207` (Hits@Hard 0.554, Hits@Any 0.792, F1 0.699).

### Chạy lại run chính với calibration mới (chốt 2026-11-26)

Run chính của family (`20261107_220309`) và fb15k_237 (`20261107_232348`) chạy trước commit `1a23fae` (2026-11-08),
tức trước khi có calibration guard và các file `calibration_results_*_localpush.pkl` (fit 2026-11-09 10:50). Log không
ghi file calibration đã dùng, nhưng nhiều khả năng đó là bản fit cũ theo sampler `matrix`. Các run ablation
`20261109_*` đã dùng `_localpush`, nên cặp so sánh 1107/1109 lệch nhau ở cả calibration. Vì vậy phải chạy lại cấu hình
chính trên family và fb15k_237 bằng code hiện tại (có trường `cost`). Run mới thay hai dòng tương ứng trong bảng trên
và làm mốc cho mọi ablation, McNemar. Wikidata5m (`20261117`) chạy sau khi có guard nên giữ nguyên.

## `--collect_predict` là thành phần cốt lõi (chốt 2026-11-18)

Đây là nguyên tắc Predict luôn chạy áp dụng cho Collect: Predict có mặt ở Propose (tìm bằng chứng) và ở Collect (gom
đáp án), với cửa lọc ở đầu ra là ngưỡng θ trên độ tin cậy đường đi. Chương Phương pháp trình bày nó như một phần của
Collect. Chương Thực nghiệm có mục tách đóng góp: agent chọn slot và entity để Collect, còn GNN trong Collect phục hồi
hard answer (dùng cặp ablation 1107/1109). Ablation tắt `--collect_predict` trên wikidata5m: xong 2026-12-03, xem
"Kết quả bảng ba dòng".

## Đóng góp chính: agent pipeline (chốt 2026-11-18)

Đóng góp chính là **agent pipeline xử lý incomplete KG**. Lý do: gọi Propose–Predict riêng lẻ (không agent) chỉ hoạt
động được vì BRINK luôn khuyết ở hop 1 tính từ `q_entity`, một giả định đã biết trước. Mục tiêu của agent là xử lý chỗ
khuyết ở bất kỳ vị trí nào trên đường suy luận.

**Cách trình bày (chốt 2026-11-18):** luận văn chỉ trình bày agent pipeline. Câu chữ: agent *được thiết kế để không
giả định vị trí chỗ khuyết*; không viết là đã chứng minh xử lý được chỗ khuyết ở bất kỳ đâu. Phần khuyết nhiều hop
ghi là chưa kiểm chứng (W6). Propose–Predict chạy riêng chỉ xuất hiện trong mục "Đánh giá riêng module Propose–Predict"
(giống Bảng 6 của GoG-SP): `rd@1`, tỷ lệ hard answer nằm trong các entity dự đoán, ablation prior. Mục này kèm câu:
module được đánh giá tại `q_entity` vì BRINK đặt chỗ khuyết ở hop 1; đây là điều kiện đo, không phải cách hệ thống vận
hành. Không có bảng QA so pipeline với agent trong thân bài. Số QA đầy đủ của pipeline (Hits@Any, Hits@Hard, F1 trên
cả ba dataset, kèm `rd@1`) đưa vào **phụ lục / supplementary material**, kèm đoạn giải thích: pipeline chỉ chạy được nhờ
biết trước chỗ khuyết ở hop 1 của `q_entity`, nên nó là điểm tham chiếu một bước tại hop 1, không phải hệ thống so sánh
và không phải cận trên của agent: trên fb15k, Hits@Hard của pipeline 0.631 thấp hơn agent 0.704 (Collect fan-out, GNN
trong Collect, nhiều lượt Propose), và F1 của pipeline thấp hơn agent ở cả hai dataset (chốt 2026-11-18, thay cho
"slide dự phòng" vì đây là paper tạp chí; bỏ chữ "cận trên" 2026-12-08).

Wikidata5m (chốt 2026-11-18): chạy GoG và GR-Agent trên `test_subset_500` (tác giả đang chạy). Ô của StructGPT, ToG,
PoG ở cột này ghi "—". So sánh ghép cặp (McNemar) theo §3.2 của `docs/wikidata5m_test_subsets.md`.

### Đánh giá trên toàn bộ test, không lọc câu (chốt 2026-12-08)

- **Mọi số đánh giá, kể cả đánh giá module, tính trên toàn bộ test của BRINK** (family 198, fb15k_237 540), không lọc
  câu, không sửa gold answer, kể cả những chỗ dữ liệu trông mâu thuẫn. Thay quyết định 2026-10-06 chỉ chấm cạnh
  `q_entity → hard`.
- **Định nghĩa cặp đúng:** một cặp (quan hệ, chiều) tại `q_entity` là đúng nếu nó ứng với một cạnh thuộc
  `G_complete − G_inc` giữa `q_entity` và hard answer, theo chiều nào cũng được. Số cặp đúng mỗi câu (0 / 1 / hơn 1):
  family 0 / 146 / 52, fb15k 0 / 490 / 50, wikidata5m `test_subset_500` 0 / 493 / 7 (456 câu chỉ `q → hard`, 37 chỉ
  `hard → q`, 7 cả hai; đếm bằng đọc file theo khúc, không load đồ thị). Mỗi câu family/fb15k có đúng một hard answer.
- **Vì sao bỏ luật chỉ lấy cạnh outgoing** (kiểm 2026-12-07 trên cột `grounding` của family test): 56/198 câu hỏi theo
  chiều vào; luật cũ loại 42 câu family (fb15k 29/540) và chấm 14 câu còn lại theo quan hệ nghịch.
- **Calibration** (`T_propose`, `T_predict`) giữ nguyên, tức vẫn fit trên val theo luật chỉ lấy một cạnh outgoing
  (`calibration.gold_slot`); không fit lại vì sẽ đổi cấu hình của mọi run agent. Paper ghi một câu ở phần calibration,
  không viết "không lọc ở đâu cả".
- Memory `benchmark-gold-direction` đã cập nhật; câu "always outgoing" trong CLAUDE.md chưa sửa.

### Đánh giá module Propose xác suất trên test (chốt 2026-12-07)

Nguồn số cho đóng góp 2 (Propose xác suất): Propose chạy một lần tại `q_entity`, không agent, không LLM, chấm theo
định nghĩa cặp đúng ở mục trên. Đo `rd@1` (cặp có `P(r,d)` cao nhất là cặp đúng), có cặp đúng trong tập slot chọn, số
slot TB, hard answer nằm trong entity dự đoán sau θ, số entity dự đoán TB, pred_MRR, pred_Hits@1, cho finetune / pretrain
/ noprior; kèm QA của pipeline (phụ lục). `rd@1` báo như số tuyệt đối, không so với 0.56 của bản thảo cũ.

Không dùng các số cũ: eval bundle `NOTE_20261109_022826.md` đo trên val (cùng tập fit calibration; wikidata5m trên
`smoke_val`, nằm trong val early-stopping của prior), và `results/prob_propose/family/test_report.json` (`rd@1` 0.763,
Hits@Hard 0.707) chạy 2026-10-07 với `mass` 0.9, trước khi train lại prior và trước calibration local push. Script cũ
`eval_prob_propose.py` nạp calibration `_matrix` (không truyền `local_ppr`), không có `--prior_variant`, và ghi đè
`results/prob_propose/`; đã sửa.

**Cách chạy:** `python -m relation_inference.baseline.eval_prob_propose --dataset <ds> --split test --prior_variant
<variant>` (`--local_ppr` mặc định bật). Khối số `gold_any_direction` của report; output
`results/prob_propose_v3/<ds>/test_<variant>_localpush_{report,predictions}.json`. Chạy 2026-12-08, sub-agent, commit
`df19b50` cộng bản sửa script chưa commit. Kiểm tra: chạy trên val theo luật cũ, cả 6 run khớp tuyệt đối với eval
bundle.

Kết quả, finetune / pretrain / noprior:

| | family (198) | fb15k_237 (540) |
|---|---|---|
| `rd@1` | .758 / .722 / .475 | .694 / .561 / .319 |
| Có cặp đúng trong tập chọn | .965 / .975 / .949 | .922 / .874 / .817 |
| Slot chọn TB | 2.70 / 2.80 / 2.89 | 2.43 / 2.72 / 2.71 |
| Hard trong entity dự đoán | .636 / .616 / .606 | .546 / .498 / .452 |
| Entity dự đoán TB | 2.52 / 2.45 / 2.37 | 1.87 / 1.81 / 1.74 |
| pred_MRR | .497 / .494 / .492 | .481 / .443 / .418 |
| pred_Hits@1 | .323 / .313 / .303 | .378 / .326 / .293 |

QA của pipeline không agent (phụ lục):

| | Hits@Any | Hits@Hard | F1 | Precision | Recall |
|---|---|---|---|---|---|
| family | .919 / .919 / .929 | .692 / .667 / .687 | .466 / .461 / .482 | .403 / .396 / .420 | .638 / .638 / .640 |
| fb15k | .967 / .937 / .926 | .631 / .600 / .565 | .566 / .543 / .523 | .658 / .600 / .619 | .663 / .642 / .598 |

Đọc kết quả:
- Không thấy dấu hiệu calibration khớp quá với val: trên cùng luật chấm (luật outgoing, vì val chỉ có số theo luật đó),
  hard trong entity dự đoán family 0.626 (val) so với 0.628 (test), fb15k 0.573 so với 0.562.
- Fb15k: prior có đóng góp ở mọi đại lượng, finetune > pretrain > noprior, khớp với kết quả cấp agent.
- Family: bỏ prior làm `rd@1` tụt từ 0.758 xuống 0.475, nhưng có cặp đúng trong tập chọn gần như giữ nguyên (0.965 →
  0.949) vì Propose chọn khoảng 2.8 trong 24 slot. Prior quyết định cặp đứng đầu, còn ngân sách 3 slot bù lại phần đó.
  Khớp với việc ba tầng prior ngang nhau ở cấp agent trên family. Chưa tách được giữa "không gian slot nhỏ" và "quan hệ
  đi theo cặp nghịch".
- Chưa quyết: wikidata5m trên `test_subset_500` (cần máy thuê) và phân tích chia nhóm (số slot có mặt tại `q_entity`,
  quan hệ có cạnh ngược; family không tách được vế "cặp nghịch" vì cả 12 quan hệ đều có khoảng 62% cạnh kèm cạnh ngược;
  số slot có mặt tại `q_entity` gần như như nhau giữa family và fb15k, trung vị 10 so với 11).

## LLM backbone (chốt tạm 2026-11-18)

Bảng chính dùng gpt-4o-mini. Thêm một mục robustness với một LLM thứ hai, chỉ cho hệ thống mới, trên family test, và
trên fb15k_237 test nếu ngân sách cho phép. Lập luận đi kèm: Propose `prob` không dùng LLM, nên LLM chỉ chọn
`e_current`, viết `q_sub`, và quyết định Collect hay Finish. Chưa chọn LLM thứ hai. Quyết định này còn có thể đổi.

## Thống kê (chốt 2026-11-18)

Không chạy lặp để đo độ dao động giữa các lần chạy (các paper cùng dòng như ToG, PoG, GoG báo cáo một lần chạy; nếu
reviewer hỏi thì chạy bổ sung khi revision). Giữ:
- CI95 cho wikidata5m: đây là sai số do lấy tập con (500 trên 3464 câu), theo `docs/wikidata5m_test_subsets.md`.
- McNemar ghép cặp cho Hits@Any và Hits@Hard: hệ thống mới so với GoG và GR-Agent ở bảng chính, và so với cấu hình chính
  ở các ablation. StructGPT, ToG, PoG chỉ báo cáo số tổng.

## Hiệu năng và chi phí (chốt 2026-11-18)

Paper có một mục efficiency:
- Theo từng câu: số lượt gọi LLM, token vào/ra, số lượt gọi GNN, thời gian chạy; so với GoG và GR-Agent. Nếu log của
  chúng không có token thì chạy lại trên cùng 100 câu, hoặc chỉ so số lượt gọi LLM đếm từ trajectory.
- Tách theo module: latency của một lần Propose (bi-encoder, prior, GNN, sampler).
- Khả năng mở rộng: RAM và thời gian load đồ thị, kích thước subgraph trung vị, latency GNN trên ba dataset.

Cần làm: thêm phần đo (token từ response API, thời gian từng bước) vào `GoG.py` và `KGEnv`, ghi vào record; chạy khoảng
100 câu mỗi dataset chỉ để đo chi phí. Hiện record chưa lưu các số này.

## Khung bài (chốt 2026-11-22)

Bám theo khung đồng hồ cát thầy đưa trong `docs/paper_structure.md`: Abstract, Introduction (3 bước), Literature Review,
Methodology, Results, Discussion (3 bước), Conclusion, Acknowledgements, References.

### Dàn ý chi tiết (chốt 2026-11-25)

```
Abstract  (vấn đề → phương pháp → phát hiện chính → kết luận)
1. Introduction
   B1 Bối cảnh: agent KGQA; KG thực tế luôn thiếu; IKGQA; BRINK ẩn danh entity
   B2 Khoảng trống: (a) bù bằng LLM/văn bản ngoài không tin cậy khi ẩn danh; (b) link predictor theo trigger thất bại
      vì chỗ khuyết không quan sát được; (c) GNN toàn đồ thị không mở rộng lên KG lớn
   B3 Lấp khoảng trống: PCF-Agent, 4 đóng góp, tóm tắt kết quả, cấu trúc bài
2. Literature Review
   2.1 Agentic KGQA  2.2 IKGQA và BRINK  2.3 GNN link prediction, one-shot subgraph, local push PPR
   2.4 LLM kết hợp GNN; adaptive retrieval
3. Methodology
   3.1 Problem formulation   3.2 Tổng quan PCF-Agent [C1]   3.3 Propose xác suất [C2]
   3.4 Predict: One-Shot-Subgraph (kế thừa), existence filtering, local push [C1, C4]
   3.5 Collect với Predict [C3]   3.6 Finish và prompt
   3.7 Thiết kế thực nghiệm: dataset (tập con wd5m), baseline, cấu hình, metric, McNemar/CI95, đo chi phí
4. Results (chỉ số liệu)
   4.1 So sánh chính  4.2 Ablation (Predict tắt/trigger/luôn chạy; tắt collect_predict; LLM vs prob; prior 3 tầng)
   4.3 Đánh giá riêng module  4.4 Hiệu năng, mở rộng  4.5 LLM thứ hai  4.6 Thống kê trajectory
5. Discussion
   B1 Tóm tắt phát hiện, khẳng định chính
   B2 Vì sao luôn Predict tốt hơn trigger; mức tăng từ đâu (agent hay GNN trong Collect); phản biện "khớp với BRINK";
      so với GR-Agent/GoG; phân tích lỗi, ví dụ; ý nghĩa cho việc duy trì KG
   B3 Hạn chế, hướng phát triển: khuyết nhiều hop chưa kiểm chứng; gold family không đầy đủ; calibration fit trên val;
      một LLM chính; wd5m chỉ dùng tập con
6. Conclusion · Acknowledgements · References
Supplementary: QA của pipeline không agent; đường cong calibration; prompt
```

Nếu thầy muốn Experimental Setup thành mục riêng, tách 3.7 ra giữa Methodology và Results.

## Tên hệ thống (chốt tạm 2026-11-18)

Tạm gọi là **PCF-Agent** (Propose–Collect–Finish). Tên chính thức quyết định sau. Không dùng tiền tố "GoG".

## Danh sách đóng góp (chốt 2026-11-18)

1. Agent Propose–Collect–Finish với link prediction là bằng chứng ngang hàng cạnh observed: Predict chạy ở mọi slot
   được chọn, không cần trigger (chỗ khuyết không quan sát được, cửa lọc chuyển sang đầu ra là ngưỡng θ đã calibrate);
   kết quả dự đoán đi vào cùng không gian bằng chứng với cạnh observed, không phân biệt (cấu hình `--representative_only`
   gộp chung một pool, hiển thị một đại diện không nhãn). (W1) — ý cuối sửa 2026-11-26 theo Q21 (A); chế độ gắn nhãn
   observed/predicted là ablation tùy chọn nếu ngân sách cho phép (khi đó mới cần bỏ dòng "corroborate" trong `examples`).
2. Propose xác suất, không dùng LLM: `P(r,d)` kết hợp mức liên quan đến câu hỏi với khả năng bị thiếu về cấu trúc
   (relation prior), nhân với `P(e|r,d)` từ GNN; cả hai đều được calibrate. (W3)
3. Collect với Predict: đi lại đường quan hệ trên `G_inc` cộng các cạnh dự đoán, có ngưỡng độ tin cậy của đường đi,
   để gom entity anh em và phục hồi hard answer.
4. Mở rộng lên Wikidata5M (20.5M cạnh) và đánh giá trên cả ba KG của BRINK. Ranh giới khi viết: GNN One-Shot-Subgraph
   (Zhou et al., ICLR) là **kế thừa**; phần của tác giả là thay sampler PPR toàn đồ thị bằng **local push** (thuật toán
   Andersen et al.), cache dạng compact và giới hạn số node, số cạnh mỗi truy vấn. Bản gốc
   `one-shot-subgraph/PPR_sampler.py` không có local push. **Câu claim (sửa 2026-12-08, theo thí nghiệm 3):** "local
   push removes the full-graph PPR precomputation and bounds the subgraph size, with no loss in prediction quality".
   Bằng chứng: A1 (chất lượng như nhau), B (subgraph của matrix = 10% số entity), C (matrix phải tính trước PPR cho
   mọi entity). Không viết "rẻ hơn mỗi truy vấn" hay "bộ nhớ/chi phí mỗi truy vấn không phụ thuộc kích thước đồ thị":
   C bác cả hai trên fb15k. Xem việc 3 trong "Việc cần làm". (W5)

Không viết là "agent đầu tiên chạy trên Wikidata5M-incomplete" trừ khi đã kiểm tra tài liệu (GR-Agent có thể đã chạy).

## Prompt Evidence Policy: không ảnh hưởng cấu hình chính (kiểm tra 2026-11-26)

Dòng "Prefer to corroborate" chỉ có trong `GoG/prompts_v4/examples` (và `ablate_examples.txt`, `examples_no-collect`).
Cấu hình chính dùng `--representative_only`, nên `GoG.py` chọn `examples_representative`; file này không có quy tắc
nào về entity predicted. Trong chế độ này (`GoG_env_tools.py`, nhánh `representative_only` của Propose `prob`), entity
observed và predicted được gộp chung một pool, rút ngẫu nhiên một đại diện, hiển thị không nhãn. Không cần sửa prompt
hay chạy lại. Mục 6 của `docs/agent_trajectory_stats.md` quy sai nguyên nhân 19/8 câu "thấy hard answer mà bỏ qua"
cho Evidence Policy; cần đọc trajectory để tìm nguyên nhân thật.

**Hệ quả cho đóng góp 1:** đã sửa theo Q21 (A), xem mục Danh sách đóng góp.

## Việc cần làm (cập nhật 2026-12-03)

**Cách làm (người dùng đặt):** đi qua từng thí nghiệm theo thứ tự dưới đây. Mỗi lần trình bày MỘT thí nghiệm rồi chờ
người dùng chốt; sau đó ghi quyết định có ngày vào file này. Khi trình bày, không dùng mã viết tắt (W1, C1...): nói rõ
luận điểm nào của paper đang được kiểm tra, đo đại lượng gì, vì sao, và kết quả theo mỗi hướng ủng hộ hay bác luận điểm
ra sao; kèm bằng chứng đang có, chi phí (thời gian, token, GPU), đề xuất giữ/bỏ. Mọi khẳng định về bug hay số liệu phải
chạy code để chứng minh. Chỉ giao sub-agent khi người dùng yêu cầu; chỉ commit khi người dùng đồng ý. GPU 4 GB, mỗi lúc
một job: kiểm tra `nvidia-smi` trước khi chạy bất cứ thứ gì dùng GPU.

**Đã xong:**
- Chạy lại cấu hình chính với calibration `_localpush` (2026-11-26): family `20261126_104036`, fb15k_237
  `20261126_110356`, có trường `cost`. Đây là mốc cho mọi ablation và McNemar.
- Đo chi phí (`GoG/cost.py`, commit `724acea`): token, thời gian từng module, lượt GNN ghi trong trường `cost`.
- Bảng ba dòng không Predict / theo trigger / luôn chạy trên family và fb15k_237 (2026-11-29, cờ `--predict_mode`,
  commit `16a113f`), xem "Kết quả bảng ba dòng". Wikidata5m xong 2026-12-03 trên vast.ai (việc 11), cùng đợt chạy lại
  run chính wd5m (có `cost`) và tắt `--collect_predict`.
- Sửa `THETA = 0.1` trong `GoG/prob_propose.py` (2026-12-03), xem "So sánh Propose `llm` với `prob`".

**Thứ tự xét tiếp** (việc 1 là việc kế tiếp):
1. ~~Prior `noprior` ở cấp agent trên fb15k_237~~: xong 2026-12-03 (`20261203_145217`, Hits@Hard 0.626 so với 0.704,
   p = 1.1e-5), xem "Ablation relation prior ở cấp agent".
   1b. ~~Prior `pretrain` ở cấp agent trên fb15k_237~~: xong 2026-12-03 (`20261203_213632`, Hits@Hard 0.681, F1 0.679),
   xem "Kết quả ba tầng" trong "Ablation relation prior ở cấp agent". Thay số "+1.3" cũ.
   1c. ~~Prior `noprior` và `pretrain` ở cấp agent trên family~~: xong 2026-12-04 (`20261204_080649`,
   `20261204_082910`), ba tầng ngang nhau, xem "Kết quả ba tầng trên family".
   1d. ~~Prior `noprior` và `pretrain` ở cấp agent trên wikidata5m~~: xong 2026-12-04 (`20261204_031405`,
   `20261204_045417`), xem "Kết quả ba tầng trên wikidata5m".
2. ~~Chạy lại `eval_prob_propose`~~ trên family và fb15k_237: xong 2026-12-08 trên toàn bộ test, xem "Đánh giá module
   Propose xác suất trên test". Chưa quyết: wikidata5m trên `test_subset_500` (cần máy thuê) và phân tích chia nhóm.
3. **Local push so với PPR matrix** (phục vụ đóng góp 4). **Chốt 2026-12-07: làm A1 + B + C, bỏ A2, A3, D, E. Xong
   2026-12-08** trên toàn bộ test (định nghĩa cặp đúng ở "Đánh giá trên toàn bộ test, không lọc câu"). Script
   `scripts/sampler_compare/{a1_gnn_gold_slot,c_cost_per_query}.py` (chưa commit), output `results/sampler_compare/`
   (`a1_<ds>_<sampler>.json`, `c_<ds>_<sampler>.json`). Cùng checkpoint `brink_only_layer_5.pt`, không dùng file
   calibration; sampler matrix ghi cache PPR mới, không đọc cache cũ trong `data_for_LP/`.
   - A1, chất lượng GNN khi biết cặp đúng (GNN chạy trên mọi cặp đúng, lấy hạng tốt nhất của hard answer), local push /
     matrix: family MRR@10 .658 / .658, Hit@1/3/5/10 97/160/179/194 giống hệt, hạng giống hệt 198/198 câu; fb15k .580 /
     .581, Hit@1 243 / 243, Hit@10 453 / 454, hard trong subgraph 524 / 524 (trên 540), câu chỉ một sampler đúng ở Hit@1
     4 / 4. Trên val (luật cũ), tái hiện đúng cả số local push của eval bundle lẫn số matrix chép từ notebook.
     **Chất lượng hai sampler như nhau.**
   - B, kích thước subgraph: sampler matrix lấy `round(0.1 × n_ent)` node (`one_shot_subgraph/inference_engine.py:152`,
     `topk = 0.1` trong `gnn_config.py`): family 301, fb15k 1454, suy ra khoảng 459 nghìn node mỗi truy vấn trên
     wikidata5m. Local push giới hạn cứng (family 1024, fb15k 1454, wikidata5m 1024; trung vị thực tế 128 / 1454 / 133).
     Trên fb15k giới hạn node của local push bằng đúng 10% số entity, nên hai sampler chỉ khác giới hạn cạnh (30000 so
     với trung vị 36524) và cách tính PPR; chỉ family cho thấy subgraph nhỏ hơn.
   - C, chi phí mỗi truy vấn (trung vị, ms), local push / matrix:

     | Bước | family | fb15k |
     |---|---|---|
     | PPR tính từ đầu | 2.6 (CPU) / 114 (GPU) | 133 (CPU) / 205 (GPU) |
     | PPR đọc từ cache | 0.4 / 0.4 | 0.5 / 0.3 |
     | Lấy subgraph | 2.6 / 4.2 | 76.8 / 9.0 |
     | GNN (đo liên tục) | chưa đo liên tục | 13.4 / 15.0 (đo trên tập 511 câu, 2026-12-07) |
     | Trọn truy vấn, cache sẵn | 11.4 / 16.9 | 100 / 30.6 |
     | Tính trước PPR cho mọi entity | không cần / 342 s, 34 MB | không cần / khoảng 50 phút, 0.79 GiB (ngoại suy) |

     Bộ nhớ GPU không phải ràng buộc ở cả hai đồ thị (đỉnh khi chạy GNN 105–162 MiB). Thời gian GPU ngắn dao động khoảng
     30% giữa các lần chạy (GPU hạ xung khi rảnh); thời gian GNN đo xen kẽ với các bước khác bị thổi lên (fb15k local push
     21.8 ms trong vòng lặp so với 13.4 ms đo liên tục), nên chỉ báo số đo liên tục.
   - **Được viết:** (1) chất lượng như nhau (A1); (2) sampler matrix không phục vụ được entity chưa tính PPR trước:
     `getPPRscores` chỉ `pkl.load`, không có nhánh tính khi thiếu file (`one_shot_subgraph/PPR_sampler.py:356`), nên
     agent phải tính trước PPR cho mọi entity (cache fb15k có đúng 14541 file). Trên wikidata5m, cache dày đặc là
     4.59M × 4.59M × 4 B, khoảng 84 TB (số học, không đo). Local push tính PPR khi entity được hỏi lần đầu và chỉ lưu các
     entity chạm tới; (3) subgraph của matrix tăng theo đồ thị, của local push bị chặn. Câu claim ở "Danh sách đóng góp".
   - **Không được viết:** "local push rẻ hơn mỗi truy vấn" (sai ở fb15k: 100 so với 31 ms khi cache sẵn), và "chi phí
     PPR của local push không phụ thuộc kích thước đồ thị" (family → fb15k tăng 2.6 → 133 ms; hai dataset khác ε, 1e-7 so
     với 1e-8, và trên fb15k push chạm khoảng 30% số entity). Thời gian lặp của matrix cũng không ngoại suy tuyến tính
     được ở cỡ này (chi phí cố định mỗi lần gọi GPU chiếm phần lớn).
   - Lý do local push lấy subgraph chậm trên fb15k: khi chạm giới hạn 30000 cạnh (330/535 truy vấn),
     `PPR_sampler.py:505` tính trọng số mọi cạnh bằng list comprehension Python (cProfile: 78% thời gian lấy subgraph).
     Matrix không có giới hạn cạnh (`topm = -1`) nên không đi nhánh này; family không chạm giới hạn. Vector hóa được;
     **chốt 2026-12-08: không sửa**, giữ code đúng như các run đã có.
   - Hậu xử lý (`gnn_interface.py:259`) quét toàn bộ danh sách cạnh mỗi truy vấn, nên tăng theo kích thước đồ thị ở cả
     hai sampler.
   - Cache PPR cũ của matrix (`data_for_LP/id_processed/<dataset>/ppr_scores/infer/<id>.pkl`) không có namespace hay dấu
     vân tay đồ thị; thư mục family chứa 3195 file trong khi family có 3007 entity, các file 3007–3194 là vector dài
     14541 của fb15k. Không run nào trong bảng chính dùng sampler matrix. Cache local push có namespace theo tham số và
     hash đồ thị.
   - Bỏ: A2 (module Propose + Predict với matrix: lẫn calibration, vì file `_matrix` là bản fit cũ từ notebook nên
     `T_propose` khác và tập slot chọn khác), A3 (agent, tốn LLM), D (matrix giới hạn 1024 node trên wikidata5m, cần
     máy thuê), E (quét giới hạn node/cạnh trên wikidata5m). Độ phủ subgraph 367/472 = 78% trên `smoke_val` ghi vào
     hạn chế.
4. **Quét θ** (cửa lọc ở đầu ra của Predict). Còn phải: đưa θ thành cờ (truyền vào constructor của
   `ProbabilisticPropose` từ `KGEnv`). Hai dòng gán cứng `self.theta = 0.1`, `self.mass = 0.95` ở đầu
   `propose_question` đã xóa 2026-12-03 (cùng thay đổi `THETA = 0.1`), nên giá trị truyền vào không còn bị ghi đè.
5. **Calibration:** ECE / reliability diagram của `P(r,d)` và `P(e|r,d)` (supplementary).
6. **Ablation fan-out của Collect** (`--ablate_collect` hoặc `--collect_fanout_max_hops 0`); kiểm tra cờ còn chạy đúng
   trước khi chạy.
7. **Predict luôn chạy có gây nhiễu không:** tỷ lệ entity trong `R_t` đến từ Predict mà sai so với
   `knowledge_graph_complete.tsv`.
8. **Phân rã lỗi các câu trượt hard:** sai slot / GNN không xếp vào top / bị θ lọc / thấy mà không Collect / hết
   `max_steps`. Gộp việc đọc trajectory các câu "thấy hard mà bỏ" (tính lại trên run `20261126`, sửa mục 6 của
   `docs/agent_trajectory_stats.md`).
9. **Độ nhạy `max_steps`** (47 câu fb15k hết ngân sách ngay sau Propose): một run `max_steps=8`, hoặc chỉ ghi là hạn chế.
10. **Efficiency:** tách lượt GNN giữa Propose và Collect từ `cost`, báo cả trung vị vì trung bình bị vài câu Collect
    replay kéo lên (xem ghi chú ở "Ablation relation prior ở cấp agent") (viết "nhỏ hơn LLM", không viết "không đáng kể");
    latency từng module; RAM và thời gian load đồ thị; so với GoG và GR-Agent. Ghi cả chi phí tệ nhất của Collect
    fan-out (hai câu wikidata5m khoảng 3 giờ mỗi câu, xem "Kết quả ba tầng trên wikidata5m").
11. ~~Wikidata5m trên vast.ai, gom một đợt~~: xong 2026-12-03 (không Predict, trigger, tắt `--collect_predict`, chạy
    lại run chính, RAM đỉnh), xem "Kết quả bảng ba dòng". Chạy trên commit `e88d07c`, chưa có sửa `THETA`.
12. **Baseline:** kiểm tra có dự đoán từng câu của GoG và GR-Agent để làm McNemar (`results/gr_agent/` hiện chỉ có
    family). GoG và GR-Agent trên wikidata5m `test_subset_500`: người dùng đang chạy.
13. **LLM thứ hai** (chưa chọn); kiểm tra provider có trả `usage` không. Chạy trên family test, thêm fb15k_237 nếu ngân
    sách cho phép.
14. **McNemar** (bảng chính và ablation) và CI95 cho wikidata5m.
15. **Ưu tiên thấp, chỉ khi reviewer yêu cầu:** so Propose `llm` với `prob`. Lý do và hai lỗi phải sửa trước khi chạy:
    xem "So sánh Propose `llm` với `prob`: ưu tiên thấp". Phương án rẻ hơn: `rd@1` cấp module với prompt kiểu ToG.

Tùy chọn: thay link predictor (`results/nbfnet/`); chế độ gắn nhãn observed/predicted (bỏ "corroborate" trong
`prompts_v4/examples` trước).

## Còn mở

- (rà soát 2026-12-04) Ablation prior cấp agent trên wikidata5m đã chạy (việc 1d). Cách viết "lợi ích của prior tăng
  theo kích thước không gian quan hệ" vẫn chỉ là tương quan giữa ba dataset.
- (2026-12-04) Collect fan-out không giới hạn kích thước frontier: một câu có thể tốn hàng giờ GNN và gom hàng chục
  nghìn entity (Hits vẫn tính là trúng). Có thêm giới hạn hay không là thay đổi thiết kế, chưa quyết.
- (rà soát 2026-12-04) Luận điểm trên mới có hai điểm dữ liệu cấp agent (family 12 quan hệ, fb15k 237), và hai dataset
  còn khác nhau ở nhiều mặt. Kiểm tra rẻ, không LLM: trong fb15k, chia câu theo số quan hệ có mặt tại `q_entity` và
  xem lợi ích của prior ở cấp module có tăng theo không. Chưa làm.
- (rà soát 2026-12-04) Calibration của cả ba biến thể prior cùng mắc lỗi `gold_slot` chỉ lấy cạnh drop outgoing; chưa
  đo ảnh hưởng lên từng biến thể. Các run so sánh cách nhau khoảng một tuần trên cùng tên model `gpt-4o-mini`; không
  kiểm tra được thay đổi phía API.
- Tên chính thức của hệ thống (đang tạm là PCF-Agent).
- LLM thứ hai cho mục robustness.
- Hạn nộp và giới hạn số trang của TKDE (kiểm tra hướng dẫn tác giả).
