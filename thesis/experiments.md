# Thí nghiệm cho paper

Giao thức, các thí nghiệm, kết quả và câu hỏi còn mở của paper TKDE (hệ thống Propose/Collect/Finish). Câu chữ của claim
nằm ở [outline.md](outline.md); quy ước viết và ghi chép ở [conventions.md](conventions.md). Mỗi quyết định ghi ngày
chốt. Bản trước khi tách (2026-12-09) gộp cả dàn ý và quy ước; xem bằng `git log --follow thesis/experiments.md`.

## Tóm tắt

| Thí nghiệm | Trạng thái | Mục |
|---|---|---|
| So sánh chính với baseline | đang chạy | [link](#exp-main) |
| Predict tắt, theo trigger, luôn chạy | xong (còn phép đo nhiễu của Predict) | [link](#exp-predict) |
| Predict trong Collect (`--collect_predict`) | xong, không đưa vào paper | [link](#exp-collect-predict) |
| Relation prior ba tầng | xong | [link](#exp-prior) |
| Đánh giá module Propose xác suất | xong (wikidata5m chưa quyết) | [link](#exp-propose-module) |
| Sampler local push so với PPR matrix | xong | [link](#exp-sampler) |
| Quét ngưỡng θ | sắp làm | [link](#exp-theta) |
| Calibration | sắp làm | [link](#exp-calibration) |
| Ablation fan-out của Collect | xong family và fb15k_237 (wikidata5m chưa quyết) | [link](#exp-fanout) |
| Phân rã lỗi các câu trượt hard | sắp làm | [link](#exp-errors) |
| Hiệu năng và chi phí | sắp làm | [link](#exp-efficiency) |
| LLM thứ hai | sắp làm | [link](#exp-second-llm) |
| Propose `llm` so với `prob` | ưu tiên thấp | [link](#exp-llm-vs-prob) |

## Giao thức chung

### Cấu hình chính (chốt 2026-11-18)

`--collect_predict --representative_only --local_ppr --propose_mode prob`, gpt-4o-mini, dùng chung cho cả ba dataset.
Wikidata5m bật `local_ppr` mặc định trong `gnn_config.py`.

| Dataset | Run chính | Hits@Any | Hits@Hard | F1 |
|---|---|---|---|---|
| family | `results/gpt-4o-mini/family/1_5_3_0.0_test_predictions_20261126_104036.jsonl` (chạy lại 2026-11-26) | 0.864 | 0.687 | 0.558 |
| fb15k_237 | `results/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_20261126_110356.jsonl` (chạy lại 2026-11-26) | 0.928 | 0.704 | 0.734 |
| wikidata5m (`test_subset_500`) | `results/gpt-4o-mini/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_065730.jsonl` (chạy lại 2026-12-03 trên vast.ai để có `cost`; bản cũ `20261117_094402`: 0.82 / 0.736 / 0.726, McNemar p = 1) | 0.822 | 0.736 | 0.730 |

Ba run này là mốc cho mọi ablation và McNemar.

**Chạy lại run chính với calibration mới (chốt 2026-11-26).** Run chính cũ của family và fb15k_237 chạy trước commit
`1a23fae` (2026-11-08), tức trước khi có calibration guard và các file `calibration_results_*_localpush.pkl` (fit
2026-11-09 10:50). Log không ghi file calibration đã dùng, nhưng nhiều khả năng đó là bản fit cũ theo sampler `matrix`.
Các run ablation `20261109_*` đã dùng `_localpush`, nên cặp so sánh với run cũ lệch nhau ở cả calibration. Vì vậy chạy lại
cấu hình chính trên family và fb15k_237 bằng code hiện tại (có trường `cost`); run cũ chuyển sang `results/deprecated/`.
Wikidata5m (`20261117`) chạy sau khi có guard nên giữ nguyên.

**Phiên bản code của các run.** Các run trước 2026-12-03 (hai run chính `20261126`, hai run trigger, wikidata5m
`20261117`, các run wikidata5m 2026-12-03 trên commit `e88d07c`) chạy khi `THETA` còn bằng 1 trong
`GoG/prob_propose.py`. Chúng không bị ảnh hưởng: `KGEnv` dùng chung cho mọi câu, và câu đầu tiên của mỗi run đều Propose
trước khi Collect, nên θ đã là 0.1 trước lần replay đầu tiên.

<a id="proto-full-test"></a>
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

<a id="benchmark-facts"></a>
### Sự thật về benchmark

Hai sự thật dưới đây được [outline.md](outline.md) dùng; số chỉ ghi ở đây.

**Hard answer thường vẫn là láng giềng 1-hop của `q_entity` trong `G_inc`** qua một cạnh khác cạnh bị xóa: 70/198
(family, thường là quan hệ nghịch như `son_of` khi `father_of` bị xóa) và 434/540 (fb15k, quan hệ song song như
`places_lived` khi `place_of_birth` bị xóa). Đã kiểm lại trực tiếp trên `knowledge_graph_incomplete.tsv`. Hệ quả:
No-Predict không có Hits@Hard bằng 0 theo thiết kế, và paper không được viết rằng hard answer "chỉ đến được qua cạnh
bị xóa"; đúng là "cạnh gold bị xóa", còn entity có thể đến được qua quan hệ khác.

**Slot của cạnh gold thường vẫn còn cạnh khác tại `q_entity`** (đo 2026-11-27 trên complete − incomplete): 165/198
(0.83, trung vị còn 2 cạnh) ở family, 391/540 (0.72, trung vị còn 10 cạnh) ở fb15k. Chỗ khuyết của BRINK là *thiếu
một phần* trong slot, không phải slot vắng mặt. Vì vậy prior (học để đoán slot của cạnh bị xóa) chủ yếu trỏ vào slot
đang có mặt, và đây là bằng chứng định lượng cho luận điểm trigger thất bại: trigger cấu trúc (chỉ gọi GNN khi slot
rỗng) không gọi GNN trên slot của cạnh bị xóa tại `q_entity` ở 83% (family) / 72% (fb15k) số câu. Đây là số đo cơ chế
ở cấp slot, không phải trần của Hits@Hard: hard answer còn đến được qua quan hệ khác (mục trên), nên Hits@Hard của biến
thể trigger có thể vượt 17% / 28% (fb15k 0.493).

**Không đo Hits@Hard tách theo nguồn (chốt 2026-12-12).** Câu hỏi: có tách Hits@Hard thành phần hard answer vào `R_t`
qua cạnh observed và phần qua cạnh dự đoán, để giải thích khoảng cách giữa 17% / 28% và Hits@Hard của trigger không.
Chọn: không. Lý do: (1) ba biến thể Predict chọn cùng slot và chỉ khác chính sách gọi GNN, nên chênh Hits@Hard giữa
chúng (kèm McNemar) đã là tác động của chính sách Predict; (2) Hits@Hard của No-Predict là mức hard answer đến được
không cần GNN; (3) Propose và GNN đã có đánh giá riêng (đánh giá module, A1 của thí nghiệm sampler); (4) khoảng cách chỉ
xuất hiện do câu chữ cũ gộp số đo cơ chế với Hits@Hard, đã sửa ở trên. Nếu reviewer hỏi thì tính offline từ
`predicted_scores` (Collect) và `ranked` (Propose) trong record. Bổ sung 2026-12-15: nguồn của hard answer chỉ viết
định tính ("hầu hết đến từ", "một phần đến từ"), không kèm số.

<a id="gnn-train-overlap"></a>
### Dữ liệu train của GNN trùng cạnh gold của câu test (chốt 2026-12-08)

Checkpoint `brink_only` của GNN được train trên `G_inc` của BRINK. Query train là các cạnh bị xóa `q → hard` của câu
train, lấy từ `notebooks/convert_brink_2_link_pred.ipynb`. Notebook loại trùng với val/test bằng cách so nguyên triple,
nên cạnh bị xóa theo chiều ngược (`hard → q`) của 25/198 câu test family và 20/540 câu test fb15k_237 vẫn nằm trong tập
train của GNN. Wikidata5m chưa đếm (cần máy thuê).

Độ nhạy (`scripts/gnn_leak/leak_sensitivity.py`, `results/gnn_leak_sensitivity.json`): bỏ các câu này thì Hits@Hard
của run chính đổi từ 0.687 thành 0.676 (family) và từ 0.704 thành 0.710 (fb15k). Mọi ablation (Predict, Collect, prior)
giữ nguyên chiều và mức ý nghĩa McNemar.

**Quyết định:** không train lại GNN. Paper ghi một chú thích ở mục Predict, kèm hai cặp số trên. Còn phải đếm trên
wikidata5m rồi thêm vào chú thích, hoặc ghi là chưa kiểm tra.

<a id="proto-stats"></a>
### Kiểm định thống kê

**Chốt 2026-11-18.** Không chạy lặp để đo độ dao động giữa các lần chạy (các paper cùng dòng như ToG, PoG, GoG báo cáo
một lần chạy; nếu reviewer hỏi thì chạy bổ sung khi revision). Giữ:
- CI95 cho wikidata5m: đây là sai số do lấy tập con (500 trên 3464 câu), theo `docs/wikidata5m_test_subsets.md`.
  Cách tính (chốt 2026-12-12): công thức giải tích có FPC cho Hits@Any, Hits@Hard (tỉ lệ) và Precision, Recall, F1
  (trung bình); bootstrap theo câu chỉ cho HHR. Bị loại: bootstrap cho mọi metric (bỏ mất FPC, không khớp lập luận
  của tài liệu trên). Paper mô tả tập con là lấy mẫu systematic có phân tầng ngầm, không gọi là "random subset".
  Chưa có script tính các CI này.
- McNemar ghép cặp cho Hits@Any và Hits@Hard, chỉ cho so sánh nội bộ: các ablation so với cấu hình chính. Bảng chính so
  với baseline chỉ báo số tổng (đổi 2026-12-12, xem bên dưới).

**Mức kiểm định cho paper (chốt 2026-12-09).** Giữ quyết định 2026-11-18: McNemar ghép cặp cho Hits@Any và Hits@Hard
(chỉ so sánh nội bộ, từ 2026-12-12), CI95 cho Wikidata5M vì là tập con. Không thêm Wilcoxon, bootstrap hay Holm vào paper. Claim chênh
lệch nhỏ hoặc "không khác biệt" viết ở dạng mô tả, kèm p McNemar. Kiểm định thêm đã tính cho ablation prior (bootstrap,
Wilcoxon, Holm, ở mục [Relation prior ba tầng](#exp-prior)) giữ trong file này làm cơ sở câu chữ, chỉ đưa supplementary
nếu reviewer hỏi. Lý do: các paper cùng dòng (ToG, PoG, GoG) chỉ báo số tổng một lần chạy.

**McNemar chỉ cho so sánh nội bộ (chốt 2026-12-12).** Câu hỏi: có làm McNemar giữa hệ thống mới và các baseline (GoG,
GR-Agent) ở bảng chính không. Chọn: không; bảng chính báo số tổng của mọi hệ thống, McNemar chỉ dùng cho ablation so với
cấu hình chính; CI95 của wikidata5m giữ nguyên vì là sai số do lấy tập con. Bị loại: McNemar với GoG và GR-Agent (quyết
định 2026-11-18). Lý do: (1) các paper cùng dòng không kiểm định so với baseline; (2) chưa có dự đoán từng câu đủ cả ba
dataset (`results/gr_agent/` chỉ có family, file GoG nằm ngoài repo); (3) khoảng cách Hits@Hard với baseline lớn hơn
nhiều so với các chênh lệch cần kiểm định trong ablation (số ở [So sánh chính](#exp-main)); (4) baseline chạy trong điều
kiện khác (code gốc, GoG bỏ 38 câu fb15k), nên phép ghép cặp cần nhiều giải thích. Nếu reviewer hỏi và lấy được dự đoán
từng câu thì làm bổ sung.

Giới hạn chung: mỗi cấu hình một run. McNemar vẫn hợp lệ với tính ngẫu nhiên của LLM giữa các lần chạy, vì nếu hai cấu
hình thực chất như nhau thì số câu lệch hai phía đối xứng. Đơn vị lấy mẫu là câu hỏi, nên kết luận áp cho tập test này.

<a id="proto-cost"></a>
### Đo chi phí

`GoG/cost.py` (commit `724acea`) ghi token, thời gian từng module và lượt GNN vào trường `cost` của mỗi record. Các run
chính `20261126` và wikidata5m `20261203_065730` có trường này.

<a id="proto-eval-bundle"></a>
### Eval bundle 2026-11-09: số tham chiếu trên val

`results/eval_bundle/NOTE_20261109_022826.md` (vast.ai, commit `1a23fae`, log `run_20261109_022802.log` cùng thư mục) đo module cho cả ba dataset, không LLM:
calibration, relation prior top-3, GNN khi biết slot đúng (kèm độ phủ subgraph), Propose xác suất rồi Predict, ablation
prior. Mọi số đo trên val, cũng là tập fit calibration; wikidata5m đo trên `smoke_val`, nằm trong val early-stopping của
prior; chỉ chấm cạnh `q → hard` outgoing. Vì vậy không dùng làm số chính của paper. File này vẫn trích bundle ở ba
việc, mỗi chỗ đều ghi "eval bundle": số wikidata5m cấp module (chưa có số trên test), so sánh val với test, và đối
chiếu code (`eval_prob_propose` chạy trên val theo luật cũ khớp tuyệt đối cả 6 run family/fb15k_237 với bundle).

### Kết quả không dùng

Các run và báo cáo bị thay thế nằm ở `results/deprecated/`; [README](../results/deprecated/README.md) ghi lý do của
từng nhóm.

## Các thí nghiệm

<a id="exp-main"></a>
### So sánh chính với baseline [đang chạy]

Luận điểm kiểm tra: hệ thống mới tốt hơn các agent KGQA đã công bố trên KG khuyết ([outline.md](outline.md), đóng góp 1
và 3).

Quyết định:
- **Baseline (chốt 2026-11-18, sửa 2026-12-12).** Số của StructGPT, ToG, PoG trong bản thảo là kết quả thật do tác giả
  tự đo trên family và fb15k_237; paper dùng lại chúng làm kết quả tự đo, không trích dẫn bản thảo. GoG và GR-Agent
  dùng số các lần chạy lại (hai bảng dưới) trên cả ba dataset, thay cho số bản thảo. Lý do: GoG chạy lại trên fb15k_237
  lệch bản thảo (bản thảo 0.66 / 0.14 / 0.31 cho Hits@Any / Hits@Hard / F1); GR-Agent chạy lại khớp bản thảo.
- **Wikidata5m (chốt 2026-11-18).** Chạy GoG và GR-Agent trên `test_subset_500` (xong, số ở dưới). Ô của StructGPT,
  ToG, PoG ở cột này ghi "—". Báo số tổng kèm CI95 theo `docs/wikidata5m_test_subsets.md`; không McNemar với baseline
  ([Kiểm định thống kê](#proto-stats), 2026-12-12).

Mọi baseline dùng gpt-4o-mini, temperature 0 (StructGPT, ToG, PoG theo Bảng 2 của bản thảo; GoG và GR-Agent chạy
lại, người dùng xác nhận 2026-12-12).

Kết quả GoG (chạy 2026-12-09, gpt-4o-mini, temperature 0, dữ liệu `brink_dataset` giống bản local; file kết quả lưu ngoài repo này):

| Dataset | Số câu có kết quả | Hits@Any | Hits@Hard | HHR | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| family | 198/198 | 0.611 | 0.126 | 0.207 | 0.547 | 0.304 | 0.374 |
| fb15k_237 | 502/540 | 0.731 | 0.165 | 0.226 | 0.663 | 0.316 | 0.361 |
| wikidata5m (`test_subset_500`) | 500/500 | 0.474 | 0.210 | 0.443 | 0.462 | 0.294 | 0.326 |

- fb15k_237 thiếu 38 câu vì prompt dài từ 4096 token trở lên nên code GoG gốc bỏ qua. Tính 38 câu đó là sai trên 540
  câu: Hits@Any = 0.680, Hits@Hard = 0.154, F1 = 0.336.

Kết quả GR-Agent (người dùng gửi 2026-12-11, trên KG incomplete, gpt-4o-mini, temperature 0):

| Dataset | Số câu | Hits@Any | Hits@Hard | HHR | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| family | 198 | 0.576 | 0.177 | 0.307 | 0.354 | 0.324 | 0.302 |
| fb15k_237 | 540 | 0.830 | 0.306 | 0.368 | 0.657 | 0.587 | 0.554 |
| wikidata5m (`test_subset_500`) | 500 | 0.684 | 0.470 | 0.687 | 0.577 | 0.582 | 0.545 |

Còn làm:
- Chọn số GoG fb15k_237 cho bảng chính: 502 câu có kết quả hay 540 câu (38 câu bỏ qua tính là sai).
- CI95 cho wikidata5m.

<a id="exp-predict"></a>
### Predict tắt, theo trigger, luôn chạy [xong]

Luận điểm kiểm tra: phải gọi GNN ở mọi cặp (quan hệ, hướng) Propose chọn, vì chỗ thiếu không quan sát được
([outline.md](outline.md), đóng góp 1). Bảng ba dòng: tắt Predict, Predict theo trigger, Predict luôn chạy; hai biến thể
đầu mô phỏng phương án của bản thảo cũ (không có link predictor; link predictor chỉ chạy khi phát hiện chỗ thiếu).

Cách làm:
- **No-Predict (chốt 2026-11-26)**: agent chỉ dựa trên cạnh observed. Không gọi `predict_topk` ở Propose (mỗi slot chỉ
  còn cạnh observed, `ranked`/`kept` rỗng) và không bật `--collect_predict` (Collect chỉ replay trên `G_inc`). Phần còn
  lại giữ như cấu hình chính. Chạy trên cả ba dataset.
- **Predict theo trigger (chốt 2026-11-27)**: nếu biến thể này giữ được gần hết Hits@Hard của cấu hình chính thì luận
  điểm sai.
  - **Quy tắc:** tại entity `e`, với mỗi cặp `(r, d)` Propose đã chọn, chỉ gọi GNN khi `e` không có cạnh nào của
    `(r, d)` trong `G_inc` (cạnh nối trực tiếp với `e`). Cặp có cạnh thì chỉ trả cạnh observed. Kiểm tra theo cặp, không
    theo quan hệ ở cả hai chiều, vì đây là phiên bản dễ dãi nhất cho trigger. Mô phỏng breakpoint "relation hoàn toàn
    vắng mặt" của bản thảo cũ.
  - **Áp cho cả Collect** (`--collect_predict`): khi replay đường quan hệ, tại mỗi node của mỗi bước chỉ gọi GNN nếu node
    đó không có cạnh `(r, d)`. Nếu không, GNN trong Collect sẽ phục hồi lại các đáp án Propose bỏ và thí nghiệm không
    còn đo quy tắc trigger.
  - **Giữ nguyên mọi thứ khác** của cấu hình chính. Bộ chọn slot không phụ thuộc kết quả GNN (`propose_question` chọn
    slot chỉ theo `P(r,d)` và mass), nên hai biến thể chọn cùng các cặp; `P(e)` không chuẩn hóa lại; θ giữ nguyên.
  - Chạy trên cả ba dataset. Báo cáo kèm số lượt gọi GNN và thời gian (trigger gọi ít hơn), McNemar với run chính.
- **Cờ:** `--predict_mode {always, trigger, off}` trong `GoG.py`, mặc định `always`. `off` là No-Predict (không gọi GNN
  ở Propose, không `--collect_predict`). Một cờ thay cho hai cờ boolean để tránh tổ hợp vô nghĩa; `--ablate` để nguyên.
  Chỉ áp cho `--propose_mode prob`.

Quyết định:
- **Bộ chọn slot của No-Predict (chốt 2026-11-27): giữ prior `finetune`**, tức giữ nguyên `P(r,d)` của cấu hình chính.
  Lý do gốc là nguyên tắc ablation đổi một biến; kiểm tra dưới đây chỉ xác nhận rằng giữ prior không làm baseline yếu
  đi một cách không công bằng (trên fb15k còn mạnh hơn `noprior`; trên family `noprior` nhỉnh khoảng 3 điểm recall,
  không phải do slot rỗng). Không làm breakdown Hits@Hard theo nhóm hard reachable/không reachable qua observed (chốt
  2026-11-27).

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
- **Ước lượng offline** (2026-11-27, trajectory hai run chính `20261126`, không chạy lại agent): cặp được chọn mà rỗng,
  tức lần trigger còn gọi GNN, chiếm 158/813 = 19% (family) và 413/2376 = 17% (fb15k). Trong các đáp án cứng do GNN tìm
  ra ở run chính, trigger chỉ giữ 15/126 (family) và 121/301 (fb15k); phần còn lại nằm ở cặp vẫn còn cạnh khác. Nếu
  agent đi y như cũ, Hits@Hard còn 0.13 / 0.37 (so với 0.687 / 0.704). Đây là mức sàn: agent có thể đổi đường và tìm
  lại một phần.

Run (family, fb15k_237, chạy 2026-11-29): code commit `16a113f`, cấu hình chính (`--representative_only --local_ppr`,
gpt-4o-mini), không câu nào lỗi. Mốc "luôn chạy" là run chính `20261126`. File:
`results/gpt-4o-mini/<dataset>/1_5_3_0.0_test_predictions_<ts>.jsonl`.

Kết quả:

| Dataset | Biến thể | ts | Hits@Any | Hits@Hard | Precision | Recall | F1 | GNN/câu | GNN s/câu | Wall s/câu |
|---|---|---|---|---|---|---|---|---|---|---|
| family | không Predict | `20261129_193357` | 0.646 | 0.056 | 0.544 | 0.351 | 0.405 | 0 | 0 | 7.49 |
| family | theo trigger | `20261129_190752` | 0.778 | 0.167 | 0.616 | 0.438 | 0.472 | 0.75 | 0.02 | 7.80 |
| family | luôn chạy | `20261126_104036` | 0.864 | 0.687 | 0.530 | 0.659 | 0.558 | 4.14 | 0.12 | 6.85 |
| fb15k_237 | không Predict | `20261129_211800` | 0.739 | 0.281 | 0.581 | 0.615 | 0.553 | 0 | 0 | 8.76 |
| fb15k_237 | theo trigger | `20261129_195857` | 0.933 | 0.493 | 0.757 | 0.808 | 0.733 | 1.27 | 0.21 | 8.72 |
| fb15k_237 | luôn chạy | `20261126_110356` | 0.928 | 0.704 | 0.705 | 0.867 | 0.734 | 13.89 | 2.57 | 9.49 |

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
- Hits@Hard tăng không phải do trả về bừa: F1 của luôn chạy không thua biến thể nào ở cả ba dataset, và kích thước `R_t`
  gần như không đổi trên fb15k. So với trigger, luôn chạy đổi Precision lấy Recall ở cả ba dataset (Precision / Recall,
  điểm: family −8.6 / +22.1, fb15k −5.2 / +5.9, wikidata5m −1.4 / +6.8); viết rõ đánh đổi này. Precision trên family có
  thể bị đánh giá thấp vì gold không đầy đủ.
- Fb15k: trigger không làm hại Hits@Any và F1 (p = 0.68), với số lượt GNN ít hơn khoảng 11 lần.
- Không Predict tụt cả Hits@Any trên fb15k (0.928 → 0.739), nên GNN còn đóng góp cho đáp án nói chung. Hits@Hard của
  không Predict khác 0 (0.056 / 0.281) vì hard answer có thể đến qua quan hệ khác, đúng như dự đoán.
- Chi phí: bỏ hẳn GNN chỉ giảm wall time khoảng 8% trên fb15k (9.49 → 8.76 s/câu); trên family trigger và không
  Predict còn chậm hơn luôn chạy. LLM chiếm phần lớn thời gian.

Run (wikidata5m `test_subset_500`): vast.ai 2026-12-03, RTX 3060 6 GB, 62 GiB RAM; code commit `e88d07c`, chưa có sửa
`THETA` của 2026-12-03, giống các run family/fb15k ở trên. Cờ chung `--propose_mode prob --representative_only`
(`local_ppr` bật mặc định cho wd5m). Run chính được chạy lại cùng đợt để có `cost`; khớp run cũ `20261117` (0.820 /
0.736 / 0.726; McNemar 3/2 và 3/3 câu, p = 1). Log và số đo `time -v`: `results/wd5m_vast_logs_20261203/`.

| Biến thể | ts | Hits@Any | Hits@Hard | Precision | Recall | F1 | GNN/câu | GNN s/câu | Wall s/câu | RAM đỉnh | Thời gian run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| không Predict | `20261203_075153` | 0.378 | 0.082 | 0.360 | 0.284 | 0.306 | 0 | 0 | 6.27 | 48.1 GB | 64 phút |
| theo trigger | `20261203_085602` | 0.788 | 0.500 | 0.749 | 0.687 | 0.695 | 0.90 | 0.04 | 5.31 | 48.1 GB | 56 phút |
| tắt `--collect_predict` | `20261203_095207` | 0.792 | 0.554 | 0.738 | 0.693 | 0.699 | 1.55 | 0.09 | 5.47 | 48.1 GB | 57 phút |
| luôn chạy (chạy lại) | `20261203_065730` | 0.822 | 0.736 | 0.735 | 0.755 | 0.730 | 2.80 | 0.18 | 5.10 | 48.2 GB | 54 phút |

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
- Dòng tắt `--collect_predict` không đưa vào paper: xem [Predict trong Collect](#exp-collect-predict).
- Chi phí: GNN chỉ 0.18 s/câu trên đồ thị 20.5M cạnh (local push); bỏ GNN không làm run nhanh hơn (không Predict còn
  chậm nhất vì agent đi thêm bước). RAM đỉnh khoảng 48 GB không phụ thuộc biến thể, do hai đồ thị NetworkX chiếm phần lớn.

Còn làm [sắp làm]: **Predict luôn chạy có gây nhiễu không**: tỷ lệ entity trong `R_t` đến từ Predict mà sai so với
`knowledge_graph_complete.tsv`.

Script: `scripts/predict_ablation/` (README ở đó); McNemar: `scripts/predict_ablation/mcnemar_predict.py` (dùng
`load_predictions`/`evaluate` của `evaluation.py` trên các file `.json` đã postprocess).

<a id="exp-collect-predict"></a>
### Predict trong Collect (`--collect_predict`) [xong, không đưa vào paper]

**Bỏ khỏi paper (chốt 2026-12-16)**, cả thân bài lẫn supplementary; lý do ở
[Ablation fan-out của Collect](#exp-fanout). Số giữ lại ở đây để tra cứu và phòng khi reviewer hỏi.

Cách làm: tắt `--collect_predict`, giữ phần còn lại của cấu hình chính (Collect chỉ replay trên `G_inc`).

Run: family `20261109_155332`, fb15k_237 `20261109_164147` (lệnh `--representative_only --no-collect_predict
--local_ppr`, prior finetune, không câu nào lỗi; chưa có trường `cost`); wikidata5m `20261203_095207` (bảng wikidata5m
ở mục [Predict tắt, theo trigger, luôn chạy](#exp-predict)). Ghép với run chính `20261126` được: giữa hai đợt chỉ có
commit `3981804` (dựng đồ thị NetworkX nhanh hơn) và `724acea` (trường `cost`), không đổi logic agent, và cả hai đợt
dùng calibration `_localpush`.

Kết quả (McNemar exact ghép cặp theo id, so với run chính; số câu chỉ run chính đúng / chỉ biến thể đúng; tính
2026-12-12 bằng `scripts/predict_ablation/mcnemar_predict.py`):

| Dataset | Biến thể | Hits@Any | Hits@Hard | F1 | McNemar Hits@Any | McNemar Hits@Hard |
|---|---|---|---|---|---|---|
| family | run chính | 0.864 | 0.687 | 0.558 | | |
| family | tắt `--collect_predict` | 0.717 | 0.268 | 0.478 | 31 / 2, p = 1.3e-7 | 85 / 2, p = 5.0e-23 |
| fb15k_237 | run chính | 0.928 | 0.704 | 0.734 | | |
| fb15k_237 | tắt `--collect_predict` | 0.906 | 0.515 | 0.715 | 21 / 9, p = 0.043 | 117 / 15, p = 9.1e-21 |
| wikidata5m | run chính | 0.822 | 0.736 | 0.730 | | |
| wikidata5m | tắt `--collect_predict` | 0.792 | 0.554 | 0.699 | 17 / 2, p = 7.3e-4 | 94 / 3, p = 1.9e-24 |

Đọc kết quả:
- Tắt GNN trong Collect làm Hits@Hard giảm 41.9 (family), 18.9 (fb15k_237) và 18.2 điểm (wikidata5m), có ý nghĩa
  rất mạnh ở cả ba dataset. Ở run chính, hầu hết hard answer đến từ cạnh GNN dự đoán (ở Propose và trong replay của
  Collect), một phần đến từ quan hệ dư thừa còn trong `G_inc`.
- Hits@Any cũng giảm có ý nghĩa ở cả ba, nhưng ít hơn nhiều (family 14.7 điểm; fb15k_237 2.2 điểm, p = 0.043, sát
  ngưỡng; wikidata5m 3.0 điểm).
- Family mất nhiều nhất (41.9 so với khoảng 18 điểm ở hai dataset kia); nguyên nhân chưa phân tích.

<a id="exp-prior"></a>
### Relation prior ba tầng [xong]

Luận điểm kiểm tra: relation prior (khả năng slot bị thiếu cạnh) đóng góp cho agent chạy trọn vòng, không chỉ ở cấp
module ([outline.md](outline.md), đóng góp 2). Thí nghiệm cũng trả lời phản biện "prior khớp với cách BRINK xóa cạnh":
nếu `noprior` gần bằng cấu hình chính thì hệ thống không phụ thuộc prior học từ BRINK; nếu thấp hơn rõ thì prior có
đóng góp, và so `pretrain` (tự giám sát, không dùng nhãn BRINK) với `finetune` cho biết phần đóng góp đó có đến từ
nhãn BRINK không.

Cách làm: `--prior_variant {finetune, pretrain, noprior}` ở cấp agent, cấu hình chính giữ nguyên (`--collect_predict
--representative_only --local_ppr`), trên cả ba dataset. Cấp module: mục
[Đánh giá module Propose xác suất](#exp-propose-module).

Quyết định (chốt 2026-12-03, trừ khi ghi ngày khác):
- Chạy `--prior_variant noprior` ở cấp agent trên fb15k_237, rồi thêm `pretrain`. Số "+1.3 điểm" cũ không dùng (lý do ở
  `results/deprecated/README.md`).
- Bỏ ô "không Predict + noprior": phép kiểm tra slot 2026-11-26 đã trả lời.
- Family: người dùng yêu cầu 2026-12-04.
- Wikidata5m (đổi 2026-12-04): chạy `noprior` và `pretrain` ở cấp agent trên `test_subset_500` (vast.ai,
  `scripts/prior_ablation/run_wd5m_prior_vast.sh`, code `df19b50`), để có điểm dữ liệu thứ ba cho câu "prior có lợi
  trên KG nhiều quan hệ".

Run:
- fb15k_237 `noprior`: bắt đầu 2026-12-03 14:52, file `1_5_3_0.0_test_predictions_20261203_145217.jsonl`, 69 phút,
  không câu nào lỗi. Code: commit `e88d07c` cộng bản sửa `THETA` chưa commit của `GoG/prob_propose.py`; với Propose
  `prob` giá trị θ = 0.1 và mass = 0.95 giống run chính.
- fb15k_237 `pretrain`: chạy 2026-12-03 21:36, 95 phút, không câu nào lỗi, cùng code và lệnh với `noprior`, chỉ đổi
  `--prior_variant pretrain`.
- family `noprior` và `pretrain`: chạy nối tiếp 2026-12-04, mỗi run khoảng 22 phút, không câu nào lỗi, cùng code và
  lệnh như fb15k với `--dataset brink_dataset/family/test.tsv`.
- wikidata5m `test_subset_500`: vast.ai 2026-12-04, RTX 3060 12 GB, 251 GB RAM; code `df19b50` upload bằng `git
  archive`; `scripts/prior_ablation/run_wd5m_prior_vast.sh`; cờ như run chính `20261203_065730`, chỉ thêm
  `--prior_variant`; không câu nào lỗi. Log và số đo `time -v`: `results/wd5m_vast_logs_20261204/`. Load đồ thị trên
  máy này mất 14 phút (máy 2026-12-03: 7 phút); RAM đỉnh 47.9 GB.

**Kết quả fb15k_237:**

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

Đọc kết quả fb15k_237:
- Prior đóng góp ở cấp agent, có ý nghĩa: bỏ prior làm Hits@Hard giảm 7.8 điểm, Hits@Any giảm 5 điểm. Mức giảm
  Hits@Hard gần bằng mức giảm ở cấp module (tỷ lệ hard trong entity dự đoán 0.573 → 0.502 trên val, theo eval bundle, 7.1 điểm), nên
  agent không bù được phần prior mất.
- Cơ chế (giải thích theo tương quan, chưa tách nhân quả): bi-encoder không phân biệt hướng, nên khi bỏ prior, `P(r,d)`
  chia đều cho hai hướng của cùng quan hệ (ví dụ câu 0: 0.499 / 0.499). Ở lượt Propose đầu, tỷ lệ câu chọn cả hai hướng
  của một quan hệ là 0.757 so với 0.428; slot rỗng tăng gấp đôi; tỷ lệ câu có hard answer nằm trong pool ứng viên của
  lượt Propose đầu giảm từ 0.794 xuống 0.685. "Pool" = cạnh observed cộng top-`k_predict` GNN của các slot được chọn,
  trước θ và trước khi rút đại diện (agent chỉ thấy một đại diện mỗi slot), nên đây không phải tỷ lệ agent "thấy" hard
  answer.
- Hệ quả: lời phản biện "prior khớp với BRINK" cần trả lời ở cấp agent, nên run `pretrain` cấp agent là cần thiết,
  không còn là tùy chọn.
- **Tìm đáp án cứng chủ yếu nhờ phần cấu trúc của prior.** `pretrain` (tự giám sát trên chính đồ thị, không dùng nhãn
  cạnh bị xóa của BRINK) lấy lại 5.6 trong 7.8 điểm Hits@Hard mà `noprior` mất, có ý nghĩa (p = 2.3e-3). Phần còn lại,
  finetune hơn pretrain 2.2 điểm, không có ý nghĩa (p = 0.17; CI95 −0.7 đến +5.2 điểm, xem bảng ý nghĩa thống kê bên
  dưới).
- **Finetune giúp ở độ chính xác của tập đáp án.** F1 của pretrain bằng noprior (0.679 / 0.680) và thấp hơn finetune 5.5
  điểm, có ý nghĩa. Pretrain gọi Propose nhiều hơn (1.96 so với 1.76), chọn nhiều slot hơn và gom nhiều entity hơn (50
  so với 42), nên precision giảm (0.650 so với 0.705). Đây là phần đóng góp gắn với nhãn kiểu BRINK.
- Pretrain chọn hướng gần như finetune (chọn cả hai hướng 0.472 so với 0.428, slot rỗng 0.202 so với 0.191), khác hẳn
  noprior (0.757, 0.378): chọn đúng hướng là thứ prior học được từ cấu trúc.
- Chi phí: pretrain đắt nhất (10.6 s/câu, 4.97M token) vì nhiều lượt Propose hơn; trung vị lượt GNN vẫn là 3 ở cả ba.

**Kết quả family.** Hits@Any, Hits@Hard, F1 tính bằng `evaluation.py` trên gold có sẵn của `test.tsv`, như mọi run khác.
Hai cột "gold mở rộng" là kiểm tra phụ, tính ngoài `evaluation.py`, không dùng làm số chính: gold mở rộng = gold có sẵn ∪
mọi entity của slot ở `q_entity` trong `knowledge_graph_complete.tsv` (slot lấy từ kết luận của `grounding`). Gold có
sẵn và slot đó lệch nhau theo cả hai chiều (kiểm tra 2026-12-04): 43/198 câu slot có entity ngoài gold, 53/198 câu gold
có entity ngoài slot, 144/198 trùng khớp; ví dụ câu 130 "Who is 84's nephew?" có gold `102, 25, 39, 79, 83, 85, 86` còn
slot `nephew_of 84` là `102, 103, 461, 50, 80, 81`. Vì vậy cột này chỉ là cách chấm dễ dãi hơn, không phải "gold đúng".
Cả 53 câu lệch kiểu "gold có entity ngoài slot" đều nằm trong 56 câu mà `q_entity` là đuôi của kết luận `grounding`
(câu hỏi theo chiều nghịch); 142 câu `q_entity` là đầu đều khớp. Gold của 53 câu này không bằng slot ở chiều nào (kể cả
hợp hai chiều); nguồn gốc chưa rõ, chưa điều tra. Hard answer luôn nằm trong slot đúng chiều (56/56), nên Hits@Hard
không bị ảnh hưởng; Hits@Any, precision, F1 của 56 câu này đo trên gold khó giải thích.

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | F1 (gold mở rộng) | Precision (gold mở rộng) | Propose/câu | Slot/Propose | Slot rỗng | Chọn cả hai hướng | Hard trong pool Propose đầu | Wall s/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261126_104036` | 0.864 | 0.687 | 0.558 | 0.607 | 0.604 | 1.48 | 2.77 | 0.213 | 0.889 | 0.672 | 6.85 |
| pretrain | `20261204_082910` | 0.884 | 0.682 | 0.546 | 0.595 | 0.585 | 1.59 | 2.88 | 0.219 | 0.884 | 0.601 | 6.42 |
| noprior | `20261204_080649` | 0.848 | 0.697 | 0.551 | 0.593 | 0.581 | 1.58 | 2.93 | 0.289 | 0.990 | 0.657 | 6.64 |

Kiểm định ghép cặp: không cặp nào khác nhau có ý nghĩa. Hits@Hard finetune/pretrain 14/13 (p = 1), pretrain/noprior
17/20 (p = 0.74), finetune/noprior 17/19 (p = 0.87); Hits@Any mọi cặp p ≥ 0.30; F1 và F1 gold mở rộng mọi cặp chênh
≤ 0.014, CI95 chứa 0, p ≥ 0.58.

Đọc kết quả family:
- **Trên family, prior không đóng góp ở cấp agent.** Ba tầng ngang nhau trên mọi chỉ số, kể cả theo gold mở rộng. Khớp
  với các phép đo trước: cấp module chênh nhỏ (tỷ lệ hard trong entity dự đoán 0.626 / 0.609 / 0.575 trên val, theo eval bundle) và phép
  kiểm tra slot 2026-11-26 (`noprior` nhỉnh 3 điểm recall). Agent bù được khoảng chênh 5 điểm ở cấp module.
- **Lý do có thể: không gian slot nhỏ.** Family có 12 quan hệ (24 slot), Propose chọn khoảng 2.8 slot, và ngay cả với
  prior finetune, 89% lượt Propose đầu đã chọn cả hai hướng của một quan hệ; prior không còn chỗ để lọc. Fb15k có 237
  quan hệ, prior lọc hướng mạnh (0.43 so với 0.76) và đóng góp 7.8 điểm Hits@Hard. Đây là giải thích, chưa kiểm chứng
  riêng.
- Phản biện "khớp với BRINK" trên family: finetune không hơn pretrain hay noprior, không có dấu hiệu khớp.

**Ý nghĩa thống kê (kiểm tra 2026-12-04).** Chênh lệch (điểm) với CI95 bootstrap ghép cặp 10000 lần; p của McNemar exact
(Hits) hoặc Wilcoxon (F1), hiệu chỉnh Holm trên 9 phép kiểm định mỗi dataset. Chỉ dùng làm cơ sở câu chữ, không đưa vào
paper (xem [Kiểm định thống kê](#proto-stats)):

| Cặp | fb15k Hits@Any | fb15k Hits@Hard | fb15k F1 | family Hits@Hard | family F1 |
|---|---|---|---|---|---|
| finetune − pretrain | +2.2 [0.0, 4.4], Holm 0.31 | +2.2 [−0.7, 5.2], Holm 0.34 | **+5.5 [2.8, 8.2], Holm 7e-4** | +0.5 [−4.5, 5.6] | +1.2 [−1.6, 4.0] |
| pretrain − noprior | +2.8 [0.0, 5.6], Holm 0.31 | **+5.6 [2.0, 9.1], Holm 0.014** | −0.1 [−3.1, 2.8] | −1.5 [−7.6, 4.5] | −0.4 [−3.5, 2.7] |
| finetune − noprior | **+5.0 [2.2, 7.8], Holm 4e-3** | **+7.8 [4.4, 11.1], Holm 1e-4** | **+5.4 [2.3, 8.4], Holm 0.025** | −1.0 [−7.1, 5.1] | +0.8 [−2.1, 3.6] |

Family: mọi Holm p = 1. In đậm là các chênh còn ý nghĩa sau Holm.
- Fb15k: không phải nhiễu, đứng vững sau Holm, là finetune và pretrain hơn noprior ở Hits@Hard, và finetune hơn hai biến
  thể kia ở F1. Finetune hơn pretrain ở Hits@Hard (+2.2) chưa phân biệt được với nhiễu; CI cho phép từ −0.7 đến +5.2
  điểm.
- Family: không phân biệt được với nhiễu, nhưng CI Hits@Hard rộng khoảng ±6 điểm (198 câu); loại được chênh lệch lớn
  hơn khoảng 6–7 điểm.

**Kết quả wikidata5m `test_subset_500`:**

| Biến thể | ts | Hits@Any | Hits@Hard | F1 | Precision | Propose/câu | Slot/Propose | Slot rỗng | Chọn cả hai hướng | Hard trong pool Propose đầu | Wall s/câu TB / trung vị | Thời gian run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetune (run chính) | `20261203_065730` | 0.822 | 0.736 | 0.730 | 0.735 | 1.13 | 1.42 | 0.581 | 0.198 | 0.744 | 5.10 / 4.61 | 54 phút |
| pretrain | `20261204_045417` | 0.812 | 0.738 | 0.700 | 0.691 | 1.19 | 1.94 | 0.554 | 0.474 | 0.754 | 53.6 / 5.15 | 7 giờ 48 phút |
| noprior | `20261204_031405` | 0.744 | 0.652 | 0.607 | 0.604 | 1.18 | 2.61 | 0.693 | 0.998 | 0.700 | 9.15 / 5.15 | 1 giờ 40 phút |

Kiểm định ghép cặp (chênh lệch điểm, CI95 bootstrap 10000 lần theo `scripts/prior_ablation/prior3_stats.py`, McNemar
exact cho Hits / Wilcoxon cho F1, Holm trên 9 phép): finetune − pretrain: Hits@Any +1.0 [−0.6, 2.6] (10/5, Holm 0.6),
Hits@Hard −0.2 [−2.2, 1.6] (11/12, Holm 1), **F1 +3.0 [1.6, 4.6], Holm 1.3e-5**. pretrain − noprior: **Hits@Any +6.8
[4.4, 9.4]** (39/5), **Hits@Hard +8.6 [5.8, 11.4]** (49/6), **F1 +9.3 [6.9, 11.8]**, mọi Holm ≤ 6e-7. finetune −
noprior: **Hits@Any +7.8 [5.2, 10.6]** (43/4), **Hits@Hard +8.4 [5.6, 11.4]** (50/8), **F1 +12.3 [9.7, 14.9]**, mọi
Holm ≤ 8e-8.

Đọc kết quả wikidata5m:
- **Cùng mẫu với fb15k, rõ hơn.** Bỏ prior mất 8.4 điểm Hits@Hard và 7.8 điểm Hits@Any; pretrain (không nhãn BRINK)
  lấy lại toàn bộ phần Hits@Hard (−0.2, CI −2.2 đến +1.6 điểm). Đây là bằng chứng mạnh nhất cho phản biện "khớp với
  BRINK": trên KG lớn nhất, nhãn kiểu BRINK không thêm gì cho việc tìm đáp án cứng. Finetune vẫn hơn ở F1 (+3.0), như
  fb15k.
- Cơ chế chọn hướng (tương quan): không prior thì 99.8% lượt Propose đầu chọn cả hai hướng của một quan hệ; pretrain
  0.474; finetune 0.198.
- **Chi phí tệ nhất của Collect fan-out.** Hai câu của run pretrain tốn hàng giờ: "What is the legislative body of
  Q142?" (11 761 s, 59 196 lượt GNN, gom 35 013 entity) và "What is the currency of Q36?" (10 998 s, 60 883 lượt GNN,
  gom 5 525 entity). Cả hai đều do agent đi vào slot `country` chiều vào của một quốc gia (khoảng 60 nghìn cạnh) rồi
  Collect một entity ở cuối đường; fan-out replay cả frontier và `--collect_predict` gọi GNN ở từng node. Hai run kia
  không đi vào slot này ở hai câu đó. Hai câu được tính trúng Hits@Any và Hits@Hard (F1 gần 0) trong khi finetune trượt
  cả hai, nên Hits@Hard của pretrain được cộng 0.4 điểm nhờ gom ồ ạt. Trung vị thời gian vẫn 5.15 s/câu. Ghi trong phần
  efficiency/hạn chế; giới hạn frontier: quyết định ở [Ablation fan-out của Collect](#exp-fanout).

Script: `scripts/prior_ablation/prior3_fb15k.py`, `prior3_family.py`, `prior3_stats.py` (F1 test, ý nghĩa thống kê);
`scripts/prior_ablation/run_wd5m_prior_vast.sh`.

<a id="exp-propose-module"></a>
### Đánh giá module Propose xác suất [xong; wikidata5m chưa quyết]

Luận điểm kiểm tra: Propose xác suất chọn đúng slot và đưa hard answer vào tập entity dự đoán; relation prior đóng
góp ở cấp module ([outline.md](outline.md), đóng góp 2).

Cách làm (chốt 2026-12-07): Propose chạy một lần tại `q_entity`, không agent, không LLM, chấm theo định nghĩa cặp đúng
ở [Đánh giá trên toàn bộ test](#proto-full-test). Đo `rd@1` (cặp có `P(r,d)`
cao nhất là cặp đúng), có cặp đúng trong tập slot chọn, số slot TB, hard answer nằm trong entity dự đoán sau θ, số entity
dự đoán TB, pred_MRR, pred_Hits@1, cho finetune / pretrain / noprior; kèm QA của pipeline (phụ lục). `rd@1` báo như số
tuyệt đối, không so với con số của bản thảo cũ. Module được đánh giá tại `q_entity` vì BRINK đặt chỗ khuyết ở hop 1;
đây là điều kiện đo, không phải cách hệ thống vận hành.

Lệnh: `python -m relation_inference.baseline.eval_prob_propose --dataset <ds> --split test --prior_variant <variant>`
(`--local_ppr` mặc định bật). Khối số `gold_any_direction` của report; output
`results/prob_propose_v3/<ds>/test_<variant>_localpush_{report,predictions}.json`.

Quyết định (2026-12-07): không dùng các số module cũ làm số chính: eval bundle đo trên val (xem
[Eval bundle 2026-11-09](#proto-eval-bundle)); `results/prob_propose/family/test_report.json` cũ đã chuyển sang
`results/deprecated/` (lý do ở README đó). Script cũ `eval_prob_propose.py` nạp calibration `_matrix` (không truyền
`local_ppr`), không có `--prior_variant`, và ghi đè `results/prob_propose/`; đã sửa.

Run: chạy 2026-12-08, sub-agent, commit `df19b50` cộng bản sửa script chưa commit. Kiểm tra: chạy trên val theo luật cũ,
cả 6 run khớp tuyệt đối với eval bundle.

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

Wikidata5m (822 quan hệ) chỉ có số eval bundle ([nguồn](#proto-eval-bundle)) trên `smoke_val` (chọn đúng slot 0.996 / 0.979 / 0.816; hard trong
entity dự đoán 0.73/0.71/0.66; lạc quan, chưa chạy trên `test_subset_500`).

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
- Pipeline không agent: trên fb15k, Hits@Hard của pipeline 0.631 thấp hơn agent 0.704 (Collect fan-out, GNN trong
  Collect, nhiều lượt Propose), và F1 của pipeline thấp hơn agent ở cả hai dataset.

**Vai trò của γ (điểm thưởng slot present) khi đã có prior** (đo 2026-11-27, prior finetune, λ = 1, γ ∈ {0,1,2,4},
`T_propose` fit lại trên val; γ = 2 tái hiện đúng calibration đang dùng):
- Chọn slot hard: γ thừa, ở nhóm absent còn có hại. `rd@1` absent family 0.667/0.576/0.424/0.333, fb15k
  0.799/0.765/0.738/0.691 theo γ 0/1/2/4; nhóm present gần như phẳng. Trong Propose thật (khoảng 3 slot, mass 0.95),
  gold slot nằm trong tập chọn gần như không đổi theo γ (chênh 2–13 câu). γ lấy bớt `P(r,d)` của gold slot ở câu absent
  (fb15k 0.706 → 0.589 khi γ 0 → 2).
- Đáp án dễ: γ có ích trên fb15k (non-hard hit 0.931 → 0.967, 14 câu chỉ γ = 2 phủ được, 0 câu ngược lại), gần như
  không đổi trên family.
- Ý nghĩa: semantic chọn relation (không phân biệt hướng); prior chọn hướng và slot có khả năng bị xóa cạnh, là thành
  phần duy nhất đúng ở nhóm absent; γ phục vụ bằng chứng observed (đáp án dễ), không phục vụ tìm chỗ khuyết. Giữ γ = 2
  trong cấu hình chính.
- Lệch gold: `calibration.gold_slot` chỉ lấy cạnh drop `q → hard` (outgoing, duy nhất), nên bỏ qua các câu chỉ có cạnh drop theo
  chiều `hard → q`: family 39/218 câu val (18%), 42/198 câu test (21%; đếm lại 2026-12-11). Ảnh hưởng `T_propose` của mọi file calibration hiện có.

Chưa quyết: wikidata5m trên `test_subset_500` (cần máy thuê) và phân tích chia nhóm (số slot có mặt tại `q_entity`,
quan hệ có cạnh ngược; family không tách được vế "cặp nghịch" vì cả 12 quan hệ đều có khoảng 62% cạnh kèm cạnh ngược;
số slot có mặt tại `q_entity` gần như như nhau giữa family và fb15k, trung vị 10 so với 11).

Script: `relation_inference/baseline/eval_prob_propose.py`.

<a id="exp-sampler"></a>
### Sampler local push so với PPR matrix [xong]

Luận điểm kiểm tra: local push bỏ được bước tính trước PPR trên toàn đồ thị và chặn kích thước subgraph, không làm giảm
chất lượng dự đoán ([outline.md](outline.md), đóng góp mở rộng lên Wikidata5M).

Quyết định (chốt 2026-12-07): làm A1 (chất lượng GNN khi biết cặp đúng) + B (kích thước subgraph) + C (chi phí mỗi truy
vấn); bỏ:
- A2 (module Propose + Predict với matrix): lẫn calibration, vì file `_matrix` là bản fit cũ từ notebook nên
  `T_propose` khác và tập slot chọn khác.
- A3 (agent): tốn LLM.
- D (matrix giới hạn 1024 node trên wikidata5m): cần máy thuê.
- E (quét giới hạn node/cạnh trên wikidata5m).

Độ phủ subgraph 367/472 = 78% trên `smoke_val` (eval bundle, [nguồn](#proto-eval-bundle)) ghi vào hạn chế.

Run: xong 2026-12-08 trên toàn bộ test (định nghĩa cặp đúng ở
[Đánh giá trên toàn bộ test](#proto-full-test)). Cùng checkpoint
`brink_only_layer_5.pt`, không dùng file calibration; sampler matrix ghi cache PPR mới, không đọc cache cũ trong
`data_for_LP/`. Output `results/sampler_compare/` (`a1_<ds>_<sampler>.json`, `c_<ds>_<sampler>.json`).

Kết quả:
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

Đọc kết quả:
- Chất lượng như nhau (A1).
- Sampler matrix không phục vụ được entity chưa tính PPR trước: `getPPRscores` chỉ `pkl.load`, không có nhánh tính khi
  thiếu file (`one_shot_subgraph/PPR_sampler.py:356`), nên agent phải tính trước PPR cho mọi entity (cache fb15k có
  đúng 14541 file). Trên wikidata5m, cache dày đặc là 4.59M × 4.59M × 4 B, khoảng 84 TB (số học, không đo). Local push
  tính PPR khi entity được hỏi lần đầu và chỉ lưu các entity chạm tới.
- Subgraph của matrix tăng theo đồ thị, của local push bị chặn.
- Local push không rẻ hơn mỗi truy vấn trên fb15k: 100 so với 31 ms khi cache sẵn. Chi phí PPR của local push tăng theo
  đồ thị: family → fb15k tăng 2.6 → 133 ms (hai dataset khác ε, 1e-7 so với 1e-8, và trên fb15k push chạm khoảng 30% số
  entity). Thời gian lặp của matrix cũng không ngoại suy tuyến tính được ở cỡ này (chi phí cố định mỗi lần gọi GPU chiếm
  phần lớn).
- Local push lấy subgraph chậm trên fb15k vì chạm giới hạn 30000 cạnh ở 330/535 truy vấn (cProfile: 78% thời gian lấy
  subgraph; nguyên nhân trong code ghi ở dòng `PPR_sampler.py` của `docs/file_notes.md`). Matrix không có giới hạn cạnh
  (`topm = -1`) nên không đi nhánh này; family không chạm giới hạn. **Chốt 2026-12-08: không sửa**, giữ code đúng như
  các run đã có.
- Hậu xử lý (`gnn_interface.py:259`) quét toàn bộ danh sách cạnh mỗi truy vấn, nên tăng theo kích thước đồ thị ở cả
  hai sampler.
- Cache PPR cũ của matrix (`data_for_LP/id_processed/<dataset>/ppr_scores/infer/<id>.pkl`) không có namespace hay dấu
  vân tay đồ thị; thư mục family chứa 3195 file trong khi family có 3007 entity, các file 3007–3194 là vector dài
  14541 của fb15k. Không run nào trong bảng chính dùng sampler matrix. Cache local push có namespace theo tham số và
  hash đồ thị.

Script: `scripts/sampler_compare/{a1_gnn_gold_slot,c_cost_per_query}.py`.

<a id="exp-theta"></a>
### Quét ngưỡng θ [sắp làm]

Luận điểm kiểm tra: cửa lọc ở đầu ra của Predict (ngưỡng θ trên `P(e)` đã calibrate) ([outline.md](outline.md), đóng
góp 1).

Còn làm: đưa θ thành cờ (truyền vào constructor của `ProbabilisticPropose` từ `KGEnv`). Hai dòng gán cứng
`self.theta = 0.1`, `self.mass = 0.95` ở đầu `propose_question` đã xóa 2026-12-03, nên giá trị truyền vào không còn bị
ghi đè.

<a id="exp-calibration"></a>
### Calibration [sắp làm]

Cách làm: ECE / reliability diagram của `P(r,d)` và `P(e|r,d)` (supplementary).

<a id="exp-fanout"></a>
### Ablation fan-out của Collect [xong family, fb15k_237; wikidata5m chưa quyết]

Luận điểm kiểm tra: Collect fan-out (replay đường quan hệ, Predict ở mỗi hop) thu các đáp án mà agent không phải gọi tên
([outline.md](outline.md#contrib-1), thành phần Collect fan-out của đóng góp 1). Hai câu hỏi: bỏ thành phần này thì mất
gì, và cho Propose hiện nhiều entity hơn có thay được nó không.

**Thiết kế (chốt 2026-12-16).** Mốc là run chính. Hai biến thể đều tắt fan-out (`--no-collect_fanout
--no-collect_predict`), phần còn lại giữ cấu hình chính: Propose vẫn Predict ở mọi slot và lọc bằng θ.

| | Entity hiện mỗi slot | Collect thêm vào `R_t` | Vai trò |
|---|---|---|---|
| run chính | 1 | entity gọi tên + frontier của replay có Predict | mốc |
| A | 1 | chỉ entity gọi tên | ablation: bỏ cả thành phần fan-out |
| B (`--n_representatives 5`) | tối đa 5 | chỉ entity gọi tên | thiết kế thay thế: hiện nhiều hơn thay cho fan-out |

Quyết định:
- **Bỏ mức "replay chỉ trên `G_inc`" khỏi paper (2026-12-16).** Câu hỏi: có giữ mức này (run tắt `--collect_predict`)
  làm mức giữa không. Chọn: bỏ hẳn, kể cả supplementary. Lý do: Predict trong Collect là hệ quả của nguyên tắc Predict
  luôn chạy (chốt 2026-12-13); một hệ thống cho Propose thấy dự đoán của GNN nhưng Collect không gom được chúng là hệ
  thống thiếu sót, không phải phương án thiết kế. Fan-out và Predict bên trong là một thành phần, nên so với run chính.
  Bị loại: ablation ba mức lồng nhau (2026-12-13); chuyển sang supplementary. Quyết định đưa ra sau khi có kết quả của
  A và B, trong đó mức này thua A ở Hits@Any và Hits@Hard trên family; lý do thiết kế thì đã ghi từ 2026-12-13. Số giữ ở
  [Predict trong Collect](#exp-collect-predict), phòng khi reviewer hỏi.
- **Prompt riêng cho từng biến thể (2026-12-15).** Câu hỏi: tắt fan-out thì dùng prompt nào. Chọn:
  `examples_representative_no-fanout` (A) và `examples_representative_no-fanout_multi` (B), không hứa Collect gom các
  entity anh em; ví dụ dạy Collect ngay rồi Propose lại. Bị loại: giữ prompt của cấu hình chính (agent bị báo sai về
  action, dừng sớm); dạy rút nhiều đại diện rồi Collect một lần (agent không biết ngân sách bước, dễ hết bước khi chưa
  Collect). Hệ quả: các biến thể khác run chính cả ở prompt, paper phải nêu.
- **Thêm B (2026-12-15).** Câu hỏi: so fan-out với hệ thống chỉ hiện 1 entity có quá dễ thắng không. Chọn: thêm B; nhóm để
  rút giống hệt run chính (observed gộp với predicted sau θ), k = 5 theo mặc định cũ của `--n_related_triples`, không dò
  k. Bị loại: gộp predicted trước θ (đổi thêm một biến); dùng lại chế độ có nhãn (đổi cả nhãn và prompt).
- **Không chạy "hiện 5 và có fan-out" (2026-12-16).** Run này từng được dự kiến nếu B ngang hoặc hơn mức replay trên
  `G_inc`; điều kiện đó xảy ra trên family, nhưng mức so sánh ấy đã bỏ. Hệ quả: không quy chênh lệch giữa B và run chính
  cho riêng fan-out, vì hai bên khác cả số entity hiện ra.

Run: gpt-4o-mini, toàn bộ test, commit `5c9a5c3`, không câu nào lỗi. A: family `20261216_102936`, fb15k_237
`20261216_112031`. B: family `20261216_110100`, fb15k_237 `20261216_124343`. Ghép với run chính `20261126` được: thay đổi
duy nhất từ `724acea` đến `5c9a5c3` có thể chạm cấu hình chính là Collect nhận dấu phẩy, và không run chính nào dùng.

| Dataset | Biến thể | Hits@Any | Hits@Hard | Precision | Recall | F1 | Kích thước `R_t` | Số bước TB | Không Finish trong 6 bước |
|---|---|---|---|---|---|---|---|---|---|
| family | run chính | 0.864 | 0.687 | 0.530 | 0.659 | 0.558 | 7.38 | 3.57 | 7% |
| family | A | 0.793 | 0.449 | 0.584 | 0.403 | 0.441 | 2.69 | 5.44 | 64% |
| family | B | 0.803 | 0.551 | 0.597 | 0.555 | 0.545 | 4.04 | 3.26 | 3% |
| fb15k_237 | run chính | 0.928 | 0.704 | 0.705 | 0.867 | 0.734 | 42.27 | 3.85 | 11% |
| fb15k_237 | A | 0.909 | 0.398 | 0.789 | 0.450 | 0.473 | 2.52 | 5.17 | 61% |
| fb15k_237 | B | 0.928 | 0.493 | 0.805 | 0.605 | 0.604 | 5.55 | 3.76 | 15% |

McNemar exact so với run chính (số câu chỉ run chính đúng / chỉ biến thể đúng):

| Dataset | Biến thể | Hits@Any | Hits@Hard |
|---|---|---|---|
| family | A | 21 / 7, p = 0.013 | 53 / 6, p = 1.8e-10 |
| family | B | 14 / 2, p = 0.0042 | 28 / 1, p = 1.1e-7 |
| fb15k_237 | A | 20 / 10, p = 0.099 | 172 / 7, p = 2.8e-42 |
| fb15k_237 | B | 15 / 15, p = 1 | 123 / 9, p = 1e-26 |

Recall / F1 theo số đáp án gold:

| Dataset | Số đáp án | Số câu | run chính | A | B |
|---|---|---|---|---|---|
| family | 2–5 | 112 | 0.741 / 0.627 | 0.538 / 0.556 | 0.682 / 0.642 |
| family | 6–15 | 73 | 0.508 / 0.460 | 0.194 / 0.281 | 0.328 / 0.395 |
| fb15k_237 | 1 | 146 | 0.863 / 0.731 | 0.842 / 0.763 | 0.842 / 0.747 |
| fb15k_237 | 2–5 | 114 | 0.868 / 0.688 | 0.685 / 0.691 | 0.849 / 0.765 |
| fb15k_237 | 6–15 | 104 | 0.936 / 0.754 | 0.282 / 0.407 | 0.666 / 0.717 |
| fb15k_237 | ≥ 16 | 176 | 0.828 / 0.755 | 0.073 / 0.130 | 0.214 / 0.314 |

(Family còn 9 câu một đáp án và 4 câu ≥ 16 đáp án, quá ít để đọc riêng.)

Đọc kết quả:
- **Bỏ fan-out (A): vẫn tìm được một đáp án nào đó, nhưng không thu đủ.** Hits@Any giảm ít (family 7.1 điểm, fb15k 1.9
  điểm), còn Recall giảm 25.6 và 41.6 điểm, Hits@Hard giảm 23.8 và 30.6 điểm. Agent phải gọi tên từng đáp án nên hơn 60%
  số câu dùng hết 6 bước mà chưa Finish.
- **Hiện 5 entity (B) bù được một phần.** So với A, B lấy lại Recall khoảng 15 điểm ở cả hai dataset và không tốn thêm
  bước so với run chính, nhưng Hits@Hard vẫn thấp hơn run chính 13.6 và 21.1 điểm. Với B, hard answer có trong nhóm ứng
  viên ở 141 câu family và 432 câu fb15k, nhưng chỉ được hiện ở 129 và 333 câu, và vào `R_t` ở 109 và 266 câu.
- **Fan-out lấp khoảng đó.** Ở run chính, 92/136 câu trúng hard trên family và 224/380 trên fb15k có hard answer vào `R_t`
  mà agent không gọi tên.
- **Lợi ích trên fb15k tăng theo số đáp án.** Với 1 đến 5 đáp án, B ngang hoặc hơn run chính ở F1; từ 16 đáp án, Recall của
  B là 0.214 so với 0.828. Trên family, run chính hơn B ở F1 ở nhóm 6–15 đáp án.
- **Giá phải trả là Precision.** Run chính thấp hơn A và B từ 5 đến 10 điểm, vì frontier kéo theo entity sai. F1 của run
  chính vẫn cao hơn rõ trên fb15k; trên family nó xấp xỉ B (0.558 so với 0.545). Precision trên family có thể bị đánh giá
  thấp vì gold không đầy đủ.

Không viết: fan-out luôn tiết kiệm bước (B không tốn hơn); công riêng của replay hay của Predict trong replay (hai phần
được bỏ cùng lúc). Số câu đếm theo nguồn của hard answer ở trên chỉ để hiểu cơ chế, trong paper viết định tính.

Còn mở: có chạy A và B trên wikidata5m `test_subset_500` (vast.ai) không.

Script: `scripts/fanout_ablation/compare_fanout.py` (`--with_replay` in thêm mức replay trên `G_inc`). Bootstrap CI của
Precision / Recall / F1 trong output chỉ để tham khảo, theo [Kiểm định thống kê](#proto-stats) không đưa vào paper.

**Cách tắt fan-out bị loại (2026-12-13), đã kiểm bằng cách chạy `replay_path` trên đồ thị nhỏ** (`q` có ba cạnh `sister`):
- `--collect_fanout_max_hops 0`: giá trị 0 nghĩa là không giới hạn và là mặc định, trả về cả ba entity anh em; cờ này
  không ablate gì.
- `--ablate_collect`: bỏ hẳn action Collect và đổi prompt sang `examples_no-collect`, đáp án chỉ còn đến từ
  `Finish[...]`. Đây là thay đổi không gian action, không phải Collect không fan-out.
- `--collect_fanout_max_entities 1`: chỉ gần đúng. Frontier hơn một entity thì fallback về entity được gọi tên, nhưng
  frontier đúng một entity vẫn đi qua, và nó mượn một van an toàn nên log khó đọc, mô tả trong paper khó viết.

**Giới hạn kích thước frontier (chốt 2026-12-12).** Câu hỏi: có bật `--collect_fanout_max_entities N` không. Cờ đã có
từ trước (quyết định D5 của `docs/Collect_fanout_instruction.md`), mặc định 0 (không giới hạn): khi frontier sau một
hop vượt N, `replay_path` (`GoG/GoG_env_utils.py`) bỏ cả frontier và chỉ Collect entity agent nêu tên; phép kiểm tra
chạy trước hop kế tiếp nên chặn được việc gọi GNN trên từng node của frontier lớn. Chọn: giữ cờ tắt, như mọi run đã
chạy; paper ghi chi phí tệ nhất ở mục efficiency/hạn chế và nêu giới hạn frontier là cách giảm nhẹ sẵn có. Bị loại:
bật N = 5000 rồi chạy lại run pretrain wikidata5m, vì N chọn sau khi xem kết quả test và đổi cấu hình chính sau khi
các run đã xong; bỏ hai câu đó chỉ đổi Hits@Hard của run này tối đa 0.4 điểm, không đổi kết luận.

Số đo (frontier lớn nhất mỗi câu, từ `hop_sizes` trong record): family chính 60; fb15k chính 2 511 (1 câu > 1000);
fb15k pretrain / noprior 1 558 (2 / 1 câu > 1000); wikidata5m chính 1 333 (1 câu > 1000); wikidata5m noprior 674;
wikidata5m pretrain 60 880, 6 câu > 1000, 2 câu > 5000 (chính là hai câu khoảng 3 giờ ở
[Relation prior ba tầng](#exp-prior)). Ngoài hai câu này, không run nào có frontier vượt khoảng 2 500.

<a id="exp-errors"></a>
### Phân rã lỗi các câu trượt hard [sắp làm]

Cách làm: phân các câu trượt hard thành sai slot / GNN không xếp vào top / bị θ lọc / thấy mà không Collect / hết
`max_steps`. Gộp việc đọc trajectory các câu "thấy hard mà bỏ", tính trên run `20261126`.

Ghi chú: bản thống kê trajectory cũ (`docs/agent_trajectory_stats.md`, trên hai run `20261107` đã bỏ; xóa 2026-12-14,
còn trong lịch sử git) đếm 19 câu fb15k và 8 câu family "thấy hard answer mà bỏ qua" và quy sai nguyên nhân cho
Evidence Policy (kiểm tra 2026-11-26). Cần đọc trajectory để tìm nguyên nhân thật. Evidence Policy không ảnh hưởng cấu
hình chính: xem [outline.md](outline.md), đóng góp 1.

Phụ: **độ nhạy `max_steps`** (47 câu fb15k hết ngân sách ngay sau Propose): một run `max_steps=8`, hoặc chỉ ghi là hạn
chế.

<a id="exp-efficiency"></a>
### Hiệu năng và chi phí [sắp làm]

Luận điểm kiểm tra: chi phí GNN nhỏ so với LLM; hệ thống mở rộng lên Wikidata5M ([outline.md](outline.md), đóng góp 1
và 3).

Cách làm (chốt 2026-11-18): paper có một mục efficiency:
- Theo từng câu: số lượt gọi LLM, token vào/ra, số lượt gọi GNN, thời gian chạy; so với GoG và GR-Agent. Nếu log của
  chúng không có token thì chạy lại trên cùng 100 câu, hoặc chỉ so số lượt gọi LLM đếm từ trajectory.
- Tách theo module: latency của một lần Propose (bi-encoder, prior, GNN, sampler).
- Khả năng mở rộng: RAM và thời gian load đồ thị, kích thước subgraph trung vị, latency GNN trên ba dataset.

Phần đo đã có trong record (`GoG/cost.py`, xem [Đo chi phí](#proto-cost)).

Ghi chú từ các run đã có (2026-12-03): trung vị lượt GNN mỗi câu là 3 ở cả hai run fb15k `finetune` và `noprior`.
Trung bình 13.89 của run chính bị kéo bởi vài câu Collect replay nhiều hop (một câu 2786 lượt; năm câu lớn nhất chiếm
khoảng 4.6k trên 7.5k lượt), nên bảng chi phí phải báo cả trung vị và tách Propose/Collect. Lượt GNN đếm số lần cache
`predict_cache` (dùng chung giữa các câu) không trúng, nên phụ thuộc thứ tự câu.

Còn làm: tách lượt GNN giữa Propose và Collect từ `cost`, báo cả trung vị; latency từng module; RAM và thời gian load
đồ thị; so với GoG và GR-Agent. Ghi cả chi phí tệ nhất của Collect fan-out (hai câu wikidata5m khoảng 3 giờ mỗi câu,
xem [Relation prior ba tầng](#exp-prior)). Số RAM, thời gian load và GNN s/câu của wikidata5m đã có ở
[Predict tắt, theo trigger, luôn chạy](#exp-predict).

<a id="exp-second-llm"></a>
### LLM thứ hai [sắp làm]

Luận điểm kiểm tra: kết quả không phụ thuộc gpt-4o-mini.

Quyết định (chốt tạm 2026-11-18): bảng chính dùng gpt-4o-mini. Thêm một mục robustness với một LLM thứ hai, chỉ cho hệ
thống mới, trên family test, và trên fb15k_237 test nếu ngân sách cho phép. Lập luận đi kèm: Propose `prob` không dùng
LLM, nên LLM chỉ chọn `e_current`, viết `q_sub`, và quyết định Collect hay Finish. Chưa chọn LLM thứ hai; kiểm tra
provider có trả `usage` không. Quyết định này còn có thể đổi.

<a id="exp-llm-vs-prob"></a>
### Propose `llm` so với `prob` [ưu tiên thấp]

Luận điểm kiểm tra: chọn cặp (quan hệ, hướng) bằng `P(r,d)` đã calibrate tốt hơn để LLM tự chọn
([outline.md](outline.md), đóng góp 2).

Quyết định (chốt 2026-12-03): không bỏ hẳn, nhưng xếp cuối và chỉ làm khi reviewer yêu cầu. Lý do:
- Cách chọn của chế độ `llm` (LLM chọn quan hệ, rồi một prompt riêng chọn hướng) là thiết kế tự làm của bản cũ, chưa
  có paper nào công bố. Thắng một baseline tự dựng thì reviewer có thể xem là đánh hình nộm, nên không chứng minh được
  nhiều. Paper cũng không nhắc bản cũ như một công trình riêng.
- Việc LLM chọn quan hệ đã được kiểm tra ở cấp hệ thống qua các baseline đã công bố trong bảng chính: ToG, PoG, GoG đều
  cho LLM chọn hoặc cắt tỉa quan hệ. Giới hạn: bảng chính không tách được phần chênh lệch do chọn quan hệ, vì các
  baseline đó còn không có GNN.
- Muốn chạy thì tốn khoảng 30 phút (family) cộng 2 giờ (fb15k) chạy agent.

**Nếu reviewer hỏi "sao không để LLM chọn":** phương án rẻ là so `rd@1` ở cấp module với prompt cắt tỉa quan hệ kiểu ToG
(đã công bố, không bị coi là tự chế), chạy vài phút, không cần GPU cho phần LLM.

Trước khi chạy: bỏ hai dòng `return` test của nhánh `llm`, xem Status trong `CLAUDE.md`.

<a id="open-questions"></a>
## Câu hỏi còn mở

- (rà soát 2026-12-04) Cách viết "lợi ích của prior tăng theo kích thước không gian quan hệ" vẫn chỉ là tương quan giữa
  ba dataset, và hai dataset family, fb15k còn khác nhau ở nhiều mặt. Kiểm tra rẻ, không LLM: trong fb15k, chia câu theo
  số quan hệ có mặt tại `q_entity` và xem lợi ích của prior ở cấp module có tăng theo không. Chưa làm.
- (rà soát 2026-12-04) Calibration của cả ba biến thể prior cùng mắc lỗi `gold_slot` chỉ lấy cạnh drop outgoing; chưa
  đo ảnh hưởng lên từng biến thể.
- (rà soát 2026-12-04) Các run so sánh cách nhau khoảng một tuần trên cùng tên model `gpt-4o-mini`; không kiểm tra được
  thay đổi phía API.
- Độ dao động giữa hai lần chạy cùng cấu hình chưa đo. Ước lượng thô duy nhất (2026-12-03): run chính
  `20261126_110356` so với run finetune cũ (`results/deprecated/`) lệch 36/29 câu ở Hits@Hard, nên chênh lệch dưới khoảng
  3 điểm Hits@Hard khó đạt p < 0.05; hai run này khác cả code và calibration, không phải nhiễu thuần.
- Tùy chọn: thay link predictor (`results/nbfnet/`).
