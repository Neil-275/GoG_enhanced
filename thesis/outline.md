# Dàn ý paper

Dàn ý, đóng góp và câu chữ của claim cho paper TKDE (hệ thống Propose/Collect/Finish). Đây là nơi duy nhất ghi câu chữ
của claim. File này không chép số liệu thí nghiệm: số trong câu chữ claim trỏ sang [experiments.md](experiments.md),
nơi ghi run và kết quả. Quy ước viết: [conventions.md](conventions.md).

## Định vị paper

**Hình thức (chốt 2026-11-18).** Đây là một **paper tạp chí**, dự định nộp **IEEE Transactions on Knowledge and Data
Engineering (TKDE)**. Viết bằng tiếng Anh, theo template IEEE journal (`paper/main.tex`). Không phải luận văn tốt nghiệp.
Hạn nộp và giới hạn trang: còn mở.

**Tên hệ thống (chốt tạm 2026-11-18).** Tạm gọi là **PCF-Agent** (Propose–Collect–Finish). Tên chính thức quyết định sau.
Không dùng tiền tố "GoG".

**Cách kể (chốt 2026-11-18).** Paper cũ là bản thảo GoG-SP (`thesis/ref/GoG_SP.pdf`). Các điểm yếu của nó (bên dưới) là
những đánh đổi đã biết trước của thiết kế: chúng được lường trước và chấp nhận khi viết bản thảo. Thầy hướng dẫn yêu cầu
khắc phục đúng các điểm này, và để làm được, gần như toàn bộ hệ thống phải xây lại. Vì vậy paper trình bày work mới là
một **thiết kế lại**, không phải một bản vá tăng dần.

GoG-SP chỉ là bản thảo gửi thầy, chưa công bố, nên không có ràng buộc trích dẫn hay tự trùng lặp. Paper trình bày work
mới như một **work độc lập** và không nhắc tới GoG-SP như một công trình riêng. Các ý tưởng của GoG-SP xuất hiện dưới
dạng phương án thiết kế đã cân nhắc và bị loại, được chứng minh bằng ablation bên trong hệ thống mới.

**Ba điểm yếu thầy yêu cầu trả lời (chốt 2026-11-18).** Số trong mục này lấy từ bản thảo GoG-SP, không phải từ
experiments.md.
1. **Link predictor hầu như không được gọi**, nên đóng góp chính gần như không thể hiện ở cấp pipeline. Trong bản thảo:
   kích hoạt khoảng 12% câu ở FB15K-237 (mục 5.3, 6.1); bỏ Generate chỉ làm Hits@Hard giảm 0.02 đến 0.04 (Bảng 4).
   Trả lời bằng: [đóng góp 1](#contrib-1); thí nghiệm
   [Predict tắt, theo trigger, luôn chạy](experiments.md#exp-predict).
2. **LLM chọn sai quan hệ và hướng truy vấn.** Trong bản thảo: độ chính xác 0.56 trên Family, 0.81 trên FB15K-237
   (Bảng 5). Trả lời bằng: [đóng góp 2](#contrib-2); thí nghiệm
   [Đánh giá module Propose xác suất](experiments.md#exp-propose-module) và
   [Relation prior ba tầng](experiments.md#exp-prior). So sánh trực tiếp với cách LLM chọn
   ([Propose `llm` so với `prob`](experiments.md#exp-llm-vs-prob)) hạ xuống ưu tiên thấp 2026-12-03.
3. **Không mở rộng được lên đồ thị lớn; chưa đánh giá Wikidata5m** (mục 4.1, 6.2 của bản thảo). Trả lời bằng:
   [đóng góp 3](#contrib-3); kết quả trên wikidata5m ở mọi thí nghiệm agent và thí nghiệm
   [Sampler local push so với PPR matrix](experiments.md#exp-sampler).

Hai điểm phụ: điểm mù với câu nhiều đáp án, và top-K che mất các entity anh em. Work mới vẫn xử lý được, nhưng paper
không đặt chúng làm trục chính. Điểm thứ hai được trả lời bằng Collect fan-out, một thành phần thiết kế của
[đóng góp 1](#contrib-1) (2026-12-14).

**Multi-hop chưa kiểm chứng (chốt 2026-11-18).** Bù cạnh thiếu ở hop sâu hơn vẫn chưa được kiểm chứng. Lý do là giới hạn
của benchmark chứ không phải của hệ thống: BRINK chỉ xóa cạnh ở hop đầu tính từ `e_topic`, và hiện chưa có benchmark nào
khác có cạnh bị xóa ở hop sâu hơn. Paper ghi đây là hạn chế còn tồn tại, kèm lý do này (mục Discussion).

## Đóng góp

Danh sách đóng góp chốt 2026-11-18; Collect fan-out gộp vào đóng góp 1 ngày 2026-12-14, nên còn ba. Mỗi đóng góp:
Claim, Bằng chứng, Được viết / Không được viết, Quyết định.

<a id="contrib-1"></a>
### Đóng góp 1: agent Propose–Collect–Finish với link prediction là bằng chứng ngang hàng

**Claim.** Agent Propose–Collect–Finish với link prediction là bằng chứng ngang hàng cạnh observed. Predict chạy ở mọi
chỗ hệ thống đi qua một cạnh, không cần trigger: ở mọi slot được chọn khi Propose, và ở mọi hop khi Collect replay đường
quan hệ. Lý do: chỗ khuyết không quan sát được, nên cửa lọc chuyển sang đầu ra, là ngưỡng θ trên xác suất đã calibrate
(trên `P(e)` ở Propose, trên độ tin cậy đường đi ở Collect). Kết quả dự đoán đi vào cùng không gian bằng chứng với cạnh
observed, không phân biệt (cấu hình `--representative_only` gộp chung một pool, hiển thị một đại diện không nhãn). Đây
là đóng góp chính: **agent pipeline xử lý incomplete KG**.

**Bằng chứng.** [Predict tắt, theo trigger, luôn chạy](experiments.md#exp-predict) (áp cho cả Propose
và Collect); [So sánh chính với baseline](experiments.md#exp-main);
[Hiệu năng và chi phí](experiments.md#exp-efficiency);
[Quét ngưỡng θ](experiments.md#exp-theta); sự thật về benchmark ở
[experiments.md](experiments.md#benchmark-facts). Thành phần Collect fan-out:
[Ablation fan-out của Collect](experiments.md#exp-fanout).

**Được viết:**
- Collect fan-out (replay có Predict, coi là một thành phần) thu được nhiều đáp án và hard answer hơn so với việc agent tự
  gọi tên, kể cả khi Propose hiện tối đa 5 entity mỗi slot, đổi lại Precision thấp hơn (2026-12-16; family, fb15k_237).
- Agent *được thiết kế để không giả định vị trí chỗ khuyết* (2026-11-18).
- Collect fan-out là một thành phần thiết kế của agent, không phải ý tưởng mới (2026-12-14). Động lực: các agent khám
  phá từng bước thu thập đáp án bằng cách gọi tên, nên agent phải được cho xem từng đáp án; với câu nhiều đáp án, việc
  này tốn bước và làm context dài theo số đáp án. Collect lần ngược đường quan hệ của entity được gọi tên về topic
  entity rồi replay trên toàn frontier, nên Propose chỉ cần hiện một đại diện mỗi slot. Trích nguồn của thu thập theo
  relation path (RoG, semantic parsing; kiểm citation trước khi viết). Nêu giả định: các entity đi tới từ cùng anchor
  qua cùng relation path cùng trả lời câu hỏi; giới hạn là câu có ràng buộc hoặc so sánh nhất.
- Phạm vi của phản bác trigger: "a structural trigger that predicts only where the slot is empty" (2026-11-27). Ghi hai
  giới hạn: hai lần chạy rẽ nhánh sau lượt Propose đầu (một lần chạy mỗi cấu hình, nên dùng McNemar), và `max_steps`,
  prompt, θ được chọn cho cấu hình chính. Lập luận cho các trigger khác: trigger chỉ nhìn `G_inc` không phân biệt được
  slot đủ và slot thiếu một phần; trigger theo xác suất thiếu chính là relation prior, vốn đã nằm trong bộ chọn slot.
- Đặt luận điểm vào Hits@Hard, không vào F1: trên fb15k trigger không làm hại Hits@Any và F1; bảng phải có cột lượt GNN
  để thể hiện đánh đổi (2026-11-29).
- Chi phí: "chi phí GNN nhỏ so với LLM", vì LLM chiếm phần lớn thời gian (2026-11-29).
- Về hard answer: "cạnh gold bị xóa", còn entity có thể đến được qua quan hệ khác
  ([sự thật về benchmark](experiments.md#benchmark-facts)).
- Về bộ chọn slot của No-Predict: "No-Predict giữ nguyên bộ chọn slot; bỏ prior không làm baseline mạnh hơn", kèm tỷ lệ
  slot rỗng và độ phủ observed (2026-11-27).
- Mô tả cửa lọc theo chế độ `prob`: ngưỡng θ trên `P(e)` đã calibrate. Ý "không lọc theo độ tin cậy" của spec Propose
  đầu tiên (đã xóa 2026-12-13, còn trong lịch sử git) chỉ đúng với chế độ `llm`.

**Không được viết:**
- Đã chứng minh xử lý được chỗ khuyết ở bất kỳ đâu: phần khuyết nhiều hop chưa kiểm chứng (2026-11-18).
- "any trigger": thí nghiệm chỉ kiểm tra trigger cấu trúc (2026-11-27).
- Hard answer "chỉ đến được qua cạnh bị xóa": sai trên BRINK (2026-11-27).
- Chi phí GNN "không đáng kể": chỉ viết "nhỏ hơn LLM" (2026-12-03).
- Thu thập theo relation path là đóng góp mới (2026-12-14).
- Fan-out luôn tiết kiệm bước, hoặc công riêng của replay và của Predict trong replay (2026-12-16): hiện 5 entity mỗi slot
  không tốn hơn bước, và ablation bỏ cả hai phần cùng lúc.
- "Fan-out phục hồi cạnh bị xóa" (2026-12-14): replay trên `G_inc` không đi qua cạnh gold. Fan-out vẫn đưa được hard
  answer vào `R_t` qua quan hệ khác còn trong `G_inc` (quan hệ ngược chiều trên family, quan hệ song song trên fb15k),
  nên phần Hits@Hard tăng nhờ replay trên `G_inc` đến từ quan hệ dư thừa của BRINK
  ([sự thật về benchmark](experiments.md#benchmark-facts)). Phục hồi cạnh thiếu là phần của GNN, ở cả Propose
  lẫn replay của Collect.

**Quyết định:**
- **Collect fan-out gộp vào đóng góp này (2026-12-14).** Câu hỏi: fan-out theo đường quan hệ có đứng thành một đóng góp
  riêng không, khi thu thập theo relation path không phải ý tưởng mới. Chọn: gộp vào đóng góp này như một thành phần
  thiết kế của Collect; paper còn ba đóng góp; run "không replay" vẫn chạy, làm ablation của thành phần. Bị loại: giữ
  đóng góp riêng dạng thực nghiệm ("gọi tên là nút thắt của agent khám phá từng bước; thu thập theo relation path gỡ
  được"). Lý do: không nhận tính mới của cơ chế thì đóng góp riêng chỉ dựa trên một ablation, dễ bị đọc là áp dụng kỹ
  thuật đã có; khoảng trống của nó chỉ ứng với hai điểm phụ mà paper không đặt làm trục chính. Thay quyết định
  2026-12-13 ("đóng góp 3 chỉ còn fan-out theo đường quan hệ").
- **Predict trong Collect thuộc đóng góp này (2026-12-13).** Câu hỏi: GNN trong replay của Collect
  (`--collect_predict`) là một đóng góp riêng, hay là hệ quả của nguyên tắc Predict luôn chạy. Chọn: hệ quả, nên ghi
  vào claim của đóng góp này. Biến thể tắt `--collect_predict` không đưa vào paper (2026-12-16;
  [lý do](experiments.md#exp-fanout)). Bị loại: giữ "Collect với Predict" làm đóng góp riêng (quyết định
  2026-11-18). Lý do: hệ thống được thiết kế để không giả định vị trí chỗ khuyết, nên một Collect chỉ replay trên
  `G_inc` vi phạm chính nguyên tắc đó; biến thể tắt `--collect_predict` là hệ thống bị cắt một phần, không phải phương
  án thiết kế thay thế. Reviewer sẽ đọc nó là hệ quả hiển nhiên.
- **Lập luận cho Predict luôn chạy (2026-11-18).** Trục chính gồm (1) chỗ thiếu không quan sát được dưới giả định thế
  giới mở, nên trigger nào cũng chỉ là ước lượng thay thế, và trigger của GoG-SP đã thất bại (theo bản thảo: kích hoạt
  12%, Hits@Hard có điều kiện 52.3% so với 19.6%); (2) chuyển cửa lọc từ đầu vào (có gọi hay không) sang đầu ra (ngưỡng
  θ trên `P(e)` đã calibrate; kết quả dự đoán đi vào cùng không gian bằng chứng với cạnh observed, không nhãn). Luận
  điểm hỗ trợ: existence filtering, chi phí GNN thấp.
- **Mô tả Predict khi cấu hình chính gộp observed/predicted không nhãn (2026-11-26).** Câu hỏi: đóng góp 1 mô tả thế nào
  khi cấu hình chính (`--representative_only`) gộp observed và predicted vào một pool, không nhãn. Chọn: viết theo cấu
  hình chính, kết quả dự đoán đi vào cùng không gian bằng chứng, không phân biệt, vì cửa lọc đã ở ngưỡng θ; chế độ gắn
  nhãn observed/predicted là ablation tùy chọn nếu ngân sách cho phép (khi đó mới cần bỏ dòng "corroborate" trong
  `GoG/prompts_v4/examples`). Bị loại: đổi cấu hình chính sang gắn nhãn cho khớp mục 5 của spec, vì phải chạy lại toàn
  bộ và sửa Evidence Policy.
- **Evidence Policy không ảnh hưởng cấu hình chính (kiểm tra 2026-11-26).** Dòng "Prefer to corroborate" chỉ có trong
  `GoG/prompts_v4/examples` (và `ablate_examples.txt`, `examples_no-collect`). Cấu hình chính dùng
  `examples_representative`, không có quy tắc nào về entity predicted; entity observed và predicted được gộp chung một
  pool, rút ngẫu nhiên một đại diện, hiển thị không nhãn. Không cần sửa prompt hay chạy lại.
- **Agent pipeline là đóng góp chính (2026-11-18).** Lý do: gọi Propose–Predict riêng lẻ (không agent) chỉ hoạt động được
  vì BRINK luôn khuyết ở hop 1 tính từ `q_entity`, một giả định đã biết trước. Mục tiêu của agent là xử lý chỗ khuyết ở
  bất kỳ vị trí nào trên đường suy luận. Paper chỉ trình bày agent pipeline. Propose–Predict chạy riêng chỉ xuất hiện
  trong mục đánh giá riêng module (`rd@1`, tỷ lệ hard answer nằm trong các entity dự đoán, ablation prior), kèm câu:
  module được đánh giá tại `q_entity` vì BRINK đặt chỗ khuyết ở hop 1; đây là điều kiện đo, không phải cách hệ thống vận
  hành. Không có bảng QA so pipeline với agent trong thân bài. Số QA đầy đủ của pipeline đưa vào **phụ lục /
  supplementary material**, kèm đoạn giải thích: pipeline chỉ chạy được nhờ biết trước chỗ khuyết ở hop 1 của
  `q_entity`, nên nó là điểm tham chiếu một bước tại hop 1, không phải hệ thống so sánh và không phải cận trên của agent
  (trên fb15k Hits@Hard và ở cả hai dataset F1 của pipeline thấp hơn agent, số ở
  [experiments.md](experiments.md#exp-propose-module)). Thay cho "slide dự phòng" vì đây là paper tạp chí; bỏ chữ "cận
  trên" 2026-12-08.
- **Dữ liệu train GNN trùng cạnh gold (2026-12-08).** Không train lại; chú thích ở mục Predict, số ở
  [experiments.md](experiments.md#gnn-train-overlap).

<a id="contrib-2"></a>
### Đóng góp 2: Propose xác suất, không dùng LLM

**Claim.** Propose xác suất, không dùng LLM: `P(r,d)` kết hợp mức liên quan đến câu hỏi với khả năng bị thiếu về cấu
trúc (relation prior), nhân với `P(e|r,d)` từ GNN; cả hai đều được calibrate.

**Định nghĩa Propose (2026-11-18):** chọn các slot `(r, d)` vừa được câu hỏi cần đến (bi-encoder), vừa có khả năng bị
thiếu ở entity đang xét (relation prior). Propose được gọi tại bất kỳ entity nào agent chọn.

**Motivation (chốt 2026-12-17), theo thứ tự:**
1. *Kết hợp các tín hiệu định lượng thành một xác suất.* Chọn slot cần hai tín hiệu: câu hỏi cần quan hệ nào (cosine của
   bi-encoder) và entity có khả năng thiếu slot nào (relation prior). Cả hai là điểm số, nên cộng được trong `g(s)`,
   calibrate thành `P(r,d)`, rồi nhân với `P(e|r,d)` của GNN để đặt ngưỡng θ trên `P(e)`. LLM được hỏi chọn quan hệ thì
   trả về kết quả định tính (danh sách, không kèm điểm), không có trọng số để nhân tiếp.
2. *Relation prior mang thông tin về chỗ thiếu mà prompt chọn quan hệ của LLM không có.* Bằng chứng:
   [ablation prior](experiments.md#exp-prior).
3. *Không tốn lượt LLM cho mỗi entity được thăm, và tất định.* Đây là lý do phụ: chế độ `llm` cũ tốn hai lượt gọi mỗi
   Propose, nhưng chưa có run `llm` nào ghi trường `cost` để đo mức tiết kiệm.

Câu nháp: "An LLM asked to select relations returns a discrete choice without a score. Such a choice does not combine
directly with quantitative signals, such as the similarity between the question and a relation, the likelihood that a
slot is incomplete, or the link predictor's score. We therefore score slots without the LLM: the first two signals are
combined into a calibrated distribution over slots, which is multiplied by the predictor's distribution over entities
and thresholded at the output."

Nếu reviewer hỏi: (a) lấy điểm từ LLM bằng độ tự tin tự báo hoặc logprob: làm được, nhưng vẫn phải calibrate và tốn lượt
gọi ở mỗi entity; (b) đưa điểm prior vào prompt: làm được, nhưng LLM cân các điểm một cách ngầm và đầu ra vẫn là danh
sách.

**Bằng chứng.** [Đánh giá module Propose xác suất](experiments.md#exp-propose-module);
[Relation prior ba tầng](experiments.md#exp-prior).

**Được viết:**
- Số tuyệt đối của đánh giá module (`rd@1`, tỷ lệ gold slot nằm trong tập slot được chọn, tỷ lệ hard answer nằm trong
  các entity dự đoán) cùng ablation prior ba tầng (2026-12-03). `rd@1` báo như số tuyệt đối, không so với con số 0.56
  của bản thảo cũ (2026-12-07).
- Lợi thế so với LLM chỉ nêu ở dạng tính chất thiết kế: không gọi LLM, tất định, xác suất đã calibrate nên đặt được
  ngưỡng θ ở đầu ra (2026-12-03).
- Prior, câu chữ (2026-12-04, sửa 2026-12-12): "Removing the relation prior lowers Hits@Hard by 7.8 points on
  FB15k-237 and 8.4 points on Wikidata5M. A prior pretrained without benchmark labels recovers 5.6 of the 7.8 points on
  FB15k-237 and all of the loss on Wikidata5M, where it is within 0.2 points of the fine-tuned prior. On Family (12
  relations) the three variants are indistinguishable." Bản cũ ghi "recovers … the full 8.6 points" cạnh mức mất 8.4:
  8.6 là pretrain − noprior, 8.4 là finetune − noprior, nên hai số không cùng một phép trừ. Số ở
  [Relation prior ba tầng](experiments.md#exp-prior). Điều kiện có ích vẫn viết ở dạng mô tả (KG thật, nhiều quan hệ),
  không nhân quả: "lợi ích tăng theo kích thước không gian quan hệ" mới là tương quan giữa ba dataset.
- "most of the prior's gain in hard-answer recovery is obtained without benchmark labels" (fb15k, 2026-12-03).
- Phản biện "khớp với BRINK": nêu thẳng phần đóng góp gắn với nhãn kiểu BRINK là độ chính xác của tập đáp án (F1 của
  finetune hơn pretrain); trên family finetune không hơn pretrain hay noprior, không có dấu hiệu khớp.
- Family: "không thấy khác biệt; loại được chênh lệch lớn hơn khoảng 6–7 điểm" (2026-12-04).

**Không được viết:**
- Propose "phát hiện" chỗ thiếu (2026-11-18).
- "chọn slot chính xác hơn LLM": chưa so trong cùng điều kiện (2026-12-03).
- LLM "không thể" cho điểm số: chỉ viết prompt chọn quan hệ trả về lựa chọn không kèm điểm (2026-12-17). "Độ tự tin LLM
  tự báo thường lệch" chỉ viết khi có citation đã kiểm chứng.
- Propose xác suất "cho phép xử lý nhiều entity cùng lúc": mỗi lượt Propose vẫn chỉ nhận một entity (2026-12-17).
- "finetune bằng pretrain" hay "bằng nhau" ở Hits@Hard trên fb15k: chênh chưa phân biệt được với nhiễu, CI cho phép tới
  khoảng 5 điểm (2026-12-04).
- "prior vô dụng trên family" (2026-12-04).

**Quyết định:**
- Giữ γ = 2 trong cấu hình chính (2026-11-27; lý do ở [experiments.md](experiments.md#exp-propose-module)).
- So `llm` với `prob` hạ xuống ưu tiên thấp (2026-12-03), xem [experiments.md](experiments.md#exp-llm-vs-prob).

<a id="contrib-3"></a>
### Đóng góp 3: mở rộng lên Wikidata5M

**Claim.** Mở rộng lên Wikidata5M (20.5M cạnh) và đánh giá trên cả ba KG của BRINK. Ranh giới khi viết: GNN
One-Shot-Subgraph (Zhou et al., ICLR) là **kế thừa**; phần của tác giả là thay sampler PPR toàn đồ thị bằng **local
push** (thuật toán Andersen et al.), cache dạng compact và giới hạn số node, số cạnh mỗi truy vấn. Bản gốc
`one-shot-subgraph/PPR_sampler.py` không có local push.

Câu claim (sửa 2026-12-08): "local push removes the full-graph PPR precomputation and bounds the subgraph size, with no
loss in prediction quality".

**Bằng chứng.** [Sampler local push so với PPR matrix](experiments.md#exp-sampler) (chất lượng như nhau; subgraph của
matrix bằng 10% số entity; matrix phải tính trước PPR cho mọi entity); kết quả wikidata5m ở
[Predict tắt, theo trigger, luôn chạy](experiments.md#exp-predict); [Hiệu năng và chi phí](experiments.md#exp-efficiency).

**Được viết (2026-12-08):** (1) chất lượng như nhau; (2) sampler matrix không phục vụ được entity chưa tính PPR trước,
nên phải tính trước PPR cho mọi entity, còn local push tính PPR khi entity được hỏi lần đầu và chỉ lưu các entity chạm
tới; (3) subgraph của matrix tăng theo đồ thị, của local push bị chặn.

**Không được viết (2026-12-08):**
- "local push rẻ hơn mỗi truy vấn": sai ở fb15k khi cache sẵn.
- "bộ nhớ/chi phí mỗi truy vấn không phụ thuộc kích thước đồ thị": chi phí PPR của local push tăng từ family lên fb15k.
- "agent đầu tiên chạy trên Wikidata5M-incomplete", trừ khi đã kiểm tra tài liệu (GR-Agent có thể đã chạy).

## Dàn ý theo chương

Khung bài (chốt 2026-11-22) bám theo khung đồng hồ cát thầy đưa trong `docs/paper_structure.md`: Abstract, Introduction
(3 bước), Literature Review, Methodology, Results, Discussion (3 bước), Conclusion, Acknowledgements, References. Dàn ý
chi tiết chốt 2026-11-25. Nếu thầy muốn Experimental Setup thành mục riêng, tách 3.7 ra giữa Methodology và Results.
Acknowledgements và References nằm trong `paper/main.tex`.

### Abstract  file: sections/abstract.tex  [chưa viết]

Mục đích: vấn đề → phương pháp → phát hiện chính → kết luận.

### 1. Introduction  file: sections/introduction.tex  [chưa viết]

Mục đích: ba bước của khung đồng hồ cát.

Ý chính:
- B1 Bối cảnh: agent KGQA; KG thực tế luôn thiếu; IKGQA; BRINK ẩn danh entity.
- B2 Khoảng trống: (a) bù bằng LLM/văn bản ngoài không tin cậy khi ẩn danh; (b) link predictor theo trigger thất bại
  vì chỗ khuyết không quan sát được; (c) GNN toàn đồ thị không mở rộng lên KG lớn; (d) LLM chọn trong các quan hệ đang
  có ở entity, nên một quan hệ bị thiếu hoàn toàn không bao giờ được chọn (cần kiểm citation). Ứng với đóng góp: (a),
  (b) → 1; (d) → 2; (c) → 3.
- B3 Lấp khoảng trống: PCF-Agent, ba đóng góp ([đóng góp 1](#contrib-1) đến [3](#contrib-3)), tóm tắt kết quả, cấu trúc bài.

### 2. Literature Review  file: sections/literature_review.tex  [chưa viết]

Ý chính: 2.1 Agentic KGQA; 2.2 IKGQA và BRINK; 2.3 GNN link prediction, one-shot subgraph, local push PPR; 2.4 LLM kết
hợp GNN; adaptive retrieval.

Còn mở: citation chưa kiểm chứng; chưa có file `.bib`.

### 3. Methodology  file: sections/methodology.tex  [nháp]

Ý chính:
- 3.1 Problem formulation.
- 3.2 Tổng quan PCF-Agent [đóng góp 1].
- 3.3 Propose xác suất [đóng góp 2].
- 3.4 Predict: One-Shot-Subgraph (kế thừa), existence filtering, local push [đóng góp 1, 3]; chú thích dữ liệu train
  GNN trùng cạnh gold.
- 3.5 Collect: fan-out theo đường quan hệ (thành phần thiết kế, trích nguồn) và Predict ở mỗi hop của replay [đóng góp 1].
- 3.6 Finish và prompt.
- 3.7 Thiết kế thực nghiệm: dataset (tập con wd5m), baseline, cấu hình, metric, McNemar/CI95, đo chi phí (giao thức ở
  [experiments.md](experiments.md)). Calibration: một câu ghi rằng calibration fit trên val theo luật chỉ lấy một cạnh
  outgoing.

Còn mở:
- Fallback khi tập đáp án rỗng (một lần gọi LLM không KG) có báo trong Results không: cần đếm số lần fallback mỗi run.
- Đoạn "vì sao Predict luôn chạy" đặt ở Methodology hay Discussion (đoạn này dùng số đếm trên test).
- Cấu hình baseline và LLM của baseline.
- Đếm số câu trùng dữ liệu train GNN trên Wikidata5M, rồi thêm vào chú thích hoặc ghi là chưa kiểm tra.

### 4. Results  file: sections/results.tex  [chưa viết]

Mục đích: chỉ số liệu.

Ý chính (mỗi mục trỏ tới thí nghiệm trong [experiments.md](experiments.md)):
- 4.1 So sánh chính ([link](experiments.md#exp-main)).
- 4.2 Ablation: Predict tắt/trigger/luôn chạy ([link](experiments.md#exp-predict)); Collect fan-out:
  run chính so với bỏ fan-out và với hiện 5 entity mỗi slot ([link](experiments.md#exp-fanout)); LLM so với prob
  ([link](experiments.md#exp-llm-vs-prob), ưu tiên thấp); prior ba tầng ([link](experiments.md#exp-prior)); θ
  ([link](experiments.md#exp-theta)).
- 4.3 Đánh giá riêng module ([link](experiments.md#exp-propose-module)).
- 4.4 Hiệu năng, mở rộng ([link](experiments.md#exp-efficiency), [sampler](experiments.md#exp-sampler)).
- 4.5 LLM thứ hai ([link](experiments.md#exp-second-llm)).
- 4.6 Thống kê trajectory ([phân rã lỗi](experiments.md#exp-errors)).

### 5. Discussion  file: sections/discussion.tex  [chưa viết]

Ý chính:
- B1 Tóm tắt phát hiện, khẳng định chính.
- B2 Vì sao luôn Predict tốt hơn trigger; mức tăng từ đâu (Predict luôn chạy, Collect fan-out); phản biện "khớp với BRINK";
  so với GR-Agent/GoG; phân tích lỗi, ví dụ; ý nghĩa cho việc duy trì KG.
- B3 Hạn chế, hướng phát triển: khuyết nhiều hop chưa kiểm chứng; gold family không đầy đủ; calibration fit trên val;
  một LLM chính; wd5m chỉ dùng tập con; độ phủ subgraph của local push trên wikidata5m
  ([sampler](experiments.md#exp-sampler)); chi phí tệ nhất của Collect fan-out ([prior](experiments.md#exp-prior));
  có thể thêm độ nhạy `max_steps` ([phân rã lỗi](experiments.md#exp-errors)).

### 6. Conclusion  file: sections/conclusion.tex  [chưa viết]

### Supplementary  (tài liệu riêng, chưa tạo)

Ý chính: QA của pipeline không agent; đường cong calibration; prompt; kiểm định thêm của ablation prior nếu reviewer hỏi.

## Còn mở

- Tên chính thức của hệ thống (đang tạm là PCF-Agent).
- Hạn nộp và giới hạn số trang của TKDE (kiểm tra hướng dẫn tác giả).
