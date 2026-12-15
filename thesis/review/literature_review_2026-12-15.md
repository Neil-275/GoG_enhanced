# Đánh giá tính mới và độ phù hợp với IEEE TKDE

Scoping review, 2026-12-15, phạm vi 2024–2026. Đối tượng: [outline.md](../outline.md), [methodology.tex](../paper/sections/methodology.tex).
Protocol: [protocol.md](protocol.md). Truy vấn và bản ghi thô: `sources/`. Một người sàng lọc (trợ lý AI).

## 1. Kết luận

| Câu hỏi | Đánh giá |
|---|---|
| Đúng phạm vi TKDE? | Có. TKDE đăng nhiều bài LLM + KG trong 2025–2026. |
| Tính mới | Trung bình, thấp hơn mức bản nháp đang gợi ý. Điểm mạnh nhất là bằng chứng thực nghiệm, không phải kiến trúc. |
| Nộp ngay được chưa? | Chưa. Phải xác minh nguồn số baseline trước (mục 5.0), sau đó thêm baseline có huấn luyện. |

Đây là phán đoán từ tài liệu đã đọc, không phải dự báo xác suất được nhận.

## 2. Tìm kiếm

| Nguồn | Kết quả |
|---|---|
| arXiv API | 7 truy vấn |
| OpenAlex | 4 truy vấn, mỗi truy vấn lấy 40 kết quả đầu |
| Crossref, lọc ISSN của TKDE | 4 truy vấn, mỗi truy vấn lấy 30 kết quả đầu |
| Semantic Scholar, DBLP | Lỗi cả hai lần thử (HTTP 429, 202), không đóng góp bản ghi nào |
| Trích dẫn xuôi (OpenAlex) | GoG: 100 bài đầu (bị cắt ở trần một trang); BRINK: 23 bài |
| Web search | Bổ sung: yêu cầu nộp bài TKDE, tiền đề của relation prior |

341 bản ghi từ truy vấn database, 286 sau khi gộp trùng theo tiêu đề. Sàng theo tiêu đề, rồi đọc abstract các bài gần nhất.
Toàn văn: XoG, JCQL, GoG, GLOW, DoM, BRINK, GR-Agent (đọc các đoạn liên quan; số của BRINK và GR-Agent đọc từ hình).
Các bài còn lại chỉ đọc abstract.

## 3. Công trình gần nhất

| Công trình | Bù cạnh thiếu bằng | Ai quyết định hỏi gì | Đánh giá trên | Trùng với paper ở đâu |
|---|---|---|---|---|
| XoG, Findings AACL 2026 [1] | KG embedding (ComplEx) | Thống kê đồng xuất hiện theo kiểu entity đề xuất quan hệ, LLM cắt tỉa | WebQSP, CWQ, BRINK Wikidata5M | Luôn dự đoán, không ngưỡng; prior cấu trúc cho quan hệ thiếu; cùng benchmark |
| JCQL, ACL 2026 [2] | Mô hình KBC, là một action `complete(entity, relation)` | LLM | WebQSP, CWQ với KB 30% và 50% | Agent LLM gọi link predictor |
| El Khatib, CIKM 2025 [3] | Công cụ link prediction | LLM | (đề cương ngắn) | Ý tưởng tích hợp |
| GLOW, EACL 2026 [4] | GNN dự đoán top-k ứng viên đưa vào prompt | Theo câu hỏi | AskGNN, GLOW-Bench | GNN + LLM trên KG khuyết |
| DoM, AAAI 2026 [5] | Văn bản ngoài, tranh luận đa agent | LLM | CWQ, WebQSP, IKGWQ | Cùng bài toán, khác nguồn bù |
| IDLC, EMNLP 2026 [6] | Đa agent huấn luyện bằng RL (theo abstract) | Agent | (chưa đọc) | Cùng bài toán |
| GR-Agent, arXiv 2025 [7] | Đường thay thế trong đồ thị | Agent | BRINK | Baseline đang có |

Dòng nghiên cứu "agent gọi link predictor trên KG khuyết" đã có ít nhất XoG và JCQL được đăng ở hội nghị chính.

## 4. Tính mới theo từng đóng góp

### Agent coi link prediction là bằng chứng ngang hàng

- **Không còn mới:** agent gọi link predictor [2][3]; dự đoán ở mọi quan hệ được chọn, không trigger [1]; gộp ứng viên
  dự đoán với ứng viên quan sát được [1][4].
- **Còn khác:** ngưỡng trên xác suất đã calibrate thay cho LLM cắt tỉa; gọi GNN cả khi replay đường quan hệ trong Collect.
- **Mạnh nhất:** ablation luôn chạy / theo trigger / tắt trên ba KG, và GNN trong Collect (Hits@Hard giảm 18–42 điểm khi
  tắt). Trong các bài đã đọc, chưa thấy bài nào đo riêng chính sách trigger. Đây là phát hiện nên đặt lên đầu.

### Propose xác suất, không dùng LLM

- **Tiền đề chưa được trích:** gợi ý quan hệ còn thiếu từ hồ sơ quan hệ của entity đã có (SchemaTree [8], Recoin [9]);
  bài toán relation set completion [10]; thống kê đồng xuất hiện của XoG [1].
- **Còn khác:** có chiều, kết hợp với độ liên quan câu hỏi, calibrate, nhân với phân bố của GNN; ablation cho thấy bỏ
  prior mất 7.8 điểm (FB15k-237) và 8.4 điểm (Wikidata5M) Hits@Hard. Family không khác biệt.
- **Thiếu:** so với một prior đếm tần suất đơn giản. Không có nó, phản biện sẽ hỏi vì sao cần mạng học. Thí nghiệm này
  rẻ (cấp module, không LLM).

### Mở rộng lên Wikidata5M

- Local push [11] và đẩy PageRank cho GNN [12] đã có; GNN là kế thừa [13]. KGFR (TKDE 2026) cũng giải quyết quy mô bằng
  lan truyền có chọn lọc [14].
- Chất lượng bằng sampler gốc, không rẻ hơn mỗi truy vấn trên FB15k-237, Wikidata5M mới dùng 500/3464 câu.
- Đứng riêng thì yếu. Muốn giữ cần số đo hệ thống (thời gian, RAM, tính trước) ở quy mô Wikidata5M, hiện còn là
  thí nghiệm "sắp làm". Phương án khác: gộp vào Phương pháp và mục hiệu năng.

## 5. Rủi ro phản biện, theo thứ tự nặng

### 5.0 Nguồn số StructGPT, ToG, PoG: phải xác minh trước khi nộp

Bảng 3 của [bản thảo cũ](../ref/GoG_SP.pdf) (trang 21) trùng với số công bố trong bài GR-Agent [7] ở **cả 18 giá trị**:
12 giá trị Hits@Any và F1 đúng từng chữ số (Hình 2), 6 giá trị Hits@Hard đúng bằng HHR × Hits@Any làm tròn (Hình 3).

| Family / FB15k-237 | Hits@Any | Hits@Hard | F1 |
|---|---|---|---|
| StructGPT | 0.50 / 0.43 | 0.06 / 0.06 | 0.33 / 0.35 |
| ToG | 0.52 / 0.36 | 0.04 / 0.08 | 0.23 / 0.15 |
| PoG | 0.54 / 0.43 | 0.03 / 0.09 | 0.33 / 0.16 |

[experiments.md](../experiments.md#exp-main) ghi các số này là "tác giả tự đo" và paper định báo chúng như kết quả tự đo.
Hai lần chạy agent LLM độc lập rất khó trùng cả 18 giá trị. Review này không biết số được lấy thế nào. Cần tìm file dự
đoán từng câu của ba baseline. Nếu không có: trích dẫn GR-Agent là nguồn (cùng gpt-4o-mini, entity ẩn danh), hoặc chạy lại.
Báo số của người khác như số tự đo là lỗi đạo đức công bố.

### 5.1 GR-Agent chạy lại lệch xa số công bố

| GR-Agent | Family Any / Hard / F1 | FB15k-237 Any / Hard / F1 |
|---|---|---|
| Công bố [7] | 0.80 / ≈0.26 / 0.43 | 0.77 / ≈0.28 / 0.45 |
| Chạy lại (experiments.md) | 0.58 / 0.18 / 0.30 | 0.83 / 0.31 / 0.55 |

Trên Family bản chạy lại thấp hơn 22 điểm Hits@Any. Reviewer sẽ đối chiếu với số công bố. Cần giải thích được, hoặc báo cả hai.

### 5.2 Baseline có huấn luyện, và một chỗ hệ thống thua

GNN được train trên đúng các cạnh bị xóa của câu train BRINK, prior được finetune trên đó, nên so sánh cân sức là với
phương pháp có huấn luyện. Số trên KG incomplete, entity ẩn danh, từ BRINK [19]:

| | Family Any / Hard / F1 | FB15k-237 Any / Hard / F1 | Wikidata5M Any / Hard / F1 |
|---|---|---|---|
| RoG | **0.88** / ≈0.26 / 0.55 | 0.62 / ≈0.32 / 0.32 | 0.57 / ≈0.35 / 0.37 |
| GNN-RAG | **0.90** / ≈0.28 / **0.63** | 0.63 / ≈0.33 / 0.33 | 0.59 / ≈0.37 / 0.39 |
| PCF-Agent | 0.86 / 0.69 / 0.56 | 0.93 / 0.70 / 0.73 | 0.82 / 0.74 / 0.73 |

Hits@Hard của RoG, GNN-RAG suy ra từ HHR × Hits@Any. Wikidata5M của paper là tập con 500 câu, của BRINK là toàn bộ test.
Family và FB15k-237 cùng kích thước KG và số câu test (198, 540).

- **Có lợi:** Hits@Hard cao khoảng gấp đôi trên cả ba KG; trên FB15k-237 và Wikidata5M hơn ở mọi metric trong bảng.
- **Bất lợi:** trên Family, GNN-RAG cao hơn ở Hits@Any và F1. Claim "hơn baseline" trên Family chỉ đúng cho Hits@Hard.
- RoG, GNN-RAG là baseline bắt buộc phải có trong bảng chính. Trích số BRINK được nếu kiểm tra dữ liệu và cách chấm khớp.

PCF-Agent vẫn thiếu ablation GNN không dùng nhãn benchmark (prior đã có `pretrain`).

### 5.3 Các rủi ro còn lại

1. **Agent LLM đóng góp gì?** Theo [experiments.md](../experiments.md#exp-propose-module), pipeline một bước không LLM đạt
   Hits@Any / Hits@Hard 0.919 / 0.692 trên Family (agent: 0.864 / 0.687) và 0.967 / 0.631 trên FB15k-237 (agent:
   0.928 / 0.704). Agent hơn rõ ở F1 (0.558 so với 0.466; 0.734 so với 0.566) và Hits@Hard của FB15k-237. Để pipeline ở
   supplementary dễ bị xem là giấu; nên đưa vào thân bài và lập luận bằng F1.
2. **XoG chưa được so sánh.** Đây là công trình gần nhất và dùng cùng benchmark. Không còn là "concurrent preprint".
3. **Chỉ có chỗ khuyết ở hop 1.** Lý do ghi trong outline ("chưa benchmark nào xóa cạnh ở hop sâu hơn") không đúng:
   GoG xóa ngẫu nhiên triple trên đường quan hệ gold của WebQSP và CWQ, không giới hạn hop [15]; XoG, DoM dùng lại [1][5];
   JCQL dùng thiết lập KB 30% và 50% [2].
4. **Một LLM, một lần chạy;** hiệu năng, θ, fan-out, phân rã lỗi còn chưa làm.
5. **Trùng cạnh train/test theo chiều ngược.** Reviewer thường yêu cầu train lại thay vì chấp nhận chú thích.

## 6. Độ phù hợp với TKDE

- **Chủ đề:** phù hợp. Ví dụ đã đăng: KGFR [14], Structure Pruning with LLMs for KGQA [16], Multi-Path Optimization on KG
  [17], Efficient LLM-Based Subgraph Retrieval for Multi-Hop KBQA [18].
- **Giới hạn trang:** các nguồn cũ ghi bài thường 14 trang hai cột, gồm tài liệu tham khảo, vượt thì tính phí. **Chưa xác
  minh được** trên trang chính thức (trang dựng bằng JavaScript); cần mở trang tác giả TKDE trước khi nộp.
- **Góc nên nhấn với TKDE:** xử lý dữ liệu thiếu và quy mô. Góc này cần mục hiệu năng hoàn chỉnh.

## 7. Việc nên làm

Xếp theo giá trị so với chi phí.

0. **Xác minh nguồn số StructGPT, ToG, PoG (mục 5.0) và khoảng lệch của GR-Agent (mục 5.1).**
1. Sửa câu chữ (không cần chạy gì):
   - `references.bib`: XoG là Findings of IJCNLP-AACL 2026, trang 1962–1975; sửa "concurrent preprint" trong
     Literature Review.
   - Thêm JCQL, SchemaTree, Recoin, relation set completion, IDLC.
   - Introduction còn liệt kê bốn đóng góp, outline đã còn ba.
   - Bỏ lý do sai về benchmark multi-hop trong outline.
   - Methodology 3.2 viết "any trigger computed from G_inc"; outline cấm viết rộng quá trigger cấu trúc.
2. So prior học với prior đếm tần suất / đồng xuất hiện (cấp module, rẻ).
3. Train GNN chỉ trên `G_inc`, không dùng cạnh bị xóa của câu train (đồng thời hết trùng cạnh train/test). Nếu kết quả
   tụt mạnh, claim phải đổi thành "hệ thống có giám sát".
4. Thêm RoG và GNN-RAG vào bảng chính (mục 5.2), trên cả ba KG.
5. Chạy XoG và hệ thống này trong cùng thiết lập trên Wikidata5M (XoG cần kiểu entity, Family và FB15k-237 của BRINK
   có thể không có).
6. Thêm một benchmark khuyết nhiều hop (CWQ/WebQSP incomplete). Tốn nhất, nhưng tăng tính mới nhiều nhất.
7. Các thí nghiệm đã định: LLM thứ hai, hiệu năng, fan-out, θ.

**Câu chuyện đề xuất:** "Chỗ khuyết không quan sát được, nên quyết định gọi link predictor bằng trigger là sai; đây là
bằng chứng trên ba KG, và cách thay thế là lọc ở đầu ra." Các thành phần còn lại phục vụ câu này.

## 8. Giới hạn của review này

- Không phải systematic review: một người sàng, không PRISMA, nhiều truy vấn chỉ lấy trang kết quả đầu.
- Số của BRINK và GR-Agent đọc từ nhãn trên hình của bản arXiv (BRINK v4), chưa đối chiếu bản EACL.
- `results/` và `data_for_LP/` không có trên máy này, nên số của hệ thống lấy từ experiments.md, chưa kiểm lại từ file run.

## Tài liệu

1. El Khatib, Difallah. Explore-over-Graph. Findings IJCNLP-AACL 2026. https://doi.org/10.18653/2026.findings-aacl.98
2. Liu et al. Joint Knowledge Base Completion and Question Answering by Combining LLMs and SLMs. ACL 2026.
   https://doi.org/10.18653/v1/2026.acl-long.1704
3. El Khatib. Reasoning over Incomplete Knowledge Graphs. CIKM 2025. https://doi.org/10.1145/3746252.3761657
4. Abdallah et al. Leveraging LLM-GNN Integration for Open-World QA over KGs. EACL 2026. https://arxiv.org/abs/2604.13979
5. Liu et al. Debate over Mixed-Knowledge. AAAI 2026. https://doi.org/10.1609/aaai.v40i18.38559
6. Liu et al. Beyond Passive Debate: Intent-Driven Multi-Agent Deliberation under Incomplete KGs. EMNLP 2026.
   https://doi.org/10.18653/2026.emnlp-main.850
7. Zhou et al. GR-Agent. https://arxiv.org/abs/2512.14766
8. Gleim et al. SchemaTree: Maximum-Likelihood Property Recommendation for Wikidata. ESWC 2020.
   https://doi.org/10.1007/978-3-030-49461-2_11
9. Balaraman, Razniewski, Nutt. Recoin: Relative Completeness in Wikidata. WWW Companion 2018.
   https://doi.org/10.1145/3184558.3191641
10. Zheng et al. Beyond Triplet Plausibility: Relation Set Completion in KGs. arXiv 2026. https://arxiv.org/abs/2606.29860
11. Andersen, Chung, Lang. Local Graph Partitioning using PageRank Vectors. FOCS 2006.
    https://doi.org/10.1109/FOCS.2006.44
12. Bojchevski et al. Scaling GNNs with Approximate PageRank. KDD 2020. https://doi.org/10.1145/3394486.3403296
13. Zhou et al. Less is More: One-shot Subgraph Reasoning. ICLR 2024. https://arxiv.org/abs/2403.10231
14. KGFR: A Foundation Retriever for Generalized KGQA. IEEE TKDE 2026. https://doi.org/10.1109/TKDE.2026.3712877
15. Xu et al. Generate-on-Graph. EMNLP 2024. https://arxiv.org/abs/2404.14741
16. Structure Pruning With LLMs for KGQA. IEEE TKDE 2026. https://doi.org/10.1109/TKDE.2026.3722671
17. Enhancing LLM Reasoning via Multi-Path Optimization on KG. IEEE TKDE 2026.
    https://doi.org/10.1109/TKDE.2026.3682046
18. Efficient LLM-Based Subgraph Retrieval for Multi-Hop KBQA. IEEE TKDE 2026.
    https://doi.org/10.1109/TKDE.2026.3679080
19. Zhou et al. What Breaks Knowledge Graph based RAG? EACL 2026. https://doi.org/10.18653/v1/2026.eacl-long.114
    (số đọc từ https://arxiv.org/abs/2508.08344)
