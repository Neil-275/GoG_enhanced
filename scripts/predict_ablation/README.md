# Ablation Predict: không Predict / theo trigger / luôn chạy

Script tái tạo thí nghiệm kiểm tra luận điểm "phải gọi GNN ở mọi cặp (quan hệ, hướng) Propose chọn, không chờ phát
hiện chỗ thiếu". Thiết kế, kết quả và cách đọc nằm trong `thesis/decisions.md` (các mục "Biến thể No-Predict",
"Biến thể Predict theo trigger", "Kết quả bảng ba dòng"). Cờ dùng: `--predict_mode {always, trigger, off}` trong
`GoG/GoG.py` (commit `16a113f`). Chạy mọi script từ root repo.

| File | Việc | Cần GPU / LLM |
|---|---|---|
| `check_predict_mode.py` | Kiểm tra cờ không dùng LLM trên family: ba chế độ chọn cùng slot; `trigger` chỉ bỏ GNN ở slot có cạnh observed (Propose và Collect); `off` không dự đoán; `always` khớp code trước khi có cờ và run chính `20261126` | GPU |
| `gnn_determinism.py` | Lệch giữa các lần gọi GNN đến từ đâu (sampler, GPU, CPU) | GPU |
| `trigger_offline.py` | Ước lượng offline trên trajectory run chính: tỷ lệ slot rỗng, số hit đáp án cứng trigger giữ/mất, mức sàn Hits@Hard | không |
| `run_local.sh` | 4 run agent: family và fb15k_237 × trigger / off | GPU + LLM, khoảng 3.5 giờ |
| `run_wd5m_vast.sh` | 4 run agent wikidata5m `test_subset_500` trên vast.ai: chạy lại run chính, off, trigger, tắt `--collect_predict`; đo RAM đỉnh | máy ~64 GB RAM + LLM, khoảng 4 giờ |
| `mcnemar_predict.py` | Bảng chỉ số, chi phí GNN và McNemar exact ghép cặp so với run chính, cả ba KG | không |
| `empty_slots.py` | Tỷ lệ slot rỗng và câu không có đáp án; giải thích vì sao không Predict sụp Hits@Any trên wikidata5m | không |

Log của lần chạy wikidata5m (kèm số đo `time -v`) nằm ở `results/wd5m_vast_logs_20261203/`.
