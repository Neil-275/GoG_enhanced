# Quy ước cho paper

Quy ước khi viết paper và khi ghi chép, trình bày thí nghiệm trong `thesis/`. Quy ước chung cho mọi việc trong repo nằm
ở phần Conventions của `CLAUDE.md`.

## Viết paper

- Viết bằng tiếng Anh, theo template IEEE journal (`paper/main.tex`). Ghi chú trong `thesis/*.md` viết bằng tiếng Việt.
- Mọi số trong paper truy được về một run trong [experiments.md](experiments.md) (timestamp, commit, script).
- Kiểm chứng mỗi citation (tác giả, năm, venue, nội dung được dẫn) trước khi đưa vào bài.
- Claim về chênh lệch nhỏ hoặc "không khác biệt" viết ở dạng mô tả, kèm p McNemar; mức kiểm định của paper ghi ở
  [experiments.md](experiments.md#proto-stats).
- Câu chữ của claim chỉ ghi ở [outline.md](outline.md); khi đổi câu chữ, sửa ở đó.
- Chữ "luận văn" trong ghi chú cũ (lịch sử git của `experiments.md`) nghĩa là bài paper này.

## Trình bày và ghi chép

- Trình bày từng thí nghiệm một, rồi chờ người dùng chốt trước khi sang thí nghiệm kế tiếp. Sau khi chốt, ghi quyết
  định vào [experiments.md](experiments.md) theo khuôn của file đó.
- Khi trình bày, viết đầy đủ bằng lời: luận điểm nào của paper đang được kiểm tra, đo đại lượng gì, vì sao, và kết quả
  theo mỗi hướng ủng hộ hay bác luận điểm ra sao; kèm bằng chứng đang có, chi phí (thời gian, token, GPU), đề xuất
  giữ/bỏ. Gọi điểm yếu, đóng góp và mục bằng tên mô tả của chúng (như "đóng góp Propose xác suất"), thay cho mã viết tắt
  kiểu W1, C1 hay ký hiệu §.
- Ghi mỗi quyết định gồm: câu hỏi, phương án chọn, phương án bị loại và lý do, ngày. Viết lại nội dung câu hỏi ngay trong
  ghi chép, thay cho số hiệu câu hỏi của phiên hỏi đáp: số hiệu không còn nghĩa khi đọc lại sau phiên đó.
- Khi một ý trở nên lỗi thời, thay nó bằng ý đúng hiện tại; ý cũ vẫn còn trong lịch sử git.
