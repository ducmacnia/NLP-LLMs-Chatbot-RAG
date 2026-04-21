# Giữa kỳ: Xây dựng corpus song ngữ Hán–Việt

## Mục tiêu
Xây dựng kho ngữ liệu song song từ *Đại Nam Nhất Thống Chí* để phục vụ nghiên cứu Hán Nôm, dịch máy và các ứng dụng NLP kế tiếp.

## Pipeline kỹ thuật
1. Thu thập dữ liệu ảnh scan Hán cổ và bản dịch Quốc ngữ.
2. OCR chữ Hán bằng PaddleOCR với tiền xử lý ảnh nâng cao.
3. Làm sạch và chuẩn hóa văn bản tiếng Việt theo dòng/câu.
4. Dóng hàng câu bằng BERTAlign và xuất định dạng có metadata trang/câu.
5. Thống kê và đánh giá chất lượng alignment.

## Dữ liệu đầu ra chính
- `DaiNamNhatThongChi_AlignSents.csv` / `.xlsx`.
- `GoldenCorpus.xlsx` cho đối sánh kiểm thử.
- `ocr_output_all_dn.csv` cho kết quả OCR thô.
- Bộ từ điển `QuocNgu_SinoNom_Dic.xlsx` và `SinoNom_similar_Dic.xlsx`.

## Đánh giá
- Thống kê định lượng corpus.
- Cosine similarity giữa cặp câu Hán–Việt.
- So khớp vị trí với Golden Corpus.
- M.E.D mở rộng dựa trên giao giữa S1 và S2 để nhận diện trường hợp gần đúng.

## Hạn chế hiện tại
- Chất lượng OCR và nhiễu dấu câu ảnh hưởng trực tiếp tới alignment.
- Đặc trưng m-n trong dịch lịch sử làm giảm độ chính xác của các tiêu chí 1-1.
- Cần bổ sung hậu kiểm thủ công theo mẫu để tăng độ tin cậy cho tập huấn luyện.
