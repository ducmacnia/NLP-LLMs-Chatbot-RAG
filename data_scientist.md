## Bối cảnh
Dự án được triển khai trong học phần Xử lý ngôn ngữ tự nhiên bậc thạc sĩ, với trọng tâm là khai thác tư liệu lịch sử Việt Nam từ *Đại Nam Nhất Thống Chí*. Khối lượng công việc bao phủ trọn vòng đời dữ liệu ngôn ngữ: thu thập, tiền xử lý, xây dựng corpus, đánh giá chất lượng và triển khai hệ thống hỏi đáp dựa trên LLM.

## Vấn đề nghiên cứu
- Làm thế nào để chuyển văn bản Hán cổ và bản dịch tiếng Việt thành corpus song ngữ có thể sử dụng cho các bài toán NLP?
- Làm thế nào để xây dựng chatbot tiếng Việt có khả năng trả lời câu hỏi lịch sử dựa trên bằng chứng truy hồi, thay vì sinh tự do thiếu kiểm soát?

## Thiết kế phương pháp
### 1) Xây dựng kho ngữ liệu song ngữ Hán–Việt (giữa kỳ)
- OCR văn bản Hán bằng PaddleOCR với tiền xử lý ảnh (grayscale, lọc nhiễu, CLAHE, làm sắc nét, xoay ảnh).
- OCR văn bản Việt và chuẩn hóa câu theo trang.
- Dóng hàng câu Hán–Việt bằng BERTAlign trên embedding đa ngữ.
- Đánh giá chất lượng alignment theo ba lớp:
- Cosine similarity trên embedding.
- So khớp vị trí với Golden Corpus.
- Đánh giá M.E.D (Levenshtein) kết hợp từ điển hình dáng tương đồng S1 và từ điển ánh xạ nghĩa S2.

### 2) Xây dựng chatbot RAG lịch sử tiếng Việt (cuối kỳ)
- Tạo pipeline chunking văn bản, embedding và lưu trữ FAISS.
- Tích hợp Qwen1.5-1.8B-Chat bằng Transformers + LangChain.
- Thiết kế prompt có ràng buộc bằng chứng và cơ chế từ chối trả lời khi thiếu ngữ cảnh.
- Xây dựng script đánh giá với ba chế độ `noctx`, `rag`, `givenctx`.
- Đo lường bằng EM, F1, ROUGE-L, BLEU-2, cosine ngữ nghĩa; mở rộng RAGAS cho bối cảnh retrieval.

## Kết quả định lượng tiêu biểu
- Corpus giữa kỳ: 19,898 cặp ban đầu; 6,653 cặp không rỗng; 133,095 ký tự Hán; 179,212 từ Việt.
- Chất lượng alignment: kết quả cosine và golden corpus cho thấy còn dư địa cải thiện, nhưng đã đủ hình thành tập ngữ liệu có cấu trúc để phục vụ nghiên cứu tiếp theo.
- Chatbot cuối kỳ: chỉ số truy hồi ở mức trung bình (Recall@5, MRR, nDCG@5), trong khi phần sinh câu trả lời còn là điểm nghẽn chính theo EM/F1/ROUGE-L.

## Năng lực kỹ thuật thể hiện
- Thiết kế pipeline NLP nhiều giai đoạn từ dữ liệu thô đến đánh giá mô hình.
- Làm việc với dữ liệu ngôn ngữ lịch sử đa hệ chữ (Hán cổ và Quốc ngữ).
- Kết hợp phương pháp cổ điển (MED) và phương pháp hiện đại (Sentence Embedding, RAG, LLM evaluation).
- Xây dựng quy trình thực nghiệm có chỉ số, có so sánh baseline, có phân tích định tính và định lượng.

## Giá trị ứng tuyển
Dự án thể hiện năng lực phù hợp với vai trò Data Scientist định hướng NLP/LLMs: khả năng chuyển bài toán thực tế thành quy trình dữ liệu và mô hình có thể đánh giá được, đồng thời duy trì tư duy nghiên cứu khi làm việc với dữ liệu khó và tài nguyên ngôn ngữ đặc thù.
