# Cuối kỳ: Chatbot lịch sử tiếng Việt theo kiến trúc RAG

## Mục tiêu
Xây dựng chatbot hỏi đáp trên tư liệu lịch sử chữ Quốc ngữ, ưu tiên trả lời có căn cứ từ ngữ cảnh truy hồi.

## Pipeline kỹ thuật
1. Chia nhỏ ngữ liệu bằng `RecursiveCharacterTextSplitter`.
2. Tạo embedding đoạn văn bằng mô hình Sentence Transformers.
3. Lập chỉ mục FAISS và truy hồi top-k đoạn liên quan.
4. Sinh câu trả lời bằng Qwen1.5-1.8B-Chat qua `transformers` và `LangChain`.
5. Đánh giá theo các chế độ no-context, retrieved-context, provided-context.

## Chỉ số đánh giá áp dụng
- Exact Match, Token-F1, ROUGE-L, BLEU-2.
- Cosine similarity ở mức ngữ nghĩa.
- Recall@k, MRR, nDCG@k cho khối truy hồi.
- Tùy chọn RAGAS: faithfulness, answer relevancy, context precision, context recall.

## Nhận định kỹ thuật
- Truy hồi đạt mức sử dụng được nhưng chưa ổn định ở mọi câu hỏi.
- Khối sinh câu trả lời là nút thắt chính, đặc biệt với câu hỏi cần diễn đạt chính xác theo đáp án chuẩn.
- Cơ chế abstain cần được chuẩn hóa và gắn với ngưỡng độ tin cậy từ retriever.

## Hướng cải tiến
- Tối ưu chunking theo cấu trúc ngữ nghĩa thay vì chỉ theo ký tự.
- Thử reranker và embedding chuyên biệt cho tiếng Việt lịch sử.
- Chuẩn hóa prompt đánh giá và mở rộng tập test có phân tầng độ khó.
