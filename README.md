# NLP/LLMs Portfolio: Corpus Hán–Việt và Chatbot Lịch sử

## 1. Mục tiêu dự án
Repo này tổng hợp hai đồ án môn Xử lý ngôn ngữ tự nhiên (NLP):
- Đồ án giữa kỳ: xây dựng và đánh giá kho ngữ liệu song ngữ Hán–Việt từ *Đại Nam Nhất Thống Chí*.
- Đồ án cuối kỳ: xây dựng chatbot hỏi đáp lịch sử tiếng Việt dựa trên kiến trúc Retrieval-Augmented Generation (RAG) với Qwen.

Mục tiêu của repo là chuyển hóa sản phẩm môn học thành hồ sơ kỹ thuật có thể tái sử dụng cho nghiên cứu và ứng tuyển vị trí Data Scientist/NLP Engineer.

## 2. Thành phần chính
- `data/midterm`: dữ liệu OCR, corpus dóng hàng, từ điển hỗ trợ và thống kê giữa kỳ.
- `data/final`: dữ liệu ngữ liệu đầu vào cho chatbot cuối kỳ.
- `notebooks/midterm`: notebook OCR, dóng hàng, thống kê và đánh giá chất lượng corpus.
- `notebooks/final`: notebook xây dựng FAISS, pipeline RAG, đánh giá và thử nghiệm fine-tuning.
- `src/evaluation/evaluate_qwen_rag.py`: script đánh giá mô hình Qwen theo ba chế độ `noctx`, `rag`, `givenctx`.
- `reports`: báo cáo học phần gốc (giữa kỳ, cuối kỳ, đánh giá mô hình).
- `docs`: tài liệu kỹ thuật tóm tắt phương pháp và kết quả.

## 3. Cây thư mục chuẩn hóa
```text
nlp-llm-dainam-portfolio/
├── data/
│   ├── README.md
│   ├── midterm/
│   │   ├── aligned_corpus/
│   │   ├── dictionaries/
│   │   ├── ocr/
│   │   ├── source_texts/
│   │   │   └── samples/
│   │   └── statistics/
│   └── final/
│       ├── knowledge_base/
│       └── samples/
├── notebooks/
│   ├── README.md
│   ├── midterm/
│   │   ├── 01_align_sentences_bertalign.ipynb
│   │   ├── 02_ocr_tieng_han_paddleocr.ipynb
│   │   ├── 03_corpus_statistics.ipynb
│   │   ├── 04_alignment_quality_evaluation.ipynb
│   │   └── 05_med_ocr_evaluation.ipynb
│   └── final/
│       ├── 01_rag_pipeline_qwen.ipynb
│       └── 02_rag_eval_and_finetune.ipynb
├── src/
│   └── evaluation/
├── docs/
├── reports/
├── data_scientist.md
├── requirements.txt
└── .gitignore
```

## 4. Kết quả nổi bật
### 4.1. Đồ án giữa kỳ (xây dựng corpus)
- Tổng cặp dóng hàng ban đầu: `19,898`.
- Cặp không rỗng: `6,653`.
- Tổng ký tự Hán (trên cặp không rỗng): `133,095`.
- Tổng từ tiếng Việt (trên cặp không rỗng): `179,212`.
- Độ dài trung bình: `20.01` ký tự Hán/câu và `26.94` từ Việt/câu.
- Đánh giá tự động theo cosine (ngưỡng 0.5): xấp xỉ `41%` cặp “good alignment”.
- Đánh giá chỉ mục so với Golden Corpus (ngưỡng 0.7): xấp xỉ `27%`.
- Đánh giá M.E.D kết hợp từ điển S1/S2 (theo báo cáo): tỉ lệ gần đúng khoảng `86.8%`.

### 4.2. Đồ án cuối kỳ (chatbot RAG)
- Mô hình: `Qwen/Qwen1.5-1.8B-Chat`.
- Retriever: FAISS + embedding `all-MiniLM-L6-v2`.
- Chế độ đánh giá: `noctx`, `rag`, `givenctx`.
- Chỉ số đánh giá hỗ trợ: EM, Token-F1, ROUGE-L, BLEU-2, Cosine; tùy chọn RAGAS.
- Kết quả thực nghiệm trong báo cáo (15 câu hỏi): Cosine khoảng `0.5713`, Recall@5 khoảng `0.5333`, MRR khoảng `0.5000`.

## 5. Cài đặt nhanh
```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## 6. Chạy đánh giá script cuối kỳ
```bash
python src/evaluation/evaluate_qwen_rag.py \
  --eval_path data/eval.jsonl \
  --mode rag \
  --faiss_dir qwen_vector_db \
  --k 3 \
  --model_id Qwen/Qwen1.5-1.8B-Chat \
  --out_dir outputs
```

## 7. Ghi chú dữ liệu
- Nguồn dữ liệu học thuật xuất phát từ tư liệu *Đại Nam Nhất Thống Chí* và bản dịch chữ Quốc ngữ.
- Repo giữ lại dữ liệu phục vụ mục đích học tập, nghiên cứu và minh chứng năng lực triển khai pipeline NLP/LLM.
- Một số thư mục dữ liệu ở dạng **mẫu đại diện** để repo gọn khi hiển thị trên GitHub; cấu trúc đầy đủ được mô tả trong `data/README.md`.

## 8. Định hướng mở rộng
- Chuẩn hóa `eval_set.jsonl` và công bố cấu hình benchmark ổn định.
- Tách mã notebook thành module Python tái sử dụng.
- Bổ sung reranker, cơ chế abstain có ngưỡng, và đánh giá human-in-the-loop cho chatbot.
