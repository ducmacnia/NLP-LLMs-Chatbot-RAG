#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_qwen_rag.py

Script đánh giá mô hình Qwen/Qwen1.5-1.8B-Chat dựa trên pipeline trong notebook TEST (2):
- Hỗ trợ 3 chế độ đánh giá: 
    1. noctx     → Không dùng context (chỉ đưa câu hỏi)
    2. rag       → Truy hồi context từ FAISS
    3. givenctx  → Context đã có sẵn trong bộ dữ liệu đánh giá
- Tính toán các chỉ số: EM, Token-F1, ROUGE-L, BLEU-2, RAGAS (nếu có context)
- Xuất 3 file kết quả:
    + predictions.jsonl → danh sách dự đoán chi tiết
    + report.json        → tổng hợp kết quả đánh giá dạng JSON
    + report.md          → bản Markdown, đưa thẳng vào phụ lục/bài luận
"""

import json
import re
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.llms import HuggingFacePipeline
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS


# ===================== Text utils & metrics =====================
# Các hàm xử lý chuỗi và tính toán chỉ số đánh giá cơ bản

def _norm(s: str) -> str:
    """Chuẩn hóa chuỗi: xóa khoảng trắng thừa, đưa về chữ thường."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def _tokens(s: str) -> List[str]:
    """Tách chuỗi thành danh sách token (theo khoảng trắng)."""
    return _norm(s).split()

def metric_em(pred: str, ref: str) -> int:
    """Exact Match: 1 nếu dự đoán giống hệt câu trả lời chuẩn (sau khi chuẩn hóa), ngược lại 0."""
    return int(_norm(pred) == _norm(ref))

def metric_f1(pred: str, ref: str) -> float:
    """
    Token-level F1: Đo độ trùng khớp giữa các token của câu trả lời dự đoán và câu trả lời chuẩn.
    Precision: tỉ lệ token dự đoán đúng / tổng số token dự đoán.
    Recall: tỉ lệ token dự đoán đúng / tổng số token chuẩn.
    """
    pt, rt = _tokens(pred), _tokens(ref)
    if not pt and not rt: return 1.0
    if not pt or not rt:  return 0.0
    from collections import Counter
    c1, c2 = Counter(pt), Counter(rt)
    overlap = sum((c1 & c2).values())
    if overlap == 0: return 0.0
    precision = overlap / len(pt)
    recall    = overlap / len(rt)
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

def metric_rougeL(pred: str, ref: str) -> float:
    """ROUGE-L: đo độ trùng khớp theo chuỗi con chung dài nhất (Longest Common Subsequence)."""
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return scorer.score(ref, pred)['rougeL'].fmeasure

def metric_bleu2(pred: str, ref: str) -> float:
    """BLEU-2: đo độ trùng khớp n-gram (n=2) giữa dự đoán và câu trả lời chuẩn."""
    return sacrebleu.corpus_bleu([pred], [[ref]], lowercase=True, tokenize="none").score / 100.0


# ===================== RAGAS (optional) =====================
# Các chỉ số nâng cao cho hệ thống RAG (Retrieval-Augmented Generation)

def compute_ragas(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Tính toán các chỉ số RAGAS:
    - faithfulness        → Mức độ trung thực của câu trả lời so với context
    - answer_relevancy    → Mức độ liên quan của câu trả lời với câu hỏi
    - context_precision   → Context có chứa thông tin đúng hay không
    - context_recall      → Context bao phủ đầy đủ thông tin câu trả lời hay không
    """
    try:
        from datasets import Dataset
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from ragas import evaluate as ragas_evaluate
        ds = Dataset.from_list(records)
        res = ragas_evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        return {k: float(res[k]) for k in res}
    except Exception as e:
        print(f"[WARN] RAGAS skipped: {e}")
        return {}


# ===================== Prompt (ChatML-style) =====================
# Prompt mẫu được thiết kế theo format ChatML để tương thích với Qwen

SYSTEM_PROMPT = (
    "Bạn là trợ lý lịch sử tiếng Việt. Trả lời ngắn gọn, chính xác, trung thực theo tư liệu. "
    "Nếu không đủ chứng cứ trong ngữ cảnh, hãy nói 'không đủ thông tin'."
)

TEMPLATE = """<|system|>
{system}
<|user|>
[CÂU HỎI]
{question}

[NGỮ CẢNH THAM CHIẾU]
{context}
<|assistant|>
"""

def build_prompt(question: str, contexts: List[str]) -> str:
    """Tạo prompt hoàn chỉnh từ câu hỏi và danh sách context."""
    ctx = "\n".join(f"- {c.strip()}" for c in contexts) if contexts else ""
    return TEMPLATE.format(system=SYSTEM_PROMPT, question=question.strip(), context=ctx)


# ===================== Inference =====================
@torch.inference_mode()
def generate_answer(gen_pipe, tokenizer, prompt: str, gen_args: dict):
    """
    Sinh câu trả lời từ mô hình:
    - gen_pipe: pipeline text-generation
    - tokenizer: bộ tokenizer của mô hình
    - prompt: chuỗi đầu vào
    - gen_args: tham số sinh (max_new_tokens, temperature, top_p, ...)
    """
    start = time.time()
    out = gen_pipe(
        prompt,
        max_new_tokens=gen_args.get("max_new_tokens", 256),
        do_sample=gen_args.get("do_sample", False),
        temperature=gen_args.get("temperature", 0.2),
        top_p=gen_args.get("top_p", 0.9),
        pad_token_id=tokenizer.eos_token_id,
    )
    latency_ms = (time.time() - start) * 1000
    text = out[0]["generated_text"]
    # Tách lấy phần trả lời sau tag <|assistant|>
    parts = text.split("<|assistant|>")
    ans = parts[-1].strip() if len(parts) >= 2 else text.strip()
    toks_in  = len(tokenizer(prompt)["input_ids"])
    toks_out = len(tokenizer(ans)["input_ids"])
    return ans, latency_ms, toks_in, toks_out


# ===================== Main =====================
def main():
    # ---- Parse tham số dòng lệnh ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_path", type=str, default="data/eval.jsonl", help="Đường dẫn file dữ liệu đánh giá")
    ap.add_argument("--mode", choices=["noctx", "rag", "givenctx"], default="rag",
                    help="Chế độ đánh giá: noctx / rag / givenctx")
    ap.add_argument("--faiss_dir", type=str, default="qwen_vector_db", help="Thư mục chứa FAISS index")
    ap.add_argument("--k", type=int, default=3, help="Số context lấy từ FAISS khi mode=rag")
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen1.5-1.8B-Chat", help="ID model trên HuggingFace")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--out_dir", type=str, default="outputs", help="Thư mục lưu kết quả")
    args = ap.parse_args()

    # ---- Load model từ HuggingFace ----
    use_gpu = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=False, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16 if use_gpu else torch.float32,
        device_map="auto" if use_gpu else None,
        trust_remote_code=True
    )
    gen_pipe = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        device=0 if use_gpu else -1
    )

    # ---- Tải FAISS retriever nếu mode=rag ----
    retriever = None
    if args.mode == "rag":
        emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.load_local(args.faiss_dir, emb, allow_dangerous_deserialization=True)
        retriever = db.as_retriever(search_kwargs={"k": args.k})

    # ---- Đọc file đánh giá ----
    items = [json.loads(l) for l in Path(args.eval_path).read_text(encoding="utf-8").splitlines()]

    # ---- Cấu hình sinh câu trả lời ----
    gen_args = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )

    # Khởi tạo danh sách lưu kết quả
    ems, f1s, rls, bls, lats, tins, touts = [], [], [], [], [], [], []
    preds, ragas_recs = [], []

    # ---- Vòng lặp từng mẫu đánh giá ----
    for ex in items:
        qid = ex.get("id", "")
        q   = ex["question"]
        ref = ex["expected_answer"]

        # Xác định context theo mode
        if args.mode == "givenctx":
            ctx = ex.get("context") or []
        elif args.mode == "rag":
            docs = retriever.get_relevant_documents(q)
            ctx = [d.page_content for d in docs]
        else:
            ctx = []

        # Tạo prompt và sinh câu trả lời
        prompt = build_prompt(q, ctx)
        ans, lat, tin, tout = generate_answer(gen_pipe, tok, prompt, gen_args)

        # Tính các chỉ số
        ems.append(metric_em(ans, ref))
        f1s.append(metric_f1(ans, ref))
        rls.append(metric_rougeL(ans, ref))
        bls.append(metric_bleu2(ans, ref))
        lats.append(lat); tins.append(tin); touts.append(tout)

        # Lưu dự đoán
        preds.append({
            "id": qid, "question": q, "answer": ans, "reference": ref,
            "contexts": ctx, "latency_ms": round(lat, 2), "tokens_in": tin, "tokens_out": tout
        })
        # Nếu có context thì thêm vào danh sách đánh giá RAGAS
        if ctx:
            ragas_recs.append({"question": q, "contexts": ctx, "answer": ans, "ground_truth": ref})

    # ---- Tổng hợp kết quả ----
    report = {
        "setup": {
            "mode": args.mode,
            "model": args.model_id,
            "k": args.k if args.mode == "rag" else None,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "do_sample": args.do_sample,
        },
        "n_samples": len(items),
        "metrics": {
            "EM": float(np.mean(ems)) if ems else None,
            "TokenF1": float(np.mean(f1s)) if f1s else None,
            "ROUGE_L": float(np.mean(rls)) if rls else None,
            "BLEU_2": float(np.mean(bls)) if bls else None,
            "Latency_ms_avg": float(np.mean(lats)) if lats else None,
            "Tokens_in_avg": float(np.mean(tins)) if tins else None,
            "Tokens_out_avg": float(np.mean(touts)) if touts else None,
        }
    }

    # ---- Nếu có context, tính thêm RAGAS ----
    if ragas_recs:
        report["ragas"] = compute_ragas(ragas_recs)

    # ---- Lưu file output ----
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in preds), encoding="utf-8"
    )
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Xuất file report.md để đưa vào phụ lục ----
    md = []
    md.append("### Thiết lập")
    md.append(f"- Chế độ: **{args.mode}**")
    md.append(f"- Model: `{args.model_id}`")
    md.append(f"- k: **{args.k if args.mode=='rag' else 'N/A'}**")
    md.append(f"- max_new_tokens: **{args.max_new_tokens}**, temperature: **{args.temperature}**, top_p: **{args.top_p}**, do_sample: **{args.do_sample}**\n")

    m = report["metrics"]
    md.append("### Kết quả tổng hợp")
    md.append(f"- EM: **{m['EM']:.3f}**")
    md.append(f"- Token-F1: **{m['TokenF1']:.3f}**")
    md.append(f"- ROUGE-L: **{m['ROUGE_L']:.3f}**")
    md.append(f"- BLEU-2: **{m['BLEU_2']:.3f}**")
    md.append(f"- Latency TB: **{m['Latency_ms_avg']:.0f} ms**")
    md.append(f"- Tokens_in_avg: **{m['Tokens_in_avg']:.0f}**, Tokens_out_avg: **{m['Tokens_out_avg']:.0f}**\n")

    if "ragas" in report:
        r = report["ragas"]
        md.append("### Chỉ số RAGAS")
        md.append(" | ".join([f"{k}: **{r[k]:.3f}**" for k in r]))

    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    print("[DONE] Wrote:", out / "predictions.jsonl", "|", out / "report.json", "|", out / "report.md")


if __name__ == "__main__":
    main()