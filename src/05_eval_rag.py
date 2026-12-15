"""규정 안내(F2) 평가: 골든 Q&A 22문항 (답 있는 19 + 근거 없어야 하는 3). 코드 출처: 직접 작성.

지표 M2: ① 검색 적중률 = 기대 출처 문서가 상위 3 문단에 있는 비율 ② 답변 정확률 = 답에 핵심어가 있고, 근거 없는 질문에는 "근거 없음"으로 거절한 비율
기준선: LLM 단독(문서 없이). LLM 설정(.env 의 LLM_PROVIDER)이 없으면 검색 지표만 계산.
검색기는 RETRIEVER 환경변수(faiss | bm25)로 고른다. 두 번 돌려 비교할 수 있다.

사용: RETRIEVER=faiss LLM_PROVIDER=local LOCAL_LLM_BASE_URL=http://localhost:8533/v1 LOCAL_LLM_MODEL=... python src/05_eval_rag.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from api import rag  # noqa: E402


def hit(answer, kws):
    a = (answer or "").lower()
    return all(k.lower() in a for k in kws)


def main():
    qa = json.load(open(os.path.join(rag.ROOT, "data", "golden_qa.json"), encoding="utf-8"))
    R = rag.Regulations(); use_llm = rag.llm() is not None
    rows = []
    for q in qa:
        t0 = time.time(); ps = R.search(q["question"]); t_search = time.time() - t0
        retrieved = (q["source"] in [p["source"] for p in ps]) if q["source"] else True
        ctx_hit = any(hit(p["text"], q["keywords"]) for p in ps) if q["answerable"] else None
        row = {"id": q["id"], "answerable": q["answerable"], "retrieved_expected": retrieved, "keywords_in_passages": ctx_hit, "n_passages": len(ps), "t_search_ms": round(t_search * 1000, 1)}
        if use_llm:
            t1 = time.time(); ans = rag.explain(q["question"], ps) if ps else rag.NOT_FOUND_MESSAGE; row["t_llm_ms"] = round((time.time() - t1) * 1000)
            base = rag.llm_only(q["question"])
            refused = rag.NOT_FOUND_MESSAGE in ans
            row.update({"rag_answer": ans, "llm_only_answer": base,
                        "rag_correct": (hit(ans, q["keywords"]) and not refused) if q["answerable"] else refused,
                        "llm_only_correct": hit(base, q["keywords"]) if q["answerable"] else (rag.NOT_FOUND_MESSAGE in base),
                        "rag_cited": "[" in ans})
        rows.append(row)
    n_ans = sum(1 for r in rows if r["answerable"]); n_un = len(rows) - n_ans
    summary = {"retriever": R.mode, "llm": rag.provider_info(), "n": len(rows), "answerable": n_ans, "unanswerable": n_un,
               "retrieval_hit_rate": round(sum(r["retrieved_expected"] for r in rows if r["answerable"]) / n_ans, 3),
               "keywords_in_top3_rate": round(sum(bool(r["keywords_in_passages"]) for r in rows if r["answerable"]) / n_ans, 3),
               "unanswerable_no_passages": round(sum(r["n_passages"] == 0 for r in rows if not r["answerable"]) / max(1, n_un), 3),
               "avg_search_ms": round(sum(r["t_search_ms"] for r in rows) / len(rows), 1)}
    if use_llm:
        summary.update({"rag_accuracy": round(sum(r["rag_correct"] for r in rows) / len(rows), 3),
                        "llm_only_accuracy": round(sum(r["llm_only_correct"] for r in rows) / len(rows), 3),
                        "rag_refusal_on_unanswerable": round(sum(r["rag_correct"] for r in rows if not r["answerable"]) / max(1, n_un), 3),
                        "llm_only_refusal_on_unanswerable": round(sum(r["llm_only_correct"] for r in rows if not r["answerable"]) / max(1, n_un), 3),
                        "rag_answers_with_citation": round(sum(r["rag_cited"] for r in rows if r["answerable"]) / n_ans, 3),
                        "avg_llm_ms": round(sum(r["t_llm_ms"] for r in rows) / len(rows))})
    out = os.path.join(rag.ROOT, "models", f"rag_eval_{R.mode}.json")
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for r in rows:
        if use_llm and not r["rag_correct"]:
            print(" 틀림:", r["id"], (r["rag_answer"] or "")[:120])


if __name__ == "__main__":
    main()
