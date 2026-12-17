"""규정 문서 검색 + LLM 설명 (C3). 수업 코드 기반: ai_cls_24-2_RAG_App_main.py 의 LangChain + FAISS + HuggingFaceEmbeddings 구조와
ai_cls_23-2_LLM_App_main.py 의 유료(OpenAI)/무료(로컬) LLM 전환 구조를 따르고, 본 과제에 맞게 직접 다시 작성.

- 문서: data/regulations/*.md 를 문단 단위 Document 로 (숫자, 사실 조회는 코드가 담당).
- 검색기(RETRIEVER): "faiss"(기본, 수업과 같은 FAISS 벡터 검색) 또는 "bm25"(어휘 검색, rank_bm25 필요).
- LLM(LLM_PROVIDER): "openai"(유료, OPENAI_API_KEY) 또는 "local"(무료, OpenAI 호환 서버: vLLM, Ollama 등 LOCAL_LLM_BASE_URL).
  둘 다 langchain_openai.ChatOpenAI 하나로 호출한다. 설정이 없으면 LLM 설명 없이 문단만 반환.
- 거절 규칙: 검색 점수가 기준 미만이면 LLM 을 부르지 않고 NOT_FOUND_MESSAGE. LLM 도 문단에 답이 없으면 같은 문장으로 답하게 지시.
"""
import json
import os
import re

from dotenv import load_dotenv

load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG_DIR = os.path.join(ROOT, "data", "regulations")
NOT_FOUND_MESSAGE = "근거 없음"
REFUSAL = NOT_FOUND_MESSAGE

RETRIEVER = os.getenv("RETRIEVER", "faiss")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")   # 규정 문서가 영어라 소형 영어 임베딩. 수업 예제는 BAAI/bge-m3
FAISS_MAX_DISTANCE = float(os.getenv("FAISS_MAX_DISTANCE", "0.58"))  # 정규화 임베딩 L2 거리(관련도 0.71). 이보다 멀면 근거 없음.
# 골든 Q&A 답 있는 19문항 최저 관련도 0.746, 주제 밖 질문(주차, 면허, 서울) 최고 0.686 사이. 0.9 는 거의 모든 질문이 통과해 거절을 LLM 에만 맡겼다
BM25_MIN_SCORE = float(os.getenv("BM25_MIN_SCORE", "1.0"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "")          # openai | local | ""(미사용)
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")  # Ollama 기본값
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama3.2:1b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))  # 초. 넘으면 LLM 설명 없이 근거 문단만 (요청이 무한정 걸리지 않게)

SYSTEM_BASE = ("You assist NYC 311 service-request staff. Answer ONLY from the provided passages and cite passage ids in brackets. "
               f"If the passages do not contain the answer, reply exactly: {NOT_FOUND_MESSAGE}. ")
SYSTEM_MESSAGE = {"en": SYSTEM_BASE + "Answer in English, at most 3 sentences.",
                  "ko": SYSTEM_BASE + "Answer in Korean (한국어), at most 3 sentences. Keep agency names, numbers and deadlines exactly as in the passages."}


def tok(s):
    return re.findall(r"[a-z0-9]+|[가-힣]+", s.lower())


def load_documents(reg_dir=REG_DIR):
    from langchain_core.documents import Document
    docs = []
    for fn in sorted(os.listdir(reg_dir)) if os.path.isdir(reg_dir) else []:
        if not fn.endswith((".md", ".txt")) or fn.startswith("._"):
            continue
        text = open(os.path.join(reg_dir, fn), encoding="utf-8").read()
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 40 and not p.startswith("# 출처")]
        docs += [Document(page_content=p, metadata={"id": f"{fn}#{i}", "source": fn}) for i, p in enumerate(paras)]
    return docs


class Regulations:
    """규정 문단 검색기. search(q, k) -> [{id, source, text, score}] (score 는 클수록 관련)."""

    def __init__(self, reg_dir=REG_DIR, retriever=RETRIEVER):
        self.docs = load_documents(reg_dir)
        self.mode = retriever
        if self.mode == "faiss" and self.docs:
            from langchain_community.vectorstores import FAISS
            from langchain_huggingface import HuggingFaceEmbeddings
            embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})
            self.store = FAISS.from_documents(self.docs, embedder)
        elif self.mode == "bm25" and self.docs:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi([tok(d.page_content) for d in self.docs])

    def search(self, q, k=3):
        if not self.docs:
            return []
        if self.mode == "faiss":
            hits = self.store.similarity_search_with_score(q, k=k)  # (Document, L2 distance)
            return [{**d.metadata, "text": d.page_content, "score": round(float(1 - dist / 2), 3)} for d, dist in hits if dist <= FAISS_MAX_DISTANCE]
        import numpy as np
        sc = self.bm25.get_scores(tok(q)); idx = np.argsort(-sc)[:k]
        return [{**self.docs[i].metadata, "text": self.docs[i].page_content, "score": round(float(sc[i]), 2)} for i in idx if sc[i] >= BM25_MIN_SCORE]


def make_llm():
    """유료(OpenAI) / 무료(로컬 OpenAI 호환) 전환. 설정 없으면 None."""
    from langchain_openai import ChatOpenAI
    if LLM_PROVIDER == "openai" and os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=OPENAI_MODEL, temperature=0, max_tokens=256, timeout=LLM_TIMEOUT, max_retries=1)
    if LLM_PROVIDER == "local":
        return ChatOpenAI(model=LOCAL_LLM_MODEL, base_url=LOCAL_LLM_BASE_URL, api_key=os.getenv("LOCAL_LLM_API_KEY", "EMPTY"), temperature=0, max_tokens=256,
                          timeout=LLM_TIMEOUT, max_retries=1)
    return None


_LLM = None


def llm():
    global _LLM
    if _LLM is None and LLM_PROVIDER:
        _LLM = make_llm()
    return _LLM


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
def chat(system, user, max_tokens=None):
    from langchain_core.messages import HumanMessage, SystemMessage
    model = llm()
    if max_tokens is not None:
        model = model.bind(max_tokens=max_tokens)
    return strip_think(model.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content)


def parse_complaint(text, descriptors, now_iso):
    """자연어 민원 문장을 LLM으로 구조화(유형·자치구·ZIP·시간·규정 질문)해 JSON dict 반환."""
    if not llm():
        raise RuntimeError("LLM이 연결되지 않았습니다. .env의 LLM_PROVIDER 설정을 확인하세요.")
    desc_list = ", ".join(descriptors)
    system = (
        "You are an NYC 311 street-condition intake parser. "
        "Extract structured fields from the citizen's free-text complaint (Korean or English) and return ONLY a valid JSON object (no markdown, no explanation).\n"
        f"Allowed trained descriptors: [{desc_list}].\n"
        "Rules:\n"
        "- descriptor: pick the closest allowed descriptor if this is a street/road condition issue. "
        "If it is clearly NOT a street condition issue (e.g., graffiti, noise, trash, parking), output a short English label like 'Graffiti' or 'Noise' so downstream validation rejects it.\n"
        "- borough: MUST be one of ['BROOKLYN', 'BRONX', 'MANHATTAN', 'QUEENS', 'STATEN ISLAND']. "
        "Map Korean names (브루클린->BROOKLYN, 브롱크스->BRONX, 맨해튼->MANHATTAN, 퀸즈->QUEENS, 스태튼아일랜드->STATEN ISLAND) or infer from ZIP (100-102 MANHATTAN, 103 STATEN ISLAND, 104 BRONX, 112 BROOKLYN, 111/113/114/116 QUEENS). Default 'MANHATTAN' if unknown.\n"
        "- incident_zip: 5-digit ZIP string if present, else ''.\n"
        "- community_board: string like '12 BRONX' if mentioned, else ''.\n"
        "- open_data_channel_type: one of ['ONLINE', 'PHONE', 'MOBILE', 'UNKNOWN'], default 'ONLINE'.\n"
        f"- created_date: ISO-8601 'YYYY-MM-DDTHH:MM:SS', default '{now_iso}' unless a specific date/time is mentioned.\n"
        "- agency: default 'DOT'.\n"
        "- question: concise English question for searching NYC 311/DOT road regulations based on what the user asked or reported.\n"
        "- summary_ko: 1-sentence Korean summary of the complaint."
    )
    raw = chat(system, text.strip(), max_tokens=400)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        raise ValueError(f"LLM 응답에서 JSON을 찾지 못했습니다: {raw[:120]}")
    data = json.loads(m.group(0))
    borough = str(data.get("borough") or "MANHATTAN").upper().strip()
    if borough not in {"BROOKLYN", "BRONX", "MANHATTAN", "QUEENS", "STATEN ISLAND"}:
        borough = "MANHATTAN"
    channel = str(data.get("open_data_channel_type") or "ONLINE").upper().strip()
    if channel not in {"ONLINE", "PHONE", "MOBILE", "UNKNOWN"}:
        channel = "ONLINE"
    return {
        "descriptor": str(data.get("descriptor") or "Pothole").strip(),
        "borough": borough,
        "incident_zip": re.sub(r"[^0-9]", "", str(data.get("incident_zip") or ""))[:5],
        "community_board": str(data.get("community_board") or "").strip(),
        "open_data_channel_type": channel,
        "created_date": str(data.get("created_date") or now_iso).strip(),
        "agency": str(data.get("agency") or "DOT").strip() or "DOT",
        "question": str(data.get("question") or "").strip(),
        "summary_ko": str(data.get("summary_ko") or "").strip(),
    }


def parse_complaint_fallback(text, now_iso):
    """LLM 미연결/오류 시에도 민원 접수가 실패하지 않도록 규칙 기반으로 핵심 항목을 추출."""
    t = text.strip()
    low = t.lower()

    desc_rules = [
        (["낙서", "그래피티", "graffiti"], "Graffiti"),
        (["함몰", "꺼졌", "꺼짐", "싱크홀", "cave-in", "cave in"], "Cave-in"),
        (["시설물", "맨홀", "배수구", "hardware"], "Defective Hardware"),
        (["공사", "차단", "방호벽", "굴착", "construction", "blocked"], "Blocked - Construction"),
        (["보수 불량", "보수한", "다시 깨", "failed street repair", "failed repair"], "Failed Street Repair"),
        (["철판", "소음", "plate"], "Plate Condition - Noisy"),
        (["균열", "거칠", "패임", "cracked", "rough", "pitted"], "Rough, Pitted or Cracked Roads"),
        (["포트홀", "구멍", "pothole"], "Pothole"),
    ]
    descriptor = "Pothole"
    for kws, label in desc_rules:
        if any(k in low for k in kws):
            descriptor = label
            break

    z = re.search(r"\b(\d{5})\b", t)
    incident_zip = z.group(1) if z else ""

    borough = ""
    for kws, b in [
        (["브롱크스", "bronx"], "BRONX"),
        (["브루클린", "brooklyn"], "BROOKLYN"),
        (["맨해튼", "맨하탄", "manhattan"], "MANHATTAN"),
        (["퀸즈", "queens"], "QUEENS"),
        (["스태튼", "staten"], "STATEN ISLAND"),
    ]:
        if any(k in low for k in kws):
            borough = b
            break
    if not borough and incident_zip:
        p3 = incident_zip[:3]
        if p3 in ("100", "101", "102"):
            borough = "MANHATTAN"
        elif p3 == "103":
            borough = "STATEN ISLAND"
        elif p3 == "104":
            borough = "BRONX"
        elif p3 == "112":
            borough = "BROOKLYN"
        elif p3 in ("111", "113", "114", "116"):
            borough = "QUEENS"
    borough = borough or "MANHATTAN"

    channel = "ONLINE"
    if any(k in low for k in ["전화", "phone", "call"]):
        channel = "PHONE"
    elif any(k in low for k in ["모바일", "앱", "mobile", "app"]):
        channel = "MOBILE"

    q_rules = [
        (["감사원", "배상 청구", "손해배상", "comptroller", "claim"], "Within how many days must a notice of claim be served on the Comptroller?"),
        (["서면 통지", "소송", "written notice", "sued"], "What written notice is required before the city can be sued for a street defect?"),
        (["방호벽", "굴착", "미보호", "unprotected", "opening"], "What should I do about an unprotected street opening?"),
        (["함몰", "어느 기관", "담당 기관", "cave-in", "cave in"], "Who repairs a cave-in and within how many days is the responsible agency identified?"),
        (["포트홀", "며칠", "보수 기한", "pothole"], "How many days does DOT take to fill most potholes?"),
    ]
    question = ""
    for kws, q in q_rules:
        if any(k in low for k in kws):
            question = q
            break

    summary_ko = t if len(t) <= 60 else t[:57] + "..."
    return {
        "descriptor": descriptor,
        "borough": borough,
        "incident_zip": incident_zip,
        "community_board": "",
        "open_data_channel_type": channel,
        "created_date": now_iso,
        "agency": "DOT",
        "question": question,
        "summary_ko": summary_ko,
    }


def explain(question, passages, lang="en"):
    """근거 문단 기반 설명 (lang: en | ko). LLM 미설정이면 None, 장애면 짧은 표시 문자열 (서비스는 계속)."""
    if not llm():
        return None
    ctx = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    try:
        return chat(SYSTEM_MESSAGE.get(lang, SYSTEM_MESSAGE["en"]), f"[Passages]\n{ctx}\n\n[Question]\n{question.strip()}")
    except Exception as e:
        return f"(LLM 설명 생략: {type(e).__name__})"


def llm_only(question):
    """기준선: 문서 없이 LLM 단독 (평가용)."""
    return chat("You assist NYC 311 service-request staff. Answer in English in at most 3 sentences. "
                f"If you do not know, reply exactly: {NOT_FOUND_MESSAGE}", question)


def provider_info():
    return {"provider": LLM_PROVIDER or None, "model": (OPENAI_MODEL if LLM_PROVIDER == "openai" else LOCAL_LLM_MODEL if LLM_PROVIDER == "local" else None),
            "retriever": RETRIEVER, "embed_model": EMBED_MODEL if RETRIEVER == "faiss" else None}
