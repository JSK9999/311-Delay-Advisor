"""민원 처리 지연 예측 지원 API (FastAPI). 수업 코드 기반: ai_cls_23-2_LLM_App_main.py(FastAPI + pydantic 요청 모델, CORS)와
ai_cls_24-2_RAG_App_main.py(RAG 엔드포인트, NOT_FOUND 처리, SQLAlchemy DB) 구조를 따르고 본 과제에 맞게 직접 작성.

엔드포인트 (추적표 ID)
- POST /predict   [F1] 접수 정보 → 예상 처리 일수, 지연(7일 초과) 확률, 등급, 영향 변수. 숫자는 전부 코드(XGBoost)가 계산. 학습에 없는 유형은 422 거절.
- POST /ask       [F2] 담당자 질문 → 규정 문단 검색(FAISS/BM25) + LLM 설명. 근거 없으면 "근거 없음".
- POST /advise    [F1+F2] 신규 민원 → 예측 + 규정 안내 결합. confirmed=false 로 반환.
- POST /confirm   [C5] 담당자 확인 기록 저장 (SQLite 기본, DB_URL 로 MariaDB 가능). 확인 전에는 어떤 조치도 자동 실행되지 않음.
- GET  /confirmations, GET /health
- GET  /categories [C6] 민원인 창구 유형 목록(한영 병기, 과거 처리 일수 중앙값)
- [C6] 통합 접수함 (D1 목록 하나): 311 접수 민원(api/static/samples.json 을 시작 때 등록), 담당자 직접 접수(POST /complaints),
  민원인 창구에서 AI 가 근거 없음으로 답하지 못한 글이 모두 같은 표(escalations)에 들어간다.
  모든 건에 유사 부서 후보 + 배정 메모, 민원인 안내 초안(api/routing.py). AI 는 추천만, 배정은 담당자.
  POST /intake (민원 접수 페이지: LLM 구조화 후 등록), GET /submissions (이전 버전 호환),
  GET /escalations, GET /escalations/{id}, GET /escalations.csv, POST /complaints,
  POST /escalations/{id}/assign (담당자가 부서 배정), POST /escalations/{id}/dept (부서 수용, 반려), POST /escalations/{id}/answer

실행: uvicorn api.main:app --port 8080   (.env 에 LLM_PROVIDER 등. 없으면 LLM 설명 없이 문단만)
"""
import csv
import io
import json
import os
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import Session, declarative_base

from api.rag import NOT_FOUND_MESSAGE, Regulations, explain as llm_explain, parse_complaint, parse_complaint_fallback, provider_info
from api.routing import ASK_AGAIN, DEPT_BY_KEY, guess_borough, guess_category, recommend

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "delay_model.joblib")
DB_URL = (os.getenv("DB_URL") or "").strip().strip("'\"") or f"sqlite:///{os.path.join(ROOT, 'data', 'confirmations.db')}"  # .env 에 DB_URL= 로 비워 두면 SQLite  # 수업 MariaDB: mysql+pymysql://manager:...@localhost:53301/sql_db
RISK_LEVELS = [(0.5, "high"), (0.25, "medium"), (0.0, "low")]

app = FastAPI(title="311 민원 처리 지연 예측 지원", version="0.2", description="AI 는 예측과 근거만, 판단은 담당자")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")), name="static")

M = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
REGS = Regulations()

# ---------- C5 담당자 확인 기록 (코드, DB 단계) ----------
Base = declarative_base()


class Confirmation(Base):
    __tablename__ = "confirmations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.now)
    descriptor = Column(String(64)); borough = Column(String(32)); incident_zip = Column(String(8))
    delay_probability = Column(Float); risk_level = Column(String(8))
    decision = Column(String(16))          # accept | override
    staff_note = Column(Text, default="")
    payload = Column(Text)                 # /advise 응답 원문


# ---------- C6 통합 접수함: 모든 민원 (코드, DB 단계). 표 이름은 이전 버전 DB 호환을 위해 escalations 유지 ----------
class Escalation(Base):
    __tablename__ = "escalations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.now)   # 접수 시각 (311 접수 민원은 원래 접수 시각)
    source = Column(String(16), default="citizen")        # citizen(민원인 창구) | 311(311 접수 민원) | staff(담당자 직접 접수)
    sr_id = Column(String(32), nullable=True)             # 311 접수번호 (311 접수 민원)
    asker = Column(String(16))             # citizen | staff
    question = Column(Text); lang = Column(String(4))
    category = Column(String(64), nullable=True)   # 311 유형(descriptor). 민원인 창구는 민원인이 고르거나 담당자가 배정 때 정함
    borough = Column(String(32), nullable=True); incident_zip = Column(String(8), nullable=True)
    community_board = Column(String(32), nullable=True); channel = Column(String(16), nullable=True)
    reason = Column(String(16), nullable=True)   # 민원인 창구: no_passage(검색 점수 미달) | llm_not_found(문단은 있으나 답 없음) | ai_answered(AI 가 문서로 안내함)
    status = Column(String(16), default="open")   # open(담당자 확인 전, 반려 포함) | assigned(부서 배정) | answered
    staff_answer = Column(Text, default="")
    answered_at = Column(DateTime, nullable=True)
    dept = Column(String(32), nullable=True)   # 담당자가 고른 배정, 연결 부서 (api/routing.py key 또는 직접 입력). AI 추천은 저장하지 않고 매번 계산
    assign_note = Column(Text, default="")     # 부서에 보내는 배정 메모 (AI 초안을 담당자가 고친 것)
    assigned_at = Column(DateTime, nullable=True)
    dept_status = Column(String(16), nullable=True)   # assigned | accepted(부서 수용) | returned(부서 반려, 사유 필수)
    dept_note = Column(Text, default="")       # 부서 반려 사유, 수용 메모
    log = Column(Text, default="")             # 처리 이력 (한 줄에 하나: 시각 행동)
    ai_parsed = Column(Text, nullable=True)    # 민원 접수 페이지(/intake)의 LLM 구조화 결과 JSON. 유형, 자치구는 AI 추정으로만 쓰고 담당자가 확인해 저장


engine = create_engine(DB_URL, future=True)
Base.metadata.create_all(engine)
_cols = {c["name"] for c in inspect(engine).get_columns("escalations")}
for _col, _type in [("category", "VARCHAR(64)"), ("dept", "VARCHAR(32)"), ("assign_note", "TEXT"), ("assigned_at", "DATETIME"),
                     ("dept_status", "VARCHAR(16)"), ("dept_note", "TEXT"), ("log", "TEXT"), ("source", "VARCHAR(16)"), ("sr_id", "VARCHAR(32)"),
                     ("borough", "VARCHAR(32)"), ("incident_zip", "VARCHAR(8)"), ("community_board", "VARCHAR(32)"), ("channel", "VARCHAR(16)"), ("ai_parsed", "TEXT")]:  # 이전 버전 DB 파일에 열 추가
    if _col not in _cols:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE escalations ADD COLUMN {_col} {_type}"))
with engine.begin() as conn:
    conn.execute(text("UPDATE escalations SET source = 'citizen' WHERE source IS NULL"))

# 311 유형 한국어 이름 (민원인 창구, 대시보드 한영 병기)
CATEGORY_KO = {"Pothole": "포트홀", "Cave-in": "도로 함몰", "Rough, Pitted or Cracked Roads": "노면 거칠음, 균열",
               "Failed Street Repair": "도로 보수 불량", "Defective Hardware": "도로 시설물 결함", "Blocked - Construction": "공사로 인한 통행 차단",
               "Unsafe Worksite": "위험한 공사 현장", "Dumpster - Construction Waste": "공사 폐기물 컨테이너", "Line/Marking - Faded": "차선, 노면 표시 흐림",
               "Line/Marking - After Repaving": "재포장 후 차선 미도색", "Guard Rail - Street": "가드레일", "Crash Cushion Defect": "충격 흡수 시설 결함",
               "Defacement": "시설물 훼손(낙서 등)", "Plate Condition - Noisy": "복공판 소음", "Plate Condition - Open": "복공판 열림",
               "Plate Condition - Shifted": "복공판 밀림", "Plate Condition - Anti-Skid": "복공판 미끄럼"}


def complaint_text(descriptor, borough="", zip_="", channel=""):
    """정형 민원(311 접수, 담당자 직접 접수)의 본문. 부서 추천 키워드가 맞도록 한국어 유형명을 넣는다."""
    return f"{CATEGORY_KO.get(descriptor, descriptor)} ({descriptor}) 신고 · {borough or '자치구 모름'} · ZIP {zip_ or '-'} · {channel or '-'}"


def seed_samples():
    """311 접수 민원 샘플을 통합 접수함에 한 번만 등록 (sr_id 로 중복 방지)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "samples.json")
    if not os.path.exists(path):
        return
    with Session(engine) as s:
        have = {x for (x,) in s.query(Escalation.sr_id).filter(Escalation.source == "311")}
        for r in json.load(open(path, encoding="utf-8")):
            if r["id"] in have:
                continue
            s.add(Escalation(source="311", sr_id=r["id"], asker="citizen", lang="ko", category=r["descriptor"], borough=r["borough"],
                             incident_zip=r.get("incident_zip"), community_board=r.get("community_board"), channel=r.get("open_data_channel_type"),
                             created_at=datetime.fromisoformat(r["created_date"]), status="open", log="",
                             question=complaint_text(r["descriptor"], r["borough"], r.get("incident_zip"), r.get("open_data_channel_type"))))
        s.commit()


seed_samples()


# ---------- C1 예측 ----------
class Complaint(BaseModel):
    descriptor: str = Field(..., examples=["Pothole"])
    borough: str = Field(..., examples=["BROOKLYN"])
    created_date: datetime = Field(..., examples=["2026-12-12T22:00:00"])
    agency: str = "DOT"
    incident_zip: str = ""
    community_board: str = ""
    open_data_channel_type: str = "ONLINE"
    latitude: Optional[float] = None
    longitude: Optional[float] = None


def featurize_one(c: Complaint):
    row = {"descriptor": c.descriptor, "borough": c.borough, "agency": c.agency, "community_board": c.community_board or "nan",
           "open_data_channel_type": c.open_data_channel_type, "zip3": (c.incident_zip or "nan")[:3],
           "weekday": c.created_date.weekday(), "hour": c.created_date.hour, "month": c.created_date.month,
           "is_weekend": int(c.created_date.weekday() >= 5), "latitude": c.latitude, "longitude": c.longitude}
    X = pd.DataFrame([row])
    for col in M["cat_cols"]:
        X[col] = pd.Categorical(X[col].astype(str), categories=M["cats"][col])
    for col in M["num_cols"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X[M["cat_cols"] + M["num_cols"]]


def predict_core(c: Complaint):
    if M is None:
        raise HTTPException(503, "모델 파일이 없습니다. src/03_train.py 를 먼저 실행하세요.")
    if c.descriptor not in M["cats"]["descriptor"]:
        raise HTTPException(422, f"학습에 없는 민원 유형입니다: {c.descriptor}")  # 거절 규칙
    X = featurize_one(c)
    p = float(M["clf"].predict_proba(X)[0, 1])
    days_model = float(np.expm1(M["reg"].predict(X)[0]))
    days_median = float(M["descriptor_median"].get(c.descriptor, days_model))
    level = next(name for cut, name in RISK_LEVELS if p >= cut)
    imp = sorted(zip(M["cat_cols"] + M["num_cols"], M["clf"].feature_importances_), key=lambda x: -x[1])[:4]
    return {"expected_days_median": round(days_median, 1), "expected_days_model": round(days_model, 1),
            "delay_threshold_days": M["delay_days"], "delay_probability": round(p, 3), "risk_level": level,
            "risk_flag": p >= M["threshold"], "top_factors": [k for k, _ in imp],
            "note": "숫자는 XGBoost 가 계산. 확률은 과거 데이터 기준이며 담당자 확인이 필요합니다."}


@app.get("/health")
def health():
    with Session(engine) as s:
        n_conf = s.query(Confirmation).count()
        n_sub = s.query(Escalation).filter(Escalation.source == "submit").count()
    return {"model": M is not None, "regulation_passages": len(REGS.docs), "llm": provider_info(), "confirmations": n_conf, "submissions": n_sub}


@app.post("/predict")
def predict(c: Complaint):
    return predict_core(c)


# ---------- C3 규정 안내 ----------
class Question(BaseModel):
    question: str = Field(..., examples=["How many days does DOT take to fill most potholes?"])
    top_k: int = Field(3, ge=1, le=5)
    lang: str = Field("ko", pattern="^(ko|en)$")   # LLM 설명 언어. 근거 문단은 원문(영어) 그대로
    asker: str = Field("staff", pattern="^(citizen|staff)$")   # 민원인 창구(citizen.html)는 citizen
    category: Optional[str] = None   # 민원인이 고른 311 유형. 자동 분류하지 않음


def typical_days(category):
    """유형별 과거 처리 일수 중앙값 (코드가 계산한 값, 학습 데이터 2024-01~2026-05)."""
    if M is None or category not in M["descriptor_median"]:
        return None
    return round(float(M["descriptor_median"][category]), 1)


@app.get("/categories")
def categories():
    """[C6] 민원인 창구 유형 목록. 학습에 있는 유형만, 한영 병기와 과거 처리 일수 중앙값."""
    cats = M["cats"]["descriptor"] if M is not None else list(CATEGORY_KO)
    return [{"code": c, "ko": CATEGORY_KO.get(c, c), "typical_days": typical_days(c)} for c in sorted(cats, key=lambda c: list(CATEGORY_KO).index(c) if c in CATEGORY_KO else 99)]


@app.get("/departments")
def departments():
    """[C6] 유사 부서 추천 대상 부서 목록 (in311=false 는 311 소관 아님, 안내만)."""
    return [{"key": k, "ko": d["ko"], "en": d["en"], "in311": d["in311"]} for k, d in DEPT_BY_KEY.items()]


def valid_category(c):
    return c if c and (M is None or c in M["cats"]["descriptor"]) else None


def escalate(q: Question, reason: str, note: str = ""):
    """민원인 글 → 통합 접수함 등록. 근거가 없으면 AI 가 지어내지 않고 사람에게 넘기고, 근거가 있어도 분류, 배정은 사람이 한다."""
    with Session(engine) as s:
        row = Escalation(source="citizen", asker=q.asker, question=q.question.strip(), lang=q.lang, reason=reason, category=valid_category(q.category),
                         log="")  # 자치구는 비워 둔다. AI 추정(borough_guess)은 화면에만, 저장은 담당자가 확인한 값
        add_log(row, note or "민원인 창구 접수 (AI 답변 불가)")
        s.add(row); s.commit(); s.refresh(row)
        return row.id


@app.post("/ask")
def ask(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "질문을 입력하세요.")
    days = {"category": valid_category(q.category), "typical_days": typical_days(q.category)}
    r = recommend(q.question, days["category"], days["typical_days"])  # 유사 부서 후보 (확정 아님, 담당자가 고른다)
    top = r["candidates"][0] if r["candidates"] else None
    if top and not any(h.startswith("유형:") for h in top["matched"]):  # 고른 유형이 글 내용과 어긋나면 그 유형의 처리 일수는 안내하지 않는다
        days["typical_days"] = None
    days.update(dept_candidates=[{k: c[k] for k in ("key", "ko", "en", "fit")} for c in r["candidates"]],
                ask_again=ASK_AGAIN if r["basis"] == "none" else None)
    # 민원인 글은 모두 통합 접수함으로 (AI 가 문서로 안내했어도 신고 자체는 담당자가 분류, 배정해야 하므로).
    # 담당자 자신의 규정 질문은 민원이 아니므로 등록하지 않는다
    enroll = (lambda reason, note="": escalate(q, reason, note)) if q.asker == "citizen" else (lambda reason, note="": None)
    passages = REGS.search(q.question, k=q.top_k)
    if not passages:  # 거절 규칙: LLM 을 부르지 않음
        return {"answer": NOT_FOUND_MESSAGE, "passages": [], "grounded": False, "escalation_id": enroll("no_passage"), **days}
    explanation = llm_explain(q.question, passages, lang=q.lang)
    if explanation and NOT_FOUND_MESSAGE in explanation:  # 문단은 찾았지만 LLM 이 답을 못 찾음
        return {"answer": NOT_FOUND_MESSAGE, "passages": passages, "grounded": False, "escalation_id": enroll("llm_not_found"), **days}
    answer = explanation or "(LLM 미연결) 아래 근거 문단을 확인하세요."
    eid = enroll("ai_answered", f"AI 문서 안내: {answer[:300]} [{', '.join(p['id'] for p in passages)}]")
    return {"answer": answer, "passages": passages, "grounded": True, "escalation_id": eid, **days}


class Intake(BaseModel):
    text: str = Field(..., examples=["브롱크스 10466 도로가 크게 함몰됐습니다. 어디서 수리하나요?"])
    lang: str = Field("ko", pattern="^(ko|en)$")


@app.post("/intake")
def intake(req: Intake):
    """민원 접수 페이지(submit.html): 자연어 민원을 LLM 으로 구조화(유형, 자치구, ZIP, 요약, 규정 질문)해 통합 접수함에 등록.
    LLM 이 없거나 실패하면 규칙 기반으로 뽑는다. 유형, 자치구는 AI 추정으로만 두고 담당자가 배정 때 확인해 저장한다."""
    if not req.text.strip():
        raise HTTPException(400, "민원 내용을 입력하세요.")
    now_iso = datetime.now().isoformat(timespec="seconds")
    descriptors = M["cats"]["descriptor"] if M is not None else list(CATEGORY_KO)
    try:
        parsed = parse_complaint(req.text, descriptors, now_iso); parsed["parser"] = "llm"
    except Exception:
        parsed = parse_complaint_fallback(req.text, now_iso); parsed["parser"] = "rule"
    if parsed["parser"] == "rule" and not (guess_borough(req.text) or parsed.get("incident_zip")):
        parsed["borough"] = None  # 규칙 기반의 기본값(MANHATTAN)은 추정이 아니므로 비운다
    if parsed["parser"] == "rule" and parsed["descriptor"] == "Pothole" and not any(k in req.text.lower() for k in ("포트홀", "구멍", "pothole")):
        parsed["descriptor"] = None  # 같은 이유로 기본값 Pothole 도 비운다
    with Session(engine) as s:
        row = Escalation(source="submit", asker="citizen", lang=req.lang, question=req.text.strip(), status="open", log="",
                         incident_zip=parsed.get("incident_zip") or None, channel=parsed.get("open_data_channel_type") or "ONLINE",
                         ai_parsed=json.dumps(parsed, ensure_ascii=False))
        add_log(row, f"민원 접수 페이지 접수 ({'LLM' if parsed['parser'] == 'llm' else '규칙'} 구조화: {parsed.get('summary_ko', '')[:80]})")
        s.add(row); s.commit(); s.refresh(row)
        return {"id": row.id, "status": "pending", "message": "민원이 접수되어 심사 중입니다. 잠시만 기다려주세요.",
                "created_at": row.created_at.isoformat(timespec="seconds"), "input_text": row.question, "parsed": parsed,
                "stored_in": DB_URL.split(":")[0]}


@app.get("/submissions")
def submissions(limit: int = 30):
    """이전 버전 호환: 민원 접수 페이지로 들어온 건 (통합 접수함의 source=submit)."""
    with Session(engine) as s:
        rows = s.query(Escalation).filter(Escalation.source == "submit").order_by(Escalation.id.desc()).limit(limit).all()
        return [{**esc_dict(r), "submission_id": r.id, "raw_text": r.question, "is_submission": True,
                 "status": "confirmed" if r.status == "answered" else "pending"} for r in rows]


class Advise(Complaint):
    question: Optional[str] = None
    lang: str = Field("ko", pattern="^(ko|en)$")


@app.post("/advise")
def advise(c: Advise):
    pred = predict_core(c)
    q = c.question or f"{c.descriptor} repair procedure, deadline and responsibility"
    passages = REGS.search(q)
    explanation = llm_explain(q, passages, lang=c.lang) if passages else None
    return {"prediction": pred, "guidance": {"question": q, "answer": explanation or ("(LLM 미연결) 근거 문단 참고" if passages else NOT_FOUND_MESSAGE), "passages": passages},
            "confirmed": False, "confirm_required_by": "담당자", "generated_at": datetime.now().isoformat(timespec="seconds")}


# ---------- C5 담당자 확인 ----------
class Confirm(BaseModel):
    descriptor: str; borough: str; incident_zip: str = ""
    delay_probability: float; risk_level: str
    decision: str = Field("accept", pattern="^(accept|override)$")
    staff_note: str = ""
    payload: Optional[dict] = None
    submission_id: Optional[int] = None   # 통합 접수함 번호. 있으면 그 민원 처리 이력에 확인 기록을 남긴다


@app.post("/confirm")
def confirm(c: Confirm):
    with Session(engine) as s:
        row = Confirmation(descriptor=c.descriptor, borough=c.borough, incident_zip=c.incident_zip, delay_probability=c.delay_probability,
                           risk_level=c.risk_level, decision=c.decision, staff_note=c.staff_note, payload=json.dumps(c.payload or {}, ensure_ascii=False))
        s.add(row); s.flush()
        esc = s.get(Escalation, c.submission_id) if c.submission_id is not None else None
        if esc is not None:
            add_log(esc, f"예측 확인 기록 #{row.id} ({'예측 수용' if c.decision == 'accept' else '담당자 판단으로 변경'})")
        s.commit(); s.refresh(row)
        return {"id": row.id, "created_at": row.created_at.isoformat(timespec="seconds"), "decision": row.decision, "stored_in": DB_URL.split(":")[0]}


@app.get("/confirmations")
def confirmations(limit: int = 20):
    with Session(engine) as s:
        rows = s.query(Confirmation).order_by(Confirmation.id.desc()).limit(limit).all()
        return [{"id": r.id, "created_at": r.created_at.isoformat(timespec="seconds"), "descriptor": r.descriptor, "borough": r.borough,
                 "delay_probability": r.delay_probability, "risk_level": r.risk_level, "decision": r.decision, "staff_note": r.staff_note} for r in rows]


# ---------- C6 통합 접수함 ----------
def esc_dict(r):
    ai = json.loads(r.ai_parsed) if r.ai_parsed else {}
    cat_guess = None if r.category else (ai.get("descriptor") or guess_category(r.question))  # LLM 구조화 결과가 있으면 우선
    cat = r.category or cat_guess  # 부서 추천도 추천이므로 AI 추정 유형까지 쓴다. 저장은 담당자가 확인한 유형만
    rec = recommend(r.question, cat, typical_days(cat), eid=r.id, category_ko=CATEGORY_KO.get(cat))  # 저장하지 않고 매번 계산
    ts = lambda d: d.isoformat(timespec="seconds") if d else None
    return {"source": r.source or "citizen", "sr_id": r.sr_id, "borough": r.borough, "incident_zip": r.incident_zip or "",
            "community_board": r.community_board or "", "channel": r.channel or "",
            "borough_guess": None if r.borough else (guess_borough(r.question) or ai.get("borough")),  # AI 추정, 담당자가 배정 때 확인
            "category_guess": cat_guess,
            "summary_ko": ai.get("summary_ko", "") if ai.get("parser") == "llm" else "",  # 규칙 기반은 원문 자르기라 요약으로 보이지 않는다
            "recommend": rec, "dept": r.dept, "dept_ko": dept_ko(r.dept), "assign_note": r.assign_note or "", "assigned_at": ts(r.assigned_at),
            "dept_status": r.dept_status, "dept_note": r.dept_note or "", "log": [x for x in (r.log or "").splitlines() if x],
            "id": r.id, "created_at": r.created_at.isoformat(timespec="seconds"), "asker": r.asker, "question": r.question, "lang": r.lang,
            "category": r.category, "category_ko": CATEGORY_KO.get(r.category) if r.category else None, "typical_days": typical_days(r.category),
            "reason": r.reason, "status": r.status, "staff_answer": r.staff_answer,
            "answered_at": r.answered_at.isoformat(timespec="seconds") if r.answered_at else None}


@app.get("/escalations")
def escalations(status: str = "active", dept: Optional[str] = None, limit: int = 500):
    """status: active(답변 전 전부) | open | assigned | answered | all. 최근 접수 순."""
    with Session(engine) as s:
        qry = s.query(Escalation)
        if status == "active":
            qry = qry.filter(Escalation.status != "answered")
        elif status != "all":
            qry = qry.filter(Escalation.status == status)
        if dept:  # 부서 화면: 그 부서에 배정된 건
            qry = qry.filter(Escalation.dept == dept)
        return [esc_dict(r) for r in qry.order_by(Escalation.created_at.desc()).limit(limit).all()]


class NewComplaint(BaseModel):
    """담당자 직접 접수 (전화 등). 학습에 없는 유형도 접수는 되고, 지연 예측 단계에서 422 로 거절된다."""
    descriptor: str = Field(..., min_length=1, max_length=64)
    borough: str = Field(..., max_length=32)
    incident_zip: str = Field("", max_length=8)
    created_date: Optional[datetime] = None
    channel: str = Field("PHONE", max_length=16)
    note: str = Field("", max_length=2000)


@app.post("/complaints")
def new_complaint(c: NewComplaint):
    with Session(engine) as s:
        row = Escalation(source="staff", asker="staff", lang="ko", category=c.descriptor, borough=c.borough, incident_zip=c.incident_zip,
                         channel=c.channel, created_at=c.created_date or datetime.now(), status="open", log="",
                         question=complaint_text(c.descriptor, c.borough, c.incident_zip, c.channel) + (f" · {c.note.strip()}" if c.note.strip() else ""))
        add_log(row, "담당자 직접 접수")
        s.add(row); s.commit(); s.refresh(row)
        return esc_dict(row)


@app.get("/escalations.csv")
def escalations_csv():
    """엑셀에서 바로 열리도록 UTF-8 BOM CSV."""
    with Session(engine) as s:
        rows = [esc_dict(r) for r in s.query(Escalation).order_by(Escalation.id).all()]
    for x in rows:
        x["recommended"] = ", ".join(f'{c["ko"]} {c["fit"]}%' for c in x["recommend"]["candidates"]) or "후보 없음"
    buf = io.StringIO(); buf.write("﻿")
    w = csv.DictWriter(buf, fieldnames=["id", "source", "sr_id", "created_at", "borough", "incident_zip", "question", "lang", "category", "category_ko", "typical_days", "recommended", "dept_ko", "assigned_at", "dept_status", "dept_note", "reason", "status", "staff_answer", "answered_at"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": "attachment; filename=escalations.csv"})


@app.get("/escalations/{eid}")
def escalation(eid: int):
    with Session(engine) as s:
        r = s.get(Escalation, eid)
        if r is None:
            raise HTTPException(404, "없는 접수번호입니다.")
        return esc_dict(r)


@app.get("/escalations/{eid}/recommend")
def escalation_recommend(eid: int, category: Optional[str] = None):
    """담당자가 처리 화면에서 유형을 바꿨을 때 부서 추천, 초안을 다시 계산 (저장하지 않음)."""
    with Session(engine) as s:
        r = s.get(Escalation, eid)
        if r is None:
            raise HTTPException(404, "없는 접수번호입니다.")
        return recommend(r.question, category or None, typical_days(category), eid=r.id, category_ko=CATEGORY_KO.get(category))


class EscAnswer(BaseModel):
    staff_answer: str = Field(..., min_length=1)
    dept: Optional[str] = Field(None, max_length=32)   # 담당자가 고른 연결 부서 (추천 후보 key 또는 직접 입력)


@app.post("/escalations/{eid}/answer")
def answer_escalation(eid: int, a: EscAnswer):
    with Session(engine) as s:
        r = s.get(Escalation, eid)
        if r is None:
            raise HTTPException(404, "없는 접수번호입니다.")
        r.staff_answer = a.staff_answer.strip(); r.status = "answered"; r.answered_at = datetime.now()
        r.dept = (a.dept or "").strip() or r.dept
        add_log(r, f"답변 등록 ({dept_ko(r.dept) or '부서 연결 없음'})")
        s.commit(); s.refresh(r)
        return esc_dict(r)


def dept_ko(key):
    return DEPT_BY_KEY[key]["ko"] if key in DEPT_BY_KEY else key


def add_log(r, msg):
    r.log = (r.log or "") + f"{datetime.now().isoformat(sep=' ', timespec='minutes')} {msg}\n"


class EscAssign(BaseModel):
    dept: str = Field(..., min_length=1, max_length=32)   # 추천 후보 key 또는 직접 입력한 부서명
    note: str = Field("", max_length=4000)                 # 부서에 보내는 배정 메모
    citizen_message: str = Field("", max_length=4000)      # 민원인이 접수번호로 보게 될 안내
    category: Optional[str] = Field(None, max_length=64)  # 담당자가 확인한 311 유형 (AI 추천 또는 민원인 선택을 확인)
    borough: Optional[str] = Field(None, max_length=32)   # 담당자가 확인한 자치구 (AI 추정을 확인)


@app.post("/escalations/{eid}/assign")
def assign_escalation(eid: int, a: EscAssign):
    """담당자가 '이 부서 업무로 판단'해 배정. AI 는 후보와 메모 초안만 만들고 배정 버튼은 담당자가 누른다."""
    with Session(engine) as s:
        r = s.get(Escalation, eid)
        if r is None:
            raise HTTPException(404, "없는 접수번호입니다.")
        if r.status == "answered":
            raise HTTPException(409, "이미 답변이 끝난 건입니다.")
        r.dept = a.dept.strip(); r.assign_note = a.note.strip(); r.assigned_at = datetime.now()
        r.status = "assigned"; r.dept_status = "assigned"; r.dept_note = ""
        if a.category:
            r.category = a.category
        if a.borough:
            r.borough = a.borough
        if a.citizen_message.strip():
            r.staff_answer = a.citizen_message.strip()
        add_log(r, f"배정 → {dept_ko(r.dept)}")
        s.commit(); s.refresh(r)
        return esc_dict(r)


class EscDeptAction(BaseModel):
    action: str = Field(..., pattern="^(accept|return)$")
    note: str = Field("", max_length=4000)


@app.post("/escalations/{eid}/dept")
def dept_action(eid: int, a: EscDeptAction):
    """배정받은 부서의 수용, 반려. 반려는 사유를 남기고 민원인이 아니라 담당자 처리 대기로 돌아간다 (부서 뺑뺑이 방지)."""
    with Session(engine) as s:
        r = s.get(Escalation, eid)
        if r is None:
            raise HTTPException(404, "없는 접수번호입니다.")
        if r.status != "assigned":
            raise HTTPException(409, "배정 상태인 건만 수용, 반려할 수 있습니다.")
        if a.action == "return" and not a.note.strip():
            raise HTTPException(400, "반려 사유를 적어 주세요.")
        r.dept_status = "accepted" if a.action == "accept" else "returned"; r.dept_note = a.note.strip()
        if a.action == "return":
            r.status = "open"
        add_log(r, f"{dept_ko(r.dept)} {'수용' if a.action == 'accept' else '반려: ' + r.dept_note}")
        s.commit(); s.refresh(r)
        return esc_dict(r)
