"""민원 처리 지연 예측 지원 API (FastAPI). 수업 코드 기반: ai_cls_23-2_LLM_App_main.py(FastAPI + pydantic 요청 모델, CORS)와
ai_cls_24-2_RAG_App_main.py(RAG 엔드포인트, NOT_FOUND 처리, SQLAlchemy DB) 구조를 따르고 본 과제에 맞게 직접 작성.

엔드포인트 (추적표 ID)
- POST /predict   [F1] 접수 정보 → 예상 처리 일수, 지연(7일 초과) 확률, 등급, 영향 변수. 숫자는 전부 코드(XGBoost)가 계산. 학습에 없는 유형은 422 거절.
- POST /ask       [F2] 담당자 질문 → 규정 문단 검색(FAISS/BM25) + LLM 설명. 근거 없으면 "근거 없음".
- POST /advise    [F1+F2] 신규 민원 → 예측 + 규정 안내 결합. confirmed=false 로 반환.
- POST /confirm   [C5] 담당자 확인 기록 저장 (SQLite 기본, DB_URL 로 MariaDB 가능). 확인 전에는 어떤 조치도 자동 실행되지 않음.
- GET  /confirmations, GET /health

실행: uvicorn api.main:app --port 8080   (.env 에 LLM_PROVIDER 등. 없으면 LLM 설명 없이 문단만)
"""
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
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base

from api.rag import NOT_FOUND_MESSAGE, Regulations, explain as llm_explain, parse_complaint, parse_complaint_fallback, provider_info

load_dotenv()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "delay_model.joblib")
DB_URL = os.getenv("DB_URL") or f"sqlite:///{os.path.join(ROOT, 'data', 'confirmations.db')}"  # 수업 MariaDB: mysql+pymysql://manager:...@localhost:53301/sql_db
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


class Submission(Base):
    __tablename__ = "submissions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.now)
    raw_text = Column(Text, default="")
    summary_ko = Column(String(256), default="")
    descriptor = Column(String(64)); borough = Column(String(32)); incident_zip = Column(String(16), default="")
    community_board = Column(String(64), default="")
    open_data_channel_type = Column(String(32), default="ONLINE")
    agency = Column(String(32), default="DOT")
    question = Column(Text, default="")
    status = Column(String(16), default="pending")  # pending | confirmed


engine = create_engine(DB_URL, future=True)
Base.metadata.create_all(engine)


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
        n_sub = s.query(Submission).count()
    return {"model": M is not None, "regulation_passages": len(REGS.docs), "llm": provider_info(), "confirmations": n_conf, "submissions": n_sub}


@app.post("/predict")
def predict(c: Complaint):
    return predict_core(c)


# ---------- C3 규정 안내 ----------
class Question(BaseModel):
    question: str = Field(..., examples=["How many days does DOT take to fill most potholes?"])
    top_k: int = Field(3, ge=1, le=5)
    lang: str = Field("ko", pattern="^(ko|en)$")   # LLM 설명 언어. 근거 문단은 원문(영어) 그대로


@app.post("/ask")
def ask(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "질문을 입력하세요.")
    passages = REGS.search(q.question, k=q.top_k)
    if not passages:
        return {"answer": NOT_FOUND_MESSAGE, "passages": [], "grounded": False}  # 거절 규칙: LLM 을 부르지 않음
    explanation = llm_explain(q.question, passages, lang=q.lang)
    return {"answer": explanation or "(LLM 미연결) 아래 근거 문단을 확인하세요.", "passages": passages, "grounded": True}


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


class Intake(BaseModel):
    text: str = Field(..., examples=["브롱크스 10466 도로가 크게 함몰됐습니다. 어디서 수리하나요?"])
    lang: str = Field("ko", pattern="^(ko|en)$")


@app.post("/intake")
def intake(req: Intake):
    if not req.text.strip():
        raise HTTPException(400, "민원 내용을 입력하세요.")
    now_iso = datetime.now().isoformat(timespec="seconds")
    descriptors = M["cats"]["descriptor"] if M is not None else [
        "Pothole", "Cave-in", "Defective Hardware", "Blocked - Construction",
        "Failed Street Repair", "Rough, Pitted or Cracked Roads", "Plate Condition - Noisy",
    ]
    try:
        parsed = parse_complaint(req.text, descriptors, now_iso)
    except Exception:
        parsed = parse_complaint_fallback(req.text, now_iso)
    try:
        dt = datetime.fromisoformat(parsed["created_date"])
    except ValueError:
        dt = datetime.now()
        parsed["created_date"] = dt.isoformat(timespec="seconds")
    with Session(engine) as s:
        row = Submission(
            created_at=dt,
            raw_text=req.text.strip(),
            summary_ko=parsed["summary_ko"],
            descriptor=parsed["descriptor"],
            borough=parsed["borough"],
            incident_zip=parsed["incident_zip"],
            community_board=parsed["community_board"],
            open_data_channel_type=parsed["open_data_channel_type"],
            agency=parsed["agency"],
            question=parsed["question"],
            status="pending",
        )
        s.add(row)
        s.commit()
        s.refresh(row)
        return {
            "id": row.id,
            "status": row.status,
            "message": "민원이 접수되어 심사 중입니다. 잠시만 기다려주세요.",
            "created_at": row.created_at.isoformat(timespec="seconds"),
            "input_text": row.raw_text,
            "parsed": parsed,
            "stored_in": DB_URL.split(":")[0],
        }


@app.get("/submissions")
def submissions(limit: int = 30):
    with Session(engine) as s:
        rows = s.query(Submission).order_by(Submission.id.desc()).limit(limit).all()
        return [{
            "id": f"SUB-{r.id}",
            "submission_id": r.id,
            "created_date": r.created_at.isoformat(timespec="seconds"),
            "raw_text": r.raw_text,
            "summary_ko": r.summary_ko,
            "descriptor": r.descriptor,
            "borough": r.borough,
            "incident_zip": r.incident_zip,
            "community_board": r.community_board,
            "open_data_channel_type": r.open_data_channel_type,
            "agency": r.agency,
            "question": r.question,
            "status": r.status,
            "is_submission": True,
        } for r in rows]


# ---------- C5 담당자 확인 ----------
class Confirm(BaseModel):
    descriptor: str; borough: str; incident_zip: str = ""
    delay_probability: float; risk_level: str
    decision: str = Field("accept", pattern="^(accept|override)$")
    staff_note: str = ""
    payload: Optional[dict] = None
    submission_id: Optional[int] = None


@app.post("/confirm")
def confirm(c: Confirm):
    with Session(engine) as s:
        row = Confirmation(descriptor=c.descriptor, borough=c.borough, incident_zip=c.incident_zip, delay_probability=c.delay_probability,
                           risk_level=c.risk_level, decision=c.decision, staff_note=c.staff_note, payload=json.dumps(c.payload or {}, ensure_ascii=False))
        s.add(row)
        if c.submission_id is not None:
            sub = s.get(Submission, c.submission_id)
            if sub is not None:
                sub.status = "confirmed"
        s.commit(); s.refresh(row)
        return {"id": row.id, "created_at": row.created_at.isoformat(timespec="seconds"), "decision": row.decision, "stored_in": DB_URL.split(":")[0]}


@app.get("/confirmations")
def confirmations(limit: int = 20):
    with Session(engine) as s:
        rows = s.query(Confirmation).order_by(Confirmation.id.desc()).limit(limit).all()
        return [{"id": r.id, "created_at": r.created_at.isoformat(timespec="seconds"), "descriptor": r.descriptor, "borough": r.borough,
                 "delay_probability": r.delay_probability, "risk_level": r.risk_level, "decision": r.decision, "staff_note": r.staff_note} for r in rows]
