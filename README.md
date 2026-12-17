# 311 민원 처리 지연 예측 지원 서비스

뉴욕시 311 도로 민원(Street Condition) 이력으로 새 민원의 **처리 지연(7일 초과) 위험**을 접수 시점에 예측하고, 관련 **규정을 근거와 함께** 제시해 담당자의 선제 대응을 돕는다. Sprint 2에서 모든 민원(311 접수, 민원인 창구, 직접 접수)을 **통합 접수함** 하나에 모으고, 글마다 **유사 부서 후보와 배정 메모, 안내문 초안**을 추천하도록 넓혔다. AI 는 추천, 예측, 근거 제시만 하고 판단(배정, 확인)은 담당자가 한다.

![담당자 대시보드](docs/figures/dashboard.jpg)

## 팀원용 실행 순서 (처음 받은 사람 기준, 맥, 윈도우)

받은 폴더에서 터미널을 열고 순서대로. 윈도우는 2번 한 줄만 다르다.

1. **파이썬 3.11 확인**: `python3.11 --version`. 없으면 수업 환경 가이드 2장대로 설치(맥 `brew install python@3.11`).
2. **가상환경** (폴더 안에서):
   ```bash
   python3.11 -m venv orag
   source orag/bin/activate        # 윈도우: orag\Scripts\Activate
   ```
   프롬프트 앞에 `(orag)`가 붙으면 된 것. 수업 때 만든 orag가 있으면 그걸 켜도 된다.
3. **패키지 설치** (처음 한 번, 5-10분): `pip install -r requirements.txt`
4. **무료 LLM 준비** (처음 한 번): https://ollama.com 에서 Ollama 설치 → **다른 터미널 창**에서 `ollama run llama3.2:1b`(약 1.3GB, RAM 4GB 노트북에서도 동작). 모델을 받고 프롬프트가 뜨면 그 창은 그대로 둔다(이게 LLM 서버).
5. **설정 파일**: `cp .env.example .env` (윈도우 `copy .env.example .env`). 기본값이 Ollama라 고칠 것 없음.
6. **서버 실행**: `uvicorn api.main:app --port 8080`. 첫 실행은 임베딩 모델(130MB)을 받느라 1분쯤. `Application startup complete`가 뜨면 끝.
7. **브라우저**: 민원 접수 페이지 http://localhost:8080/static/submit.html , 민원인 질문 창구 http://localhost:8080/static/citizen.html , 담당자 화면 http://localhost:8080/static/dashboard.html → 왼쪽 접수함에서 민원 클릭 → 오른쪽에 부서 후보와 초안, 지연 확률, 규정 안내 → "이 부서로 배정", "예측 수용". 왼쪽 위 보기를 "부서 화면"으로 바꾸면 배정받은 부서 입장(수용, 반려, 답변). API 목록은 http://localhost:8080/docs
8. **(선택) 시연용 민원 채우기**: `python src/07_eval_routing.py --seed` → 합성 민원인 글 300건이 접수함에 들어간다(311 접수 샘플 10건은 서버가 처음 뜰 때 자동 등록).

모델 파일(`models/delay_model.joblib`)과 규정 문서가 저장소에 들어 있어 데이터 다운로드, 학습 없이 바로 뜬다. 막히면 대개 2번(가상환경 안 켜짐)이나 4번(Ollama 창 닫힘). 학습까지 재현하려면 아래 1)-3).

## 실행 방법 (전체 재현)

수업 가상환경 `orag`(또는 새로 만든 가상환경에서 `pip install -r requirements.txt`)에서 그대로 실행된다. 추가 패키지는 `rank_bm25`(BM25 검색기를 쓸 때만) 하나다.

```bash
source orag/bin/activate            # 수업 가상환경. 새로 만들면: pip install -r requirements.txt
cp .env.example .env                # LLM 선택(openai 유료 / local 무료)과 키는 .env 에만

# 1) 데이터 (NYC Open Data, 토큰 불필요, 약 26만 건 / 90MB)
python src/01_fetch.py --start 2024-01-01 --end 2026-11-30 --out data/raw/street_condition.csv
# 2) 정제 + 가설 확인 (data/processed/clean.csv, eda.json)
python src/02_clean.py
# 3) 기준선 vs XGBoost 학습, 평가 (models/delay_model.joblib, models/eval.json)
python src/03_train.py
# 4) 그림 (docs/figures/*.svg), 다이어그램
python src/04_plots.py && python src/06_diagram.py
# 5) 규정 안내(RAG) 평가. 검색기 둘 다 돌려 비교 (models/rag_eval_faiss.json, rag_eval_bm25.json)
RETRIEVER=faiss python src/05_eval_rag.py && RETRIEVER=bm25 python src/05_eval_rag.py
# 6) 유사 부서 추천 평가 M3 (합성 민원 300건). --seed 를 붙이면 같은 글을 접수함에 넣는다
python src/07_eval_routing.py
# 7) API + 대시보드
uvicorn api.main:app --port 8080
#    http://localhost:8080/docs (API 목록)   http://localhost:8080/static/dashboard.html (담당자 화면)
```

무료 LLM 은 Ollama(`ollama run llama3.2:1b`) 기본값으로 바로 붙고, 유료는 `.env` 에 `LLM_PROVIDER=openai` 와 `OPENAI_API_KEY`. 설정이 없으면 `/ask`, `/advise` 는 LLM 설명 없이 근거 문단만 돌려준다(서비스는 계속 동작). M2 평가(`models/rag_eval_*.json`)는 로컬 Gemma 4 26B(`google/gemma-4-26B-A4B-it`)로 돌렸고, 기본값 `llama3.2:1b`(Meta Llama 3.2 1B)는 저사양 노트북에서도 뜨는 시연용 경량 모델이라 설명 문장의 품질은 평가 때보다 낮을 수 있다(검색, 거절 규칙은 모델과 무관하게 같다).

## 구성 요소 (추적표 ID)

| 구성 요소 | 파일 | 기능 |
|---|---|---|
| C1 지연 예측 모델 (XGBoost 분류, 회귀) | `src/03_train.py`, `models/delay_model.joblib` | F1 |
| C2 FastAPI `/predict`, `/ask`, `/advise` | `api/main.py` | F1, F2 |
| C3 규정 검색(FAISS 또는 BM25) + LLM 설명(유료/무료 전환) + 거절 규칙 | `api/rag.py`, `data/regulations/` | F2 |
| C4 담당자 대시보드 (통합 접수함 + 처리 화면, 부서 화면) | `api/static/dashboard.html` | F1, F2, F3 |
| C5 담당자 확인 기록 DB (`/confirm`, SQLite 기본, MariaDB 선택) | `api/main.py` | 안전장치 |
| C6 통합 접수함 (`/escalations`, `/complaints`, `/assign`, `/dept`, 같은 DB 파일, 엑셀용 CSV) + 유사 부서 추천 규칙 + 민원 접수 페이지(`/intake`, LLM 구조화) + 민원인 질문 창구 | `api/main.py`, `api/routing.py`, `api/rag.py`, `api/static/submit.html`, `api/static/citizen.html` | F3, 안전장치 |
| 데이터 수집, 정제 | `src/01_fetch.py`, `src/02_clean.py` | - |
| 평가 | `src/03_train.py`(M1), `src/05_eval_rag.py`(M2), `src/07_eval_routing.py`(M3, `data/synthetic_citizen.jsonl`) | - |

개발은 애자일(스프린트 2회)로 했다. Sprint 1은 C1-C5(지연 예측, 규정 안내, 확인 기록), Sprint 2는 C6와 F3(통합 접수함, 유사 부서 추천). 자세한 내용은 `docs/project_doc.md` 9절.

## 모델 학습 요약 (자세한 설명: `docs/model_notes.md`)

- 정답: 처리 시간(종료일−접수일). 분류는 **7일 초과**(상위 10% 지점), 회귀는 `log(1+일수)`.
- 입력 12개: 유형, 자치구, 기관, 커뮤니티보드, 채널, 우편번호 앞 3자리 + 요일, 시간, 월, 주말, 위도, 경도. 접수 시점에 아는 것만.
- 분리: **시간 순** (학습 2024-01부터 2026-05까지 19.9만 건, 시험 2026-06 이후 4.9만 건).
- 모델: XGBoost 분류, 회귀 (600 trees, depth 6, lr 0.05, 범주형 직접 사용). 위험 표시 임계값은 학습 데이터에서 실제 지연율의 2배가 표시되는 확률(0.18).
- 결과: 분류 AUC 0.757 (기준선 유형×자치구 지연율 0.705), 같은 25% 표시에서 재현율 0.49 vs 0.44. 회귀는 기준선과 동일(MAE 3.11) → 서비스는 지연 확률을 주 지표로.

## 코드 출처

| 구분 | 파일 | 설명 |
|---|---|---|
| 수업 코드 기반 | `api/main.py`, `api/rag.py` | `ai_cls_23-2_LLM_App_main.py`(FastAPI + pydantic 요청 모델, OpenAI/로컬 LLM 전환, CORS)와 `ai_cls_24-2_RAG_App_main.py`(LangChain Document → FAISS 벡터 검색, HuggingFaceEmbeddings, NOT_FOUND 처리, SQLAlchemy DB)의 구조를 따라 본 과제 기능으로 다시 작성. 수업 코드를 그대로 복사한 부분은 없음 |
| 수업 코드 기반 | `src/03_train.py` | `ml-code/ai_cls_9-2-1.XGBoost.ipynb`의 XGBoost 분류, 회귀, 변수 중요도 흐름을 311 데이터와 시간순 분리 평가로 확장 |
| 직접 작성 | `src/01_fetch.py`, `02_clean.py`, `04_plots.py`, `05_eval_rag.py`, `06_diagram.py`, `07_eval_routing.py`, `api/routing.py`, `api/static/dashboard.html`, `api/static/citizen.html`, `api/static/submit.html`, `data/golden_qa.json` | |
| AI 생성 합성 데이터 | `data/synthetic_citizen.jsonl` | 시연, M3 평가용 영어 민원 300건. 민원인 역할 AI 에이전트가 작성(실제 민원 아님, 실명, 연락처 없음) |
| 외부 오픈소스 | XGBoost, scikit-learn, pandas, LangChain, FAISS, sentence-transformers, FastAPI, SQLAlchemy, rank_bm25 | 라이브러리로 사용 |
| 데이터 | NYC Open Data "311 Service Requests from 2010 to Present"(erm2-nwe9). 규정 문서: NYC311 안내 페이지 2개, NYC 감사원 청구 안내, 행정법 7-201 해설(각 파일 첫 줄에 출처 URL) | |

## 비밀 정보

API 키, DB 비밀번호는 `.env` 에만 두고 제출물에서 제외한다. `.env.example` 만 포함.
