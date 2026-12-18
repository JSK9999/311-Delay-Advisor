"""유사 부서 추천 + 담당자 답변 초안 (C6). 근거 없음 질문을 담당자가 관련 부서 후보와 함께 받아 빠르게 연결하게 한다.
부서를 AI 가 정하지 않는다: 후보와 근거(맞은 키워드, 고른 유형)만 보이고 선택은 담당자가 한다 (C5 와 같은 원칙).

- LLM 을 쓰지 않는 키워드 규칙 (한국어, 영어). 빠르고 결과가 매번 같다. 1B 모델은 한국어 분류, 작문이 불안정하다.
- 점수: 질문에 들어간 키워드 길이 합 (긴 키워드일수록 구체적) + 민원인이 고른 유형이면 +3.
- 맞는 키워드가 없으면 basis="none" → 민원인에게 문제 종류와 위치를 다시 적어 달라고 안내.
- 답변 초안은 담당자가 고쳐서 등록하는 출발점. 그대로 민원인에게 가지 않는다.
"""
import re

SR_PORTAL = "311(전화 311, 온라인 portal.311.nyc.gov)"

# key, 한국어 부서명, 영어 부서명, 311 처리 여부, 311 신고 유형, 한국어 키워드, 영어 키워드(단어 경계)
DEPTS = [
    {"key": "usps", "ko": "미국 우정청(우편함)", "en": "USPS (federal, not 311)", "in311": False, "sr": None,
     "kw_ko": ["우편함", "우체통", "우편상자", "우편물", "택배"], "kw_en": ["mailbox", "mail box", "postal", "usps", "mail"],
     "action": "우편함, 우편물 관련 사항은 연방기관인 미국 우정청(USPS) 소관이라 311에서는 처리할 수 없습니다. USPS 고객센터(1-800-275-8777)나 가까운 우체국에 문의해 주세요."},
    {"key": "comptroller", "ko": "감사원(손해배상 청구)", "en": "Comptroller (claims, not 311)", "in311": False, "sr": None,
     "kw_ko": ["손해배상", "보상", "배상", "피해 청구", "타이어 터", "차가 망가"],
     "kw_en": ["notice of claim", "claim", "comptroller", "reimburse", "compensation", "damaged my car", "car was damaged", "bent my rim", "who pays"],
     "action": "차량 파손 등 손해배상 청구는 311이 아니라 뉴욕시 감사원(Comptroller)이 받습니다. 사고일로부터 90일 이내에 notice of claim을 제출해야 합니다(감사원 웹사이트에서 온라인 제출 가능, 근거: comptroller_file_a_claim.md)."},
    {"key": "dob", "ko": "건축국(건물 공사)", "en": "DOB Buildings", "in311": True, "sr": "Building/Use",
     "kw_ko": ["건물", "비계", "철거", "건축"], "kw_en": ["building", "scaffold", "scaffolding", "demolition"]},
    {"key": "dot_signal", "ko": "교통국 신호, 표지판, 가로등", "en": "DOT Traffic Signals / Street Lights", "in311": True, "sr": "Traffic Signal Condition / Street Light Condition",
     "kw_ko": ["신호등", "신호", "가로등", "보행등", "점멸"],
     "kw_en": ["traffic signal", "signal", "traffic light", "street light", "streetlight", "walk signal", "lamp", "light out", "lights out", "light pole", "street sign", "stop sign", "sign"]},
    {"key": "dot_construction", "ko": "교통국 도로공사 감독", "en": "DOT Street Construction (permits, work zones)", "in311": True, "sr": "Street Condition (Unsafe Worksite, Blocked - Construction)",
     "kw_ko": ["도로공사", "공사장", "공사", "굴착", "작업장", "통제", "복공판", "철판"],
     "kw_en": ["construction", "work zone", "worksite", "excavation", "permit", "steel plate", "plate", "contractor", "utility", "gas company", "con ed", "dumpster", "restoration"],
     "cats": ["Unsafe Worksite", "Blocked - Construction", "Dumpster - Construction Waste", "Plate Condition - Noisy", "Plate Condition - Open",
              "Plate Condition - Shifted", "Plate Condition - Anti-Skid"]},
    {"key": "dot_maint", "ko": "교통국 도로 유지보수", "en": "DOT Street Maintenance", "in311": True, "sr": "Street Condition",
     "kw_ko": ["포트홀", "구멍", "파손", "균열", "갈라", "함몰", "꺼짐", "싱크홀", "차선", "노면", "가드레일", "도로 보수"],
     "kw_en": ["pothole", "cave-in", "cave in", "sinkhole", "crack", "cracked", "guard rail", "guardrail", "marking", "lane line", "pavement", "repave",
               "repaving", "crash cushion", "falling apart", "torn up", "bumpy", "rough", "patch", "road is bad", "street is bad", "lines", "hole", "pot hole"],
     "cats": ["Pothole", "Cave-in", "Rough, Pitted or Cracked Roads", "Failed Street Repair", "Defective Hardware", "Line/Marking - Faded",
              "Line/Marking - After Repaving", "Guard Rail - Street", "Crash Cushion Defect", "Defacement"]},
    {"key": "dot_safety", "ko": "교통국 교통안전, 도로 설계", "en": "DOT Traffic Safety / Street Design", "in311": True, "sr": "Sidewalk Condition / Speed Hump 요청 / 교통안전 개선 요청",
     "kw_ko": ["도로폭", "도로 폭", "횡단보도", "과속방지턱", "방지턱", "보도블록", "과속"],  # 인도, 교차로, 위험해 같은 흔한 말은 빼서 과다 추천을 막음
     "kw_en": ["speed hump", "speed bump", "crosswalk", "sidewalk", "road width", "speeding", "speed camera", "school zone"]},
    {"key": "dep", "ko": "환경보호국(하수, 수도, 소음)", "en": "DEP Environmental Protection", "in311": True, "sr": "Sewer / Water System / Noise",
     "kw_ko": ["하수구", "배수구", "빗물받이", "맨홀", "침수", "누수", "물이 새", "소화전", "소음", "시끄"],
     "kw_en": ["catch basin", "sewer", "manhole", "flooding", "flood", "flooded", "hydrant", "fire hydrant", "water leak", "water main", "leak", "noise", "noisy at night"]},
    {"key": "dsny", "ko": "위생국(청소, 제설)", "en": "DSNY Sanitation", "in311": True, "sr": "Dirty Condition / Illegal Dumping / Snow or Ice",
     "kw_ko": ["쓰레기", "무단투기", "청소", "제설", "눈이 쌓", "빙판"],
     "kw_en": ["garbage", "trash", "litter", "dumping", "dumped", "snow", "ice", "sanitation", "recycling", "pickup", "bulk", "mattress", "shovel", "shoveled", "plow", "plowed", "salted", "icy"]},
    {"key": "dof", "ko": "재무국(과태료)", "en": "DOF Finance (parking tickets)", "in311": True, "sr": "Parking Ticket (온라인 이의신청)",
     "kw_ko": ["과태료", "벌금", "딱지", "주차위반", "환불"], "kw_en": ["parking ticket", "ticket", "summons", "refund", "dispute"]},
    {"key": "nypd", "ko": "경찰청(불법주차, 방치 차량)", "en": "NYPD (non-emergency)", "in311": True, "sr": "Illegal Parking / Blocked Driveway / Abandoned Vehicle",
     "kw_ko": ["불법주차", "주차", "진입로", "방치 차량", "버려진 차"],
     "kw_en": ["illegal parking", "parked", "double parked", "blocked driveway", "driveway", "abandoned", "abandoned vehicle", "no plates", "burned-out car", "derelict", "expired registration", "hasn't moved", "towed"]},
    {"key": "parks", "ko": "공원국(가로수)", "en": "Parks (street trees)", "in311": True, "sr": "Damaged Tree / Overgrown Tree",
     "kw_ko": ["가로수", "나무", "나뭇가지", "공원"], "kw_en": ["tree", "branch", "limb", "stump", "fallen tree", "tree down", "dead tree"]},
]
CATEGORY_BONUS = 3
DEPT_BY_KEY = {d["key"]: d for d in DEPTS}


def _score(d, q, ql, category):
    hits = [k for k in d["kw_ko"] if k in q] + [k for k in d["kw_en"] if re.search(rf"\b{re.escape(k)}(s|es)?\b", ql)]  # 영어 복수형 허용
    s = sum(min(len(k), 6) for k in hits)  # 긴 단어 하나가 이기지 않게 길이 상한 (sidewalk 같은 위치 단어 과대평가 방지)
    if category and category in d.get("cats", []):
        s += CATEGORY_BONUS; hits.append(f"유형: {category}")
    return s, hits


def route(question, category=None):
    """질문(+선택 유형) → {candidates: 최대 3곳, 일치도 순, basis: keyword | none}."""
    q = question or ""; ql = q.lower()
    scored = sorted(((*_score(d, q, ql, category), i, d) for i, d in enumerate(DEPTS)), key=lambda t: (-t[0], t[2]))
    scored = [t for t in scored if t[0] > 0][:3]
    total = sum(t[0] for t in scored)
    cands = [{"key": d["key"], "ko": d["ko"], "en": d["en"], "in311": d["in311"], "sr": d["sr"], "matched": h,
              "fit": round(100 * sc / total), "draft": None} for sc, h, _, d in scored]
    return {"candidates": cands, "basis": "keyword" if cands else "none"}


BOROUGHS = {"BROOKLYN": ["브루클린", "brooklyn"], "BRONX": ["브롱크스", "bronx"], "MANHATTAN": ["맨해튼", "맨하탄", "manhattan"],
            "QUEENS": ["퀸스", "queens"], "STATEN ISLAND": ["스태튼", "스테이튼", "staten"]}


def guess_borough(question):
    """글에 나온 지명으로 자치구 추정 (지연 예측 입력용). 담당자가 확인해야 저장된다."""
    ql = (question or "").lower()
    return next((b for b, kws in BOROUGHS.items() if any(k in ql for k in kws)), None)


CATEGORY_KW = [("Pothole", ["포트홀", "구멍", "pothole"]), ("Cave-in", ["함몰", "싱크홀", "꺼짐", "cave-in", "sinkhole"]),
               ("Rough, Pitted or Cracked Roads", ["균열", "갈라", "울퉁불퉁", "crack"]), ("Line/Marking - Faded", ["차선", "노면 표시", "marking"]),
               ("Guard Rail - Street", ["가드레일", "guard rail"]), ("Blocked - Construction", ["막혀", "통행", "차단", "blocked"]),
               ("Unsafe Worksite", ["공사", "작업장", "worksite", "construction"]), ("Plate Condition - Shifted", ["복공판", "철판", "steel plate"]),
               ("Failed Street Repair", ["보수 불량", "다시 파", "repair"])]


def guess_category(question):
    """글에 나온 단어로 311 유형(교통국 Street Condition) 추정. 여러 개 맞으면 목록 앞쪽 우선. 담당자가 확인해야 저장된다."""
    ql = (question or "").lower()
    return next((c for c, kws in CATEGORY_KW if any(k in ql for k in kws)), None)


ASK_AGAIN ="어떤 문제인지(예: 포트홀, 신호등 고장, 하수구 막힘)와 정확한 위치(주소나 교차로)를 함께 적어 다시 질문해 주세요."


def draft_answer(dept_key=None, typical_days=None, by_category=False):
    """민원인에게 보일 안내 초안 (한국어). 우리 기관 업무면 '배정했다', 아니면 연락처 안내. 담당자가 고쳐서 쓴다."""
    spec = DEPT_BY_KEY.get(dept_key)
    if spec is None:
        return "문의 감사합니다. 말씀하신 내용만으로는 관련 부서를 확인하기 어렵습니다. " + ASK_AGAIN
    if not spec["in311"]:
        return "문의 감사합니다. " + spec["action"]
    days = ""
    if typical_days is not None and by_category:  # 고른 유형이 이 부서 소관일 때만 과거 처리 일수를 붙인다
        days = " 같은 유형 민원은 과거에 보통 " + ("하루 이내" if typical_days < 1 else f"약 {typical_days}일") + " 안에 처리됐습니다."
    return (f"문의 감사합니다. 말씀하신 내용은 {spec['ko']} 업무로 판단되어 해당 부서에 배정했습니다.{days} "
            "처리 결과는 이 접수번호로 확인하실 수 있습니다.")


def assign_memo(c, question, eid=None, category=None, category_ko=None, typical_days=None, others=()):
    """부서에 보내는 배정 메모 초안: 왜 이 부서 업무로 판단했는지 근거를 함께 보낸다."""
    lines = [f"[배정 요청{f' #{eid}' if eid else ''}] {c['ko']} 업무로 판단됩니다.",
             f"- 민원 원문: {question.strip()}",
             f"- 민원인이 고른 유형: {f'{category_ko} / {category}' if category else '모름'}",
             f"- 판단 근거: {', '.join(c['matched'])} (일치도 {c['fit']}%)"]
    if typical_days is not None and any(h.startswith("유형:") for h in c["matched"]):
        lines.append(f"- 참고: 같은 유형 과거 처리 중앙값 {typical_days}일")
    if others:
        lines.append(f"- 다른 후보: {', '.join(others)}")
    lines.append("처리 후 접수번호로 민원인에게 회신해 주세요. 업무가 아니면 사유를 적어 반려해 주세요 (311 담당자에게 돌아옵니다).")
    return "\n".join(lines)


def recommend(question, category=None, typical_days=None, eid=None, category_ko=None):
    """후보 부서 (최대 3곳, 일치도 %) + 후보별 민원인 안내, 배정 메모 초안. AI 는 추천만, 배정은 담당자."""
    r = route(question, category)
    for c in r["candidates"]:
        c["draft"] = draft_answer(c["key"], typical_days, any(h.startswith("유형:") for h in c["matched"]))
        if c["in311"]:
            c["memo"] = assign_memo(c, question, eid, category, category_ko, typical_days, [x["ko"] for x in r["candidates"] if x is not c])
    pick = next((c for c in r["candidates"] if c["in311"]), None)  # 우리 기관 업무 중 일치도가 가장 높은 곳을 배정 추천
    r["ai_pick"] = pick["key"] if pick else None
    r["draft_none"] = draft_answer(None)
    return r
