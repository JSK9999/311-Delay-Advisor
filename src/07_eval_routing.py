"""유사 부서 추천(F3) 평가와 시연용 접수함 채우기. 코드 출처: 직접 작성 (Sprint 2).

데이터: data/synthetic_citizen.jsonl, 민원인 역할 에이전트 3개가 쓴 영어 민원 300건 (batch: road | other_agency | mixed).
지표 M3: ① 부서 후보 없음 비율(300건) ② 주제가 하나인 글에서 1순위, 3순위 안 정답률. 정답은 글을 쓸 때 붙인 topic 을 부서로 바꾼 것.
--seed: 같은 300건을 서비스와 같은 규칙으로 통합 접수함(DB)에 넣는다. 규정 검색에서 근거가 있으면 ai_answered,
        없으면 no_passage 로 표시하고 LLM 은 부르지 않는다. 접수 시각은 최근 21일에 흩뿌리고 처리 이력에 합성 데이터임을 남긴다.

사용: python src/07_eval_routing.py            (평가만)
      python src/07_eval_routing.py --seed     (평가 + 접수함 채우기, DB_URL 이 가리키는 DB)
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from api.routing import route  # noqa: E402

DATA = os.path.join(ROOT, "data", "synthetic_citizen.jsonl")
# topic 첫 단어 → 정답 부서. 두 문제가 섞인 글(topic 에 " + ")과 여기 없는 topic 은 정답률 계산에서 뺀다
TOPIC_DEPT = {"pothole": "dot_maint", "cave": "dot_maint", "cracked": "dot_maint", "rough": "dot_maint", "plate": "dot_construction",
              "road": "dot_construction", "construction": "dot_construction", "unsafe": "dot_construction", "traffic": "dot_signal",
              "sidewalk": "dot_safety", "crosswalk": "dot_safety", "speed": "dot_safety", "sewer": "dep", "catch": "dep", "hydrant": "dep",
              "garbage": "dsny", "snow": "dsny", "blocked": "nypd", "abandoned": "nypd", "tree": "parks", "mailbox": "usps", "scaffolding": "dob"}


def evaluate(rows):
    none = 0; n = top1 = top3 = 0
    for r in rows:
        cands = [c["key"] for c in route(r["text"], r.get("category"))["candidates"]]
        none += not cands
        want = TOPIC_DEPT.get(r["topic"].split("_")[0].split(" ")[0])
        if want and " + " not in r["topic"]:
            n += 1; top1 += cands[:1] == [want]; top3 += want in cands
    print(f"부서 후보 없음: {none}/{len(rows)} ({none / len(rows):.0%})")
    print(f"주제 하나인 {n}건: 1순위 정답률 {top1 / n:.0%}, 3순위 안 정답률 {top3 / n:.0%}")


def seed(rows):
    os.environ["LLM_PROVIDER"] = ""  # LLM 을 부르지 않음 (수백 건을 1분씩 돌릴 수 없어서). 근거 유무만 서비스와 같은 기준으로
    from api.main import REGS, Escalation, Session, engine, valid_category
    random.seed(311)
    now = datetime.now(); answered = 0
    with Session(engine) as s:
        for r in rows:
            ps = REGS.search(r["text"].strip(), k=3); answered += bool(ps)
            t = now - timedelta(minutes=random.randint(30, 21 * 24 * 60))
            note = f"AI 문서 안내 가능 (LLM 미실행, 근거 {', '.join(p['id'] for p in ps)})" if ps else "민원인 창구 접수 (AI 답변 불가)"
            s.add(Escalation(source="citizen", asker="citizen", lang="en", question=r["text"].strip(), reason="ai_answered" if ps else "no_passage",
                             category=valid_category(r.get("category")), created_at=t, status="open",
                             log=f"{t.isoformat(sep=' ', timespec='minutes')} 합성 테스트 데이터 ({r['topic']}). {note}\n"))
        s.commit()
    print(f"접수함에 {len(rows)}건 등록: AI 문서 안내 가능 {answered}, AI 답변 불가 {len(rows) - answered}")


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(DATA, encoding="utf-8") if line.strip()]
    evaluate(rows)
    if "--seed" in sys.argv:
        seed(rows)
