"""아키텍처 다이어그램 1장 (SVG, 순수 파이썬). 코드 출처: 직접 작성.

가로 = 처리 흐름(담당자 → 화면 → API → 예측/검색 → 설명), 세로 = 단계 띠(사람 / 코드, DB / LLM / 데이터).
구성 요소마다 기능 ID(F1-F3)와 구성 요소 ID(C1-C6)를 표시한다.
사용: python src/06_diagram.py --out docs/figures/fig0_architecture.svg
"""
import argparse
import html

W, H = 1000, 690
LANE = {"human": "#e9f4e6", "code": "#e6eef9", "llm": "#fbead6", "data": "#eeeeee"}
EDGE = {"human": "#4e8a4a", "code": "#2b5aa6", "llm": "#b5651d", "data": "#777"}
ROWS = {"human": (46, 96), "code": (150, 378), "llm": (400, 490), "data": (520, 610)}


def esc(s):
    return html.escape(s)


def band(key, label):
    y0, y1 = ROWS[key]
    return (f'<rect x="20" y="{y0 - 10}" width="{W - 40}" height="{y1 - y0 + 20}" rx="10" fill="{LANE[key]}"/>'
            f'<text x="34" y="{y0 + 6}" font-size="11" font-weight="700" fill="{EDGE[key]}" letter-spacing=".06em">{esc(label)}</text>')


def box(x, y, w, h, kind, title, lines, cid="", fid=""):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#fff" stroke="{EDGE[kind]}" stroke-width="1.6"/>'
    s += f'<text x="{x + 12}" y="{y + 22}" font-size="13" font-weight="700">{esc(title)}</text>'
    tx = x + w - 10
    for tag, fill in ((fid, "#1f2937"), (cid, EDGE[kind])):
        if tag:
            tw = 10 + 7 * len(tag)
            s += f'<rect x="{tx - tw}" y="{y + 9}" width="{tw}" height="17" rx="4" fill="{fill}"/>'
            s += f'<text x="{tx - tw / 2}" y="{y + 21}" font-size="10.5" fill="#fff" text-anchor="middle" font-weight="700">{esc(tag)}</text>'
            tx -= tw + 6
    for i, l in enumerate(lines):
        s += f'<text x="{x + 12}" y="{y + 42 + i * 16}" font-size="12" fill="#333">{esc(l)}</text>'
    return s


def elbow(points, label="", dashed=False, lx=None, ly=None):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    s = f'<path d="{d}" stroke="#555" stroke-width="1.6" fill="none"{dash} marker-end="url(#a)"/>'
    if label:
        mx = lx if lx is not None else points[len(points) // 2][0]
        my = ly if ly is not None else points[len(points) // 2][1] - 6
        tw = 8 + 6.5 * len(label)
        s += f'<rect x="{mx - tw / 2}" y="{my - 10}" width="{tw}" height="14" rx="3" fill="#fff" opacity=".92"/>'
        s += f'<text x="{mx}" y="{my + 1}" font-size="11" fill="#444" text-anchor="middle">{esc(label)}</text>'
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/figures/fig0_architecture.svg"); a = ap.parse_args()
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<defs><marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#555"/></marker></defs>',
         f'<text x="{W / 2}" y="24" text-anchor="middle" font-size="15" font-weight="700">311 민원 처리 지연 예측 지원. 서비스 흐름과 구성 요소</text>']
    p += [band("human", "사람 (확인 단계)"), band("code", "코드, DB 단계 (숫자 계산, 예측, 검색, 저장)"), band("llm", "LLM 단계 (설명만)"), band("data", "데이터")]
    p.append(box(40, 52, 250, 44, "human", "311 담당자", ["접수함에서 분류, 배정, 예측 확인"]))
    p.append(box(330, 52, 250, 44, "human", "민원인 (citizen.html)", ["민원 접수, 접수번호로 처리 상황 확인"]))
    p.append(box(620, 52, 250, 44, "human", "배정받은 부서 (부서 화면)", ["수용, 반려(사유 필수), 처리 답변"]))
    p.append(box(40, 170, 200, 120, "code", "C4 대시보드", ["D1 통합 접수함 (모든 민원)", "부서 후보, 초안, 위험 등급, 근거", "배정 / 예측 수용 버튼", "부서 화면: 수용, 반려"], "C4", "F1-F3"))
    p.append(box(290, 170, 200, 120, "code", "C2 FastAPI", ["POST /predict  [F1]", "POST /ask  [F2]", "POST /advise  [F1+F2]", "POST /confirm  [C5]", "/escalations, /assign  [C6]"], "C2"))
    p.append(box(540, 158, 200, 60, "code", "C1 지연 예측 모델", ["XGBoost 분류: 7일 초과 확률", "학습에 없는 유형은 422 거절"], "C1", "F1"))
    p.append(box(540, 232, 200, 60, "code", "C3 규정 검색", ["FAISS 벡터 검색 (bge-small)", "상위 3문단, 기준 미달 시 근거 없음"], "C3", "F2"))
    p.append(box(790, 170, 190, 110, "code", "C5 확인 기록 DB", ["SQLite 기본, MariaDB 선택", "accept / override, 메모", "확인 전 자동 조치 없음"], "C5"))
    p.append(box(40, 300, 200, 78, "code", "C6 통합 접수함", ["311, 민원인 창구, 직접 접수 한 표", "routing.py: 부서 후보, 초안", "배정, 반려 이력, CSV(엑셀)"], "C6", "F3"))
    p.append(box(540, 410, 200, 70, "llm", "C3 LLM 설명", ["유료 OpenAI gpt-4o-mini 또는", "무료 로컬 Ollama / vLLM 전환", "문단만 읽고 설명, 문단 id 인용"], "", "F2"))
    p.append(box(540, 532, 200, 68, "data", "모델 파일, 학습 데이터", ["NYC 311 민원 24.7만 건 (2024-2026)", "delay_model.joblib, eval.json"]))
    p.append(box(290, 532, 200, 68, "data", "규정 문서 저장소", ["NYC311 안내, 감사원 청구 안내,", "행정법 7-201 해설. 54문단"]))
    # 흐름 화살표 (직각). 세로 통로 x=760(C1/C3 오른쪽, C5 왼쪽)로 데이터 선을 올려 상자를 가로지르지 않게 한다
    p.append(elbow([(165, 96), (165, 170)], "분류, 배정", lx=215, ly=135))
    p.append(elbow([(455, 96), (455, 170)], "민원 접수", lx=400, ly=135))
    p.append(elbow([(745, 96), (745, 140), (475, 140), (475, 170)], "수용, 반려", lx=640, ly=134))
    p.append(elbow([(240, 225), (290, 225)], "JSON", lx=265, ly=214))
    p.append(elbow([(490, 200), (515, 200), (515, 188), (540, 188)], "특징", lx=515, ly=176))
    p.append(elbow([(490, 250), (515, 250), (515, 262), (540, 262)], "질문", lx=515, ly=282))
    p.append(elbow([(640, 292), (640, 410)], "검색된 문단", lx=700, ly=394))
    p.append(elbow([(540, 450), (505, 450), (505, 275), (490, 275)], "설명 문장", lx=505, ly=420))
    p.append(elbow([(390, 290), (390, 310), (885, 310), (885, 280)], "담당자 확인 저장", lx=450, ly=303))
    p.append(elbow([(330, 290), (330, 340), (240, 340)], "민원 등록, 배정", lx=330, ly=362))
    p.append(elbow([(640, 532), (640, 506), (765, 506), (765, 188), (740, 188)], "모델 로드", lx=700, ly=499, dashed=True))
    p.append(elbow([(390, 532), (390, 516), (775, 516), (775, 262), (740, 262)], "문단 색인", lx=470, ly=509, dashed=True))
    # 범례: ID 뜻 (추적표와 같은 번호)
    p.append(f'<rect x="20" y="636" width="{W - 40}" height="44" rx="8" fill="#fff" stroke="#d6dae0"/>')
    p.append('<rect x="34" y="646" width="26" height="15" rx="3" fill="#1f2937"/><text x="47" y="657" font-size="10" fill="#fff" text-anchor="middle" font-weight="700">F1</text>')
    p.append('<text x="68" y="658" font-size="12" fill="#333">= AI 기능 번호.  F1 지연 위험 예측 (오래 걸릴 민원을 접수 때 구분),  F2 규정 근거 안내 (출처와 함께),  F3 유사 부서 추천과 안내문 초안 (배정은 담당자)</text>')
    p.append('<rect x="34" y="664" width="26" height="15" rx="3" fill="#2b5aa6"/><text x="47" y="675" font-size="10" fill="#fff" text-anchor="middle" font-weight="700">C1</text>')
    p.append('<text x="68" y="676" font-size="12" fill="#333">= 구성 요소 번호 (C1 예측 모델, C2 API, C3 규정 검색과 설명, C4 화면, C5 확인 기록, C6 통합 접수함). 추적표와 같은 번호</text>')
    p.append("</svg>")
    open(a.out, "w", encoding="utf-8").write("".join(p)); print("saved", a.out)


if __name__ == "__main__":
    main()
