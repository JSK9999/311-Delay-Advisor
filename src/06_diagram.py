"""아키텍처 다이어그램 1장 (SVG, 순수 파이썬). LLM 단계와 코드, DB 단계를 색으로 구분, 구성 요소에 기능 ID 표시. 코드 출처: 직접 작성.
사용: python src/06_diagram.py --out docs/figures/fig0_architecture.svg
"""
import argparse
import html

W, H = 980, 430
CODE, LLM, DATA, USER = "#dbe8f7", "#fde2c8", "#e8e8e8", "#e3f3df"


def box(x, y, w, h, title, lines, fill, fid=""):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="#555"/>'
    s += f'<text x="{x+10}" y="{y+22}" font-weight="bold" font-size="13">{html.escape(title)}</text>'
    if fid:
        s += f'<rect x="{x+w-54}" y="{y+8}" width="46" height="18" rx="4" fill="#333"/><text x="{x+w-31}" y="{y+21}" fill="white" font-size="11" text-anchor="middle">{fid}</text>'
    for i, l in enumerate(lines):
        s += f'<text x="{x+10}" y="{y+42+i*16}" font-size="12" fill="#333">{html.escape(l)}</text>'
    return s


def arrow(x1, y1, x2, y2, label=""):
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#444" stroke-width="1.6" marker-end="url(#a)"/>'
    if label:
        s += f'<text x="{(x1+x2)/2}" y="{(y1+y2)/2-6}" font-size="11" fill="#444" text-anchor="middle">{label}</text>'
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/figures/fig0_architecture.svg"); a = ap.parse_args()
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>',
         '<defs><marker id="a" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#444"/></marker></defs>',
         '<text x="490" y="24" text-anchor="middle" font-size="15" font-weight="bold">311 민원 처리 지연 예측 지원. 서비스 흐름과 구성 요소</text>']
    p.append(box(20, 60, 150, 90, "담당자", ["신규 민원 입력", "질문 입력", "결과 확인, 승인"], USER))
    p.append(box(210, 60, 170, 90, "C4 대시보드", ["dashboard.html", "예측, 근거 표시", "담당자 확인 버튼"], CODE, "F1 F2"))
    p.append(box(420, 60, 200, 90, "C2 FastAPI", ["POST /predict  [F1]", "POST /ask  [F2]", "POST /advise  [F1+F2]"], CODE, "C2"))
    p.append(box(660, 40, 300, 100, "C1 지연 예측 (코드, 모델)", ["XGBoost 분류: 7일 초과 확률 → 위험 등급", "XGBoost 회귀, 유형 중앙값: 예상 일수", "거절: 학습에 없는 유형 422"], CODE, "F1"))
    p.append(box(660, 160, 300, 90, "C3 규정 검색 (코드)", ["FAISS 벡터 검색(bge-small) 또는 BM25", "상위 3 문단 + 점수, 기준 미달이면 '근거 없음'"], CODE, "F2"))
    p.append(box(660, 270, 300, 90, "C3 LLM 설명 (LLM 단계, 유료/무료 전환)", ["OpenAI gpt-4o-mini 또는 로컬(Ollama, vLLM)", "검색된 문단만 읽고 3문장, 문단 id 인용", "근거 없으면 거절, 장애 시 문단만 반환"], LLM, "F2"))
    p.append(box(20, 290, 290, 100, "데이터, 모델 (오프라인)", ["NYC 311 CSV 26만 건 → 정제 24.7만", "학습 2024-01부터 2026-05까지 / 테스트 2026-06-", "delay_model.joblib, eval.json"], DATA))
    p.append(box(350, 290, 270, 100, "규정 문서 저장소", ["data/regulations/*.md (4개, 54문단)", "NYC311 안내, 감사원 청구, 행정법 7-201", "골든 Q&A 22문항"], DATA))
    p.append(box(210, 170, 170, 90, "C5 확인 기록 DB", ["POST /confirm → SQLite/MariaDB", "accept / override + 메모", "확인 전 자동 조치 없음"], CODE, "D4"))
    p += [arrow(170, 105, 210, 105), arrow(380, 105, 420, 105, "JSON"), arrow(620, 90, 660, 90, "특징"), arrow(620, 115, 660, 200, "질문"),
          arrow(810, 250, 810, 270, "문단"), arrow(660, 315, 560, 150, "설명"), arrow(165, 290, 740, 140, "모델 로드"), arrow(295, 150, 295, 170, "확인"), arrow(485, 290, 700, 250, "문단 색인")]
    p.append('<rect x="20" y="400" width="14" height="14" fill="#dbe8f7" stroke="#555"/><text x="40" y="412" font-size="12">코드, DB 단계 (숫자 계산, 예측, 검색)</text>'
             '<rect x="260" y="400" width="14" height="14" fill="#fde2c8" stroke="#555"/><text x="280" y="412" font-size="12">LLM 단계 (설명만)</text>'
             '<rect x="420" y="400" width="14" height="14" fill="#e8e8e8" stroke="#555"/><text x="440" y="412" font-size="12">데이터</text>'
             '<rect x="520" y="400" width="14" height="14" fill="#e3f3df" stroke="#555"/><text x="540" y="412" font-size="12">사람 (확인 단계)</text>')
    p.append("</svg>"); open(a.out, "w").write("".join(p)); print("saved", a.out)


if __name__ == "__main__":
    main()
