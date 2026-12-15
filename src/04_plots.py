"""EDA, 평가 그림을 순수 파이썬 SVG 로 생성 (matplotlib 없이). 코드 출처: 직접 작성.
사용: python src/04_plots.py --data data/processed/clean.csv --eval models/eval.json --out docs/figures
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

W, H, PAD = 640, 320, 56


def svg(parts, w=W, h=H):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif" font-size="12"><rect width="100%" height="100%" fill="white"/>' + "".join(parts) + "</svg>"


def bars(labels, values, title, ylabel, out, colors=None, fmt="{:.2f}"):
    n = len(values); vmax = max(values) * 1.15 or 1
    bw = (W - 2 * PAD) / n * 0.7; gap = (W - 2 * PAD) / n
    p = [f'<text x="{W/2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>',
         f'<line x1="{PAD}" y1="{H-PAD}" x2="{W-PAD}" y2="{H-PAD}" stroke="#333"/>', f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle" fill="#555">{ylabel}</text>']
    for i, (l, v) in enumerate(zip(labels, values)):
        x = PAD + i * gap + (gap - bw) / 2; hh = (H - 2 * PAD) * v / vmax; y = H - PAD - hh
        c = (colors or ["#4472c4"] * n)[i]
        p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{c}"/>')
        p.append(f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle">{fmt.format(v)}</text>')
        p.append(f'<text x="{x+bw/2:.1f}" y="{H-PAD+16}" text-anchor="middle" fill="#333">{l}</text>')
    open(out, "w").write(svg(p))


def hist(values, title, out, bins, xlabel):
    counts, edges = np.histogram(values, bins=bins); vmax = counts.max() * 1.1
    n = len(counts); gap = (W - 2 * PAD) / n
    p = [f'<text x="{W/2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>', f'<line x1="{PAD}" y1="{H-PAD}" x2="{W-PAD}" y2="{H-PAD}" stroke="#333"/>',
         f'<text x="{W/2}" y="{H-12}" text-anchor="middle" fill="#555">{xlabel}</text>', f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle" fill="#555">건수</text>']
    for i, c in enumerate(counts):
        x = PAD + i * gap; hh = (H - 2 * PAD) * c / vmax; y = H - PAD - hh
        p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{gap*0.9:.1f}" height="{hh:.1f}" fill="#4472c4"/>')
        if i % max(1, n // 8) == 0:
            p.append(f'<text x="{x:.1f}" y="{H-PAD+16}" text-anchor="middle" fill="#333">{edges[i]:g}</text>')
    open(out, "w").write(svg(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/clean.csv"); ap.add_argument("--eval", default="models/eval.json"); ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.data, low_memory=False); pot = df[df["descriptor"] == "Pothole"]
    hist(pot["days"].clip(upper=30).values, "그림 1. 포트홀 민원 처리 일수 분포 (30일에서 자름)", os.path.join(a.out, "fig1_pothole_days_hist.svg"), bins=30, xlabel="처리 일수")
    g = pot.groupby("borough")["days"].median().sort_values(ascending=False); bars(list(g.index), list(g.values), "그림 2. 자치구별 포트홀 처리 일수 중앙값", "일", os.path.join(a.out, "fig2_borough_median.svg"))
    wd = pot.groupby("weekday")["days"].median(); bars(["월", "화", "수", "목", "금", "토", "일"], list(wd.values), "그림 3. 접수 요일별 포트홀 처리 일수 중앙값", "일", os.path.join(a.out, "fig3_weekday_median.svg"))
    ev = json.load(open(a.eval))
    bars(["유형 중앙값", "유형×자치구 중앙값", "XGBoost 회귀"], [ev["B1_descriptor_median"]["MAE_days"], ev["B2_descriptor_borough_median"]["MAE_days"], ev["XGB_regression"]["MAE_days"]],
         "그림 4. 처리 일수 예측 오차 (MAE, 테스트 2026-06 이후)", "MAE (일)", os.path.join(a.out, "fig4_mae.svg"), colors=["#999", "#999", "#4472c4"])
    bars(["과거 지연율 상위 20%", "XGBoost 상위 20%"], [ev["B3_group_delay_rate_top20pct"]["delay_recall"], ev["XGB_classifier_top20pct"]["delay_recall"]],
         "그림 5. 7일 초과 민원 탐지 재현율 (위험 표시 20% 기준)", "Recall", os.path.join(a.out, "fig5_recall.svg"), colors=["#999", "#4472c4"])
    print("saved 5 figures ->", a.out)


if __name__ == "__main__":
    main()
