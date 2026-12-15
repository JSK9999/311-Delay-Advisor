"""정제 + 가설 1, 2 확인. 기획서 4절 정제 절차 그대로.

1) status == Closed 이고 closed_date 있는 건만   2) 처리 시간 음수, 비정상(>365일) 제거
3) resolution_description 으로 실제 수리 / 확인 못함 / 중복, 이관 분류   4) 특정 일수에 몰린 일괄 종료 확인
5) 시간 순서로 학습(과거), 테스트(최근) 분리.   코드 출처: 직접 작성.

사용: python src/02_clean.py --raw data/raw/street_condition.csv --out data/processed
"""
import argparse
import json
import os
import re

import pandas as pd

RES_RULES = [  # (범주, 정규식) 순서대로 첫 매치
    ("duplicate", r"duplicate|already (?:been )?reported|previously reported"),
    ("referred", r"referred|forwarded|transferred|not (?:the )?responsib|another agency|jurisdiction"),
    ("not_found", r"could not (?:locate|find)|unable to (?:locate|find|access)|no (?:such|further) |did not observe|no condition|not found|insufficient"),
    ("repaired", r"repair|fixed|filled|patched|complet|resolved|corrected|work (?:was|has been) (?:done|performed)"),
    ("inspected_other", r"inspect|investigat|review|schedul|will be|has been assigned"),
]


def res_category(s):
    s = str(s).lower()
    for name, pat in RES_RULES:
        if re.search(pat, s):
            return name
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/street_condition.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--split-date", default="2026-06-01", help="이 날짜 이후 접수 = 테스트(최근)")
    ap.add_argument("--max-days", type=float, default=365)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.raw, dtype={"incident_zip": str, "unique_key": str}, low_memory=False)
    st = {"raw": len(df)}
    for c in ("created_date", "closed_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df[(df["status"] == "Closed") & df["closed_date"].notna() & df["created_date"].notna()].copy()
    st["closed_with_date"] = len(df)
    df["hours"] = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 3600
    df["days"] = df["hours"] / 24
    neg = (df["hours"] < 0).sum(); long = (df["days"] > a.max_days).sum()
    df = df[(df["hours"] >= 0) & (df["days"] <= a.max_days)].copy()
    st.update({"removed_negative": int(neg), "removed_over_max_days": int(long), "kept": len(df)})
    df["res_cat"] = df["resolution_description"].map(res_category)
    st["res_cat"] = df["res_cat"].value_counts().to_dict()
    # 일괄 종료 의심: 종료 일수 정수값 상위 집중도
    day_counts = df["days"].round().value_counts()
    st["top_closing_days"] = {int(k): int(v) for k, v in day_counts.head(5).items()}
    st["same_day_share"] = float((df["days"] < 1).mean())
    # 특징
    df["weekday"] = df["created_date"].dt.dayofweek
    df["hour"] = df["created_date"].dt.hour
    df["month"] = df["created_date"].dt.month
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["incident_zip"] = df["incident_zip"].fillna("").str.slice(0, 5)
    df["over15"] = (df["days"] > 15).astype(int)
    df["split"] = (df["created_date"] >= a.split_date).map({True: "test", False: "train"})
    st["split"] = df["split"].value_counts().to_dict()
    # 가설 1: 같은 유형 안 편차
    h1 = df.groupby("descriptor")["days"].agg(n="size", median="median", p90=lambda s: s.quantile(.9), over15=lambda s: (s > 15).mean()).sort_values("n", ascending=False).head(8)
    # 가설 2: 자치구, 요일, 시간, 기관별 중앙값 (포트홀)
    pot = df[df["descriptor"] == "Pothole"]
    h2 = {k: pot.groupby(k)["days"].median().round(1).to_dict() for k in ("borough", "weekday", "agency", "is_weekend")}
    h2["hour_bucket"] = pot.groupby(pd.cut(pot["hour"], [-1, 5, 11, 17, 23], labels=["0-5", "6-11", "12-17", "18-23"]), observed=True)["days"].median().round(1).to_dict()
    df.to_csv(os.path.join(a.out, "clean.csv"), index=False)
    json.dump({"stats": st, "h1_by_descriptor": h1.round(2).reset_index().to_dict("records"), "h2_pothole_median_days": h2},
              open(os.path.join(a.out, "eda.json"), "w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps(st, ensure_ascii=False, indent=1, default=str))
    print(h1.round(2).to_string())
    for k, v in h2.items():
        print(k, v)


if __name__ == "__main__":
    main()
