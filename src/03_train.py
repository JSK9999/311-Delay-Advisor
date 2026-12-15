"""기준선 vs XGBoost 학습, 평가. 예측 대상 = 처리 시간(일), 지연 = 7일 초과(전체 상위 10% 지점).

기준선 B1: 유형(descriptor)별 중앙값.  B2: 유형×자치구 중앙값.  모델: XGBoost 회귀(log1p 시간) + XGBoost 분류(7일 초과).
평가(테스트 = 접수일 2026-06-01 이후): MAE, 중앙값 절대오차(일), 7일 초과 Recall/Precision(기준선은 '예측값 > 7일'로 판정).
숫자 계산, 예측은 전부 코드. 코드 출처: 직접 작성 (XGBoost, scikit-learn 오픈소스 사용).

사용: python src/03_train.py --data data/processed/clean.csv --out models
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

CAT = ["descriptor", "borough", "agency", "community_board", "open_data_channel_type", "zip3"]
NUM = ["weekday", "hour", "month", "is_weekend", "latitude", "longitude"]
DELAY_DAYS = 7


def featurize(df, cats=None):
    X = pd.DataFrame(index=df.index)
    df = df.copy()
    df["zip3"] = df["incident_zip"].astype(str).str.slice(0, 3)
    cats = cats or {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CAT}
    for c in CAT:
        X[c] = pd.Categorical(df[c].astype(str), categories=cats[c])
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    return X, cats


def metrics(y_days, pred_days, y_delay, delay_pred):
    return {"MAE_days": round(float(mean_absolute_error(y_days, pred_days)), 3),
            "MedAE_days": round(float(np.median(np.abs(y_days - pred_days))), 3),
            "delay_recall": round(float(recall_score(y_delay, delay_pred, zero_division=0)), 3),
            "delay_precision": round(float(precision_score(y_delay, delay_pred, zero_division=0)), 3),
            "delay_flag_rate": round(float(np.mean(delay_pred)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/clean.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--descriptor", default="", help="비우면 Street Condition 전체, 'Pothole' 등으로 한정 가능")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.data, low_memory=False, dtype={"incident_zip": str})
    if a.descriptor:
        df = df[df["descriptor"] == a.descriptor]
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    Xtr, cats = featurize(tr); Xte, _ = featurize(te, cats)
    ytr, yte = tr["days"].values, te["days"].values
    dtr, dte = (ytr > DELAY_DAYS).astype(int), (yte > DELAY_DAYS).astype(int)
    res = {"n_train": len(tr), "n_test": len(te), "delay_days": DELAY_DAYS, "test_delay_rate": round(float(dte.mean()), 3)}

    # 기준선 1: 유형별 중앙값
    med1 = tr.groupby("descriptor")["days"].median()
    p1 = te["descriptor"].map(med1).fillna(tr["days"].median()).values
    res["B1_descriptor_median"] = metrics(yte, p1, dte, (p1 > DELAY_DAYS).astype(int))
    # 기준선 2: 유형×자치구 중앙값
    med2 = tr.groupby(["descriptor", "borough"])["days"].median()
    p2 = np.array([med2.get((d, b), med1.get(d, tr["days"].median())) for d, b in zip(te["descriptor"], te["borough"])])
    res["B2_descriptor_borough_median"] = metrics(yte, p2, dte, (p2 > DELAY_DAYS).astype(int))

    # 기준선 3 (분류용 공정 비교): 유형×자치구의 과거 지연율로 순위를 매겨 상위 20% 를 위험 표시
    rate2 = tr.assign(d=dtr).groupby(["descriptor", "borough"])["d"].mean(); rate1 = tr.assign(d=dtr).groupby("descriptor")["d"].mean()
    r3 = np.array([rate2.get((d, b), rate1.get(d, dtr.mean())) for d, b in zip(te["descriptor"], te["borough"])])
    top3 = r3 >= np.quantile(r3, 0.8)
    res["B3_group_delay_rate_top20pct"] = {"delay_recall": round(float(recall_score(dte, top3)), 3), "delay_precision": round(float(precision_score(dte, top3)), 3),
                                           "delay_flag_rate": round(float(top3.mean()), 3), "AUC": round(float(roc_auc_score(dte, r3)), 3)}

    # XGBoost 회귀 (log1p 일)
    reg = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       enable_categorical=True, tree_method="hist", n_jobs=4, random_state=42)
    reg.fit(Xtr, np.log1p(ytr))
    pr = np.expm1(reg.predict(Xte))
    # XGBoost 분류 (7일 초과). 운영 임계값은 학습 데이터 안에서 '예측 양성 비율 ≈ 실제 지연 비율의 2배'로 정함
    clf = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        enable_categorical=True, tree_method="hist", n_jobs=4, random_state=42, eval_metric="logloss")
    clf.fit(Xtr, dtr)
    ptr = clf.predict_proba(Xtr)[:, 1]; thr = float(np.quantile(ptr, 1 - 2 * dtr.mean()))
    pte = clf.predict_proba(Xte)[:, 1]
    res["XGB_regression"] = metrics(yte, pr, dte, (pr > DELAY_DAYS).astype(int))
    res["XGB_classifier"] = {**metrics(yte, pr, dte, (pte >= thr).astype(int)), "AUC": round(float(roc_auc_score(dte, pte)), 3), "threshold": round(thr, 4)}
    # 상위 20% 위험 표시 (운영 관점: 담당자가 볼 수 있는 양) + 기준선 3 과 같은 표시 비율로 맞춘 비교
    top = pte >= np.quantile(pte, 0.8)
    res["XGB_classifier_top20pct"] = {"delay_recall": round(float(recall_score(dte, top)), 3), "delay_precision": round(float(precision_score(dte, top)), 3)}
    same = pte >= np.quantile(pte, 1 - top3.mean())
    res["XGB_classifier_matched_rate"] = {"flag_rate": round(float(same.mean()), 3), "delay_recall": round(float(recall_score(dte, same)), 3), "delay_precision": round(float(precision_score(dte, same)), 3)}
    imp = sorted(zip(Xtr.columns, clf.feature_importances_.round(3)), key=lambda x: -x[1])
    res["feature_importance_clf"] = [(c, float(v)) for c, v in imp]
    # 유형별 결과 (상위 3개 유형)
    res["by_descriptor"] = {}
    for d in te["descriptor"].value_counts().head(4).index:
        m = (te["descriptor"] == d).values
        res["by_descriptor"][d] = {"n": int(m.sum()), "B1_MAE": round(float(mean_absolute_error(yte[m], p1[m])), 3),
                                   "XGB_MAE": round(float(mean_absolute_error(yte[m], pr[m])), 3),
                                   "B1_recall": round(float(recall_score(dte[m], (p1[m] > DELAY_DAYS).astype(int), zero_division=0)), 3),
                                   "XGB_recall": round(float(recall_score(dte[m], (pte[m] >= thr).astype(int), zero_division=0)), 3)}
    joblib.dump({"reg": reg, "clf": clf, "cats": cats, "threshold": thr, "delay_days": DELAY_DAYS, "cat_cols": CAT, "num_cols": NUM,
                 "descriptor_median": med1.to_dict(), "train_until": "2026-05-31"}, os.path.join(a.out, "delay_model.joblib"))
    json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=2)
    for k in ("B1_descriptor_median", "B2_descriptor_borough_median", "B3_group_delay_rate_top20pct", "XGB_regression", "XGB_classifier", "XGB_classifier_top20pct", "XGB_classifier_matched_rate"):
        print(k, res[k])
    print("importance", imp[:6]); print("by_descriptor", json.dumps(res["by_descriptor"], ensure_ascii=False))


if __name__ == "__main__":
    main()
