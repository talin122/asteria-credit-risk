"""Independent reference for the notebook-03 threshold metrics (F1/F2 cut-offs).

Re-trains the final recipe on the training split with the saved settings, then chooses cut-offs
on the training OOF predictions with sklearn's own precision_recall_curve / fbeta_score (not the
project's helpers) and scores the hold-out. Writes outputs/holdout_fbeta_metrics.csv, which
tests/test_08 compares against the notebook's table.

Run after notebook 03:  python tests/independent_fbeta_check.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C, features as F, modelling as M  # noqa: E402

M.EARLY_STOPPING = C.PRODUCTION["early_stopping"]
dev = pd.read_parquet(C.PROCESSED_DIR / "dev_features.parquet")
y = dev.pop("TARGET").astype(int)
X = dev.drop(columns=["CODE_GENDER"])
X = X.drop(columns=[c for c in F.RECENCY_FEATURES if c in X])
Xtr, Xho, ytr, yho = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE)

art = joblib.load(C.OUTPUT_DIR / "final_model.joblib")
fe, cats = art["features"], art["categorical"]
nums = [c for c in fe if c not in cats]
oof, ho = 0, 0
for k, w in art["recipe"].items():
    r = M.cross_validate(k, Xtr[fe], ytr, cats, nums, art["params"][k])
    oof = oof + w * r["oof"]
    ho = ho + w * M.fold_average_predict(r, Xho[fe])
lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
cal = LogisticRegression(C=1e6).fit(lo(oof).reshape(-1, 1), ytr)
po = cal.predict_proba(lo(oof).reshape(-1, 1))[:, 1]
p = cal.predict_proba(lo(ho).reshape(-1, 1))[:, 1]
reported = pd.read_csv(C.OUTPUT_DIR / "holdout_metrics.csv", index_col=0).iloc[-1].ROC_AUC
assert abs(roc_auc_score(yho, p) - reported) < 1e-4, "could not reproduce the notebook hold-out predictions"

pr, rc, th = precision_recall_curve(ytr, po)
fb = lambda b: (1 + b * b) * pr * rc / (b * b * pr + rc + 1e-12)
cut = {"0.50 (default)": 0.5, "Decline riskiest 10%": np.quantile(po, 0.9),
       "F1-optimal": th[np.argmax(fb(1)[:-1])], "Decline riskiest 20%": np.quantile(po, 0.8),
       "F2-optimal": th[np.argmax(fb(2)[:-1])]}
rows = []
for name, t in cut.items():
    yh = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yho, yh).ravel()
    rows.append({"cut-off": name, "PD threshold": t, "declined": yh.mean(), "precision": tp / max(tp + fp, 1),
                 "recall": tp / (tp + fn), "F1": fbeta_score(yho, yh, beta=1), "F2": fbeta_score(yho, yh, beta=2),
                 "TP": tp, "FP": fp, "FN": fn, "TN": tn})
out = pd.DataFrame(rows).set_index("cut-off")
out.to_csv(C.OUTPUT_DIR / "holdout_fbeta_metrics.csv")
print(f"reproduced hold-out AUC {roc_auc_score(yho, p):.4f}")
print(out.round(4).to_string())
