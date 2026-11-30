"""Step 7 – threshold metrics: accuracy, F1, F2 (helpers + notebook outputs)."""
import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, fbeta_score, matthews_corrcoef,
                             precision_score, recall_score)

from conftest import C, ROOT
from src import modelling as M

rng = np.random.default_rng(1)
Y = (rng.random(5000) < 0.08).astype(int)
P = np.clip(0.05 + 0.25 * Y + rng.normal(0, 0.12, 5000), 0.001, 0.999)
OUT = C.OUTPUT_DIR


# ----------------------------------------------------------------- helpers
@pytest.mark.parametrize("beta", [0.5, 1, 2])
def test_fbeta_from_counts_matches_sklearn(beta):
    yh = (P >= 0.2).astype(int)
    tp, fp, fn = ((yh == 1) & (Y == 1)).sum(), ((yh == 1) & (Y == 0)).sum(), ((yh == 0) & (Y == 1)).sum()
    assert M.fbeta_from_counts(tp, fp, fn, beta) == pytest.approx(fbeta_score(Y, yh, beta=beta))


def test_fbeta_degenerate_cases():
    assert M.fbeta_from_counts(0, 0, 0, 2) == 0.0          # nothing predicted, nothing to find
    assert M.fbeta_from_counts(10, 0, 0, 2) == 1.0         # perfect


def test_threshold_metrics_match_sklearn():
    t = M.threshold_metrics(Y, P, {"a": 0.15, "b": 0.3})
    for name, thr in [("a", 0.15), ("b", 0.3)]:
        yh = (P >= thr).astype(int)
        r = t.loc[name]
        assert r.TP + r.FP + r.FN + r.TN == len(Y)
        assert r.accuracy == pytest.approx(accuracy_score(Y, yh))
        assert r.balanced_accuracy == pytest.approx(balanced_accuracy_score(Y, yh))
        assert r.precision == pytest.approx(precision_score(Y, yh))
        assert r.recall == pytest.approx(recall_score(Y, yh))
        assert r.F1 == pytest.approx(fbeta_score(Y, yh, beta=1))
        assert r.F2 == pytest.approx(fbeta_score(Y, yh, beta=2))
        assert r.MCC == pytest.approx(matthews_corrcoef(Y, yh))


@pytest.mark.parametrize("beta", [1, 2])
def test_best_fbeta_threshold_is_the_maximiser(beta):
    t = M.best_fbeta_threshold(Y, P, beta)
    best = fbeta_score(Y, (P >= t).astype(int), beta=beta)
    for cand in np.quantile(P, np.linspace(0.5, 0.995, 200)):
        assert fbeta_score(Y, (P >= cand).astype(int), beta=beta) <= best + 1e-9


def test_f2_cutoff_not_above_f1_cutoff():
    """Weighting recall more can only move the optimal cut-off down (decline more)."""
    assert M.best_fbeta_threshold(Y, P, 2) <= M.best_fbeta_threshold(Y, P, 1)


# ----------------------------------------------------------------- notebook outputs
@pytest.fixture(scope="module")
def nb_thr():
    return pd.read_csv(OUT / "holdout_threshold_metrics.csv", index_col=0)


def test_notebook_threshold_table_complete_and_internally_consistent(nb_thr):
    need = {"PD_threshold", "accuracy", "precision", "recall", "F1", "F2", "F1_train", "F2_train", "TP", "FP", "FN", "TN"}
    assert need <= set(nb_thr.columns)
    assert {"F1-optimal (train)", "F2-optimal (train)", "decline riskiest 10%"} <= set(nb_thr.index)
    for _, r in nb_thr.iterrows():
        assert r.TP + r.FP + r.FN + r.TN == 5400                        # hold-out size
        assert r.TP + r.FN == 436                                       # hold-out defaulters
        assert r.F1 == pytest.approx(M.fbeta_from_counts(r.TP, r.FP, r.FN, 1))
        assert r.F2 == pytest.approx(M.fbeta_from_counts(r.TP, r.FP, r.FN, 2))
        assert r.accuracy == pytest.approx((r.TP + r.TN) / 5400)


def test_notebook_cutoffs_agree_with_independent_calculation(nb_thr):
    """Cross-check against outputs/holdout_fbeta_metrics.csv, produced by a separate script that
    re-trained the models and chose cut-offs on training OOF with sklearn's precision_recall_curve."""
    ind = pd.read_csv(OUT / "holdout_fbeta_metrics.csv", index_col=0)
    pairs = {"F1-optimal (train)": "F1-optimal", "F2-optimal (train)": "F2-optimal",
             "decline riskiest 10%": "Decline riskiest 10%", "decline riskiest 20%": "Decline riskiest 20%"}
    for nb_name, ind_name in pairs.items():
        assert nb_thr.loc[nb_name, "PD_threshold"] == pytest.approx(ind.loc[ind_name, "PD threshold"], abs=1e-9)
        assert nb_thr.loc[nb_name, "F1"] == pytest.approx(ind.loc[ind_name, "F1"], abs=1e-9)
        assert nb_thr.loc[nb_name, "F2"] == pytest.approx(ind.loc[ind_name, "F2"], abs=1e-9)
        assert nb_thr.loc[nb_name, "TP"] == ind.loc[ind_name, "TP"]


def test_optimal_cutoffs_generalise(nb_thr):
    """Cut-offs chosen on training OOF should give similar F-scores on the hold-out (no overfit)."""
    for b in (1, 2):
        r = nb_thr.loc[f"F{b}-optimal (train)"]
        assert abs(r[f"F{b}"] - r[f"F{b}_train"]) < 0.03
    assert nb_thr.loc["F2-optimal (train)", "PD_threshold"] <= nb_thr.loc["F1-optimal (train)", "PD_threshold"]
    assert nb_thr.loc["F2-optimal (train)", "recall"] > nb_thr.loc["F1-optimal (train)", "recall"]


def test_model_beats_random_on_f_scores(nb_thr):
    """A random decliner at the same decline rate has precision = base rate; the model must beat it."""
    base = 436 / 5400
    for _, r in nb_thr.iterrows():
        if r.declined < 0.05:
            continue
        rand_f2 = M.fbeta_from_counts(base * r.declined * 5400, (1 - base) * r.declined * 5400,
                                      436 - base * r.declined * 5400, 2)
        assert r.F2 > 1.5 * rand_f2


def test_notebook_has_executed_f1_f2_section():
    nb = nbformat.read(ROOT / "notebooks" / "03_modelling.ipynb", 4)
    cells = [c for c in nb.cells if c.cell_type == "code" and "best_fbeta_threshold" in c.source]
    assert cells and cells[0].execution_count is not None and cells[0].outputs
    assert "y_ho" not in cells[0].source.split("thr_ho")[0], "cut-offs must be chosen before touching the hold-out"


# ----------------------------------------------------------------- bootstrap confidence intervals
def test_bootstrap_ci_contains_estimate_and_detects_differences():
    good, noise = P, rng.random(5000)
    ci = M.bootstrap_ci(Y, good, compare={"noise": noise, "self": good}, n_boot=300)
    for m in ["ROC_AUC", "Gini", "PR_AUC", "Brier"]:
        assert ci.loc[m, "ci_low"] <= ci.loc[m, "estimate"] <= ci.loc[m, "ci_high"]
    assert ci.loc["Gini", "estimate"] == pytest.approx(2 * ci.loc["ROC_AUC", "estimate"] - 1)
    assert bool(ci.loc["AUC diff vs noise", "significant"])                    # clearly better than noise
    assert ci.loc["AUC diff vs self", "ci_low"] == ci.loc["AUC diff vs self", "ci_high"] == 0
    assert not bool(ci.loc["AUC diff vs self", "significant"])


def test_notebook_bootstrap_ci_consistent_with_reported_metrics():
    ci = pd.read_csv(OUT / "holdout_bootstrap_ci.csv", index_col=0)
    ho = pd.read_csv(OUT / "holdout_metrics.csv", index_col=0).iloc[-1]
    assert ci.loc["ROC_AUC", "estimate"] == pytest.approx(ho.ROC_AUC, abs=1e-4)
    assert ci.loc["Brier", "estimate"] == pytest.approx(ho.Brier, abs=1e-4)
    assert ci.loc["ROC_AUC", "ci_low"] < ho.ROC_AUC < ci.loc["ROC_AUC", "ci_high"]
    assert 0.01 < ci.loc["ROC_AUC", "ci_high"] - ci.loc["ROC_AUC", "ci_low"] < 0.08    # plausible width for n=5,400
