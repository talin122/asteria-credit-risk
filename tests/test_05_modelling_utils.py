"""Step 4 – modelling utilities: metrics, CV engine, blending, alignment."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from conftest import F
from src import modelling as M

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 2000)
P = np.clip(Y * 0.3 + rng.random(2000) * 0.7, 0, 1)


def test_credit_metrics_consistent():
    m = M.credit_metrics(Y, P)
    assert m["ROC_AUC"] == pytest.approx(roc_auc_score(Y, P))
    assert m["Gini"] == pytest.approx(2 * m["ROC_AUC"] - 1)
    assert m["Brier"] == pytest.approx(np.mean((P - Y) ** 2))


def test_ks_matches_manual_definition():
    thr = np.unique(P)
    tpr = np.array([(P[Y == 1] >= t).mean() for t in thr])
    fpr = np.array([(P[Y == 0] >= t).mean() for t in thr])
    assert M.ks_statistic(Y, P) == pytest.approx(np.max(tpr - fpr), abs=1e-3)


def test_decile_table_is_complete_and_sorted():
    d = M.decile_table(Y, P)
    assert d.applicants.sum() == len(Y) and d.defaults.sum() == Y.sum()
    assert d.cum_defaults_captured.iloc[-1] == pytest.approx(1)
    assert d.mean_pd.is_monotonic_decreasing


def test_blend_weight_search_finds_obvious_optimum():
    good, noise = P, rng.random(2000)
    w, auc = M.search_blend_weights({"good": good, "noise": noise}, Y)
    assert w["good"] >= 0.9 and auc >= roc_auc_score(Y, good) - 1e-9
    assert sum(w.values()) == pytest.approx(1)


@pytest.fixture(scope="module")
def small_cv(dev_features):
    X = dev_features.drop(columns="TARGET").iloc[:4000, :60]
    y = dev_features.TARGET.iloc[:4000]
    cats = F.categorical_columns(X)
    return X, y, M.cross_validate("lgbm", X, y, cats, [c for c in X if c not in cats], {"learning_rate": 0.1})


def test_cv_oof_covers_every_row_once(small_cv):
    X, y, r = small_cv
    assert len(r["oof"]) == len(y) and np.all((r["oof"] > 0) & (r["oof"] < 1))
    assert r["oof_auc"] == pytest.approx(roc_auc_score(y, r["oof"]))
    assert len(r["models"]) == 5 and all(b and b > 0 for b in r["best_iters"])


def test_fold_average_is_mean_of_fold_models(small_cv):
    X, y, r = small_cv
    avg = M.fold_average_predict(r, X.iloc[:50])
    manual = np.mean([M.predict_proba(m, "lgbm", X.iloc[:50]) for m in r["models"]], axis=0)
    assert np.allclose(avg, manual)


def test_lgbm_early_stopping_uses_auc_only(small_cv):
    """Regression test for the bug where log-loss stopped training after ~27 trees."""
    _, _, r = small_cv
    assert np.mean(r["best_iters"]) > 30


def test_cv_is_deterministic(small_cv):
    X, y, r = small_cv
    cats = F.categorical_columns(X)
    r2 = M.cross_validate("lgbm", X, y, cats, [c for c in X if c not in cats], {"learning_rate": 0.1})
    assert np.allclose(r["oof"], r2["oof"])


def test_align_to_fills_absent_category_shares_with_zero():
    df = pd.DataFrame({"HAS_PREV": [1, 0], "PREV_X_SHARE": [0.5, np.nan], "EXTRA": [1, 1]})
    cols = ["HAS_PREV", "PREV_X_SHARE", "PREV_Y_SHARE", "OTHER"]
    out = F.align_to(df, cols)
    assert list(out.columns) == cols
    assert out.PREV_Y_SHARE.tolist()[0] == 0 and np.isnan(out.PREV_Y_SHARE.iloc[1])
    assert out.OTHER.isna().all()
