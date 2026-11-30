"""Step 5 – end-to-end: notebooks, saved model, submission file, reported numbers."""
import json

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest

from conftest import C, F, ROOT
from src import modelling as M

OUT = C.OUTPUT_DIR


@pytest.mark.parametrize("nb", ["01_eda", "02_feature_engineering", "03_modelling", "04_bias_and_improvements"])
def test_notebook_fully_executed_without_errors(nb):
    book = nbformat.read(ROOT / "notebooks" / f"{nb}.ipynb", 4)
    code = [c for c in book.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code), "unexecuted cells"
    errs = [o for c in code for o in c.outputs if o.get("output_type") == "error"]
    assert not errs, errs[0].get("ename")
    counts = [c.execution_count for c in code]
    assert counts == sorted(counts), "cells executed out of order"
    assert not any("PLACEHOLDER" in c.source for c in book.cells)


def test_submission_format():
    sub, tmpl = pd.read_csv(OUT / "predictions.csv"), pd.read_csv(C.TEMPLATE_PATH)
    assert list(sub.columns) == ["SK_ID_CURR", "TARGET"]
    assert (sub.SK_ID_CURR.values == tmpl.SK_ID_CURR.values).all()
    assert sub.TARGET.notna().all() and sub.TARGET.between(0, 1).all()
    assert sub.TARGET.nunique() > 2900, "predictions look degenerate"
    assert 0.06 < sub.TARGET.mean() < 0.10


def test_cached_features_match_fresh_build(dev_features, eval_features):
    cached = pd.read_parquet(C.PROCESSED_DIR / "dev_features.parquet")
    pd.testing.assert_frame_equal(cached, dev_features, check_dtype=False)
    cached_e = pd.read_parquet(C.PROCESSED_DIR / "eval_features.parquet")
    pd.testing.assert_frame_equal(cached_e, F.align_to(eval_features, list(cached_e.columns)), check_dtype=False)


def test_submission_reproducible_from_raw_data_and_saved_model(eval_features, dev_features):
    """Rebuild eval features from the raw CSVs, score with the saved model, compare to the file."""
    art = joblib.load(OUT / "final_model.joblib")
    train_cols = [c for c in dev_features.columns if c not in ("TARGET", "CODE_GENDER")]
    assert set(art["features"]) <= set(train_cols)
    X = F.align_to(eval_features, train_cols)[art["features"]]
    raw = sum(w * np.mean([M.predict_proba(m, k, X) for m in art["models"][k]], axis=0)
              for k, w in art["recipe"].items())
    lp = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    p = art["calibrator"].predict_proba(lp.reshape(-1, 1))[:, 1]
    sub = pd.read_csv(OUT / "predictions.csv").set_index("SK_ID_CURR").loc[X.index]
    assert np.allclose(p, sub.TARGET.values, atol=1e-9)


def test_saved_model_excludes_protected_attribute_and_ids():
    art = joblib.load(OUT / "final_model.joblib")
    assert "CODE_GENDER" not in art["features"]
    assert not [f for f in art["features"] if f.startswith("SK_ID") or f == "TARGET"]
    assert abs(sum(art["recipe"].values()) - 1) < 1e-9


def test_reported_numbers_are_consistent():
    summary = json.load(open(OUT / "final_summary.json"))
    ho = pd.read_csv(OUT / "holdout_metrics.csv", index_col=0)
    feats = (OUT / "selected_features.txt").read_text().split("\n")
    assert summary["n_features"] == len(feats)
    final = ho.iloc[-1]
    assert summary["holdout"]["ROC_AUC"] == pytest.approx(final.ROC_AUC, abs=1e-4)
    assert final.Gini == pytest.approx(2 * final.ROC_AUC - 1, abs=1e-6)
    assert 0.70 < final.ROC_AUC < 0.85, "hold-out AUC outside plausible range"
    assert final.Brier < final.Brier_baseline, "calibrated model must beat the no-skill Brier"
    cv = pd.read_csv(OUT / "model_comparison_cv.csv", index_col=0)
    assert (cv.loc[cv.index != "Dummy (prior)", "CV_AUC_mean"] > 0.74).all()


def test_holdout_auc_close_to_cv_auc():
    """A large CV-vs-hold-out gap would indicate over-tuning or leakage."""
    ho = pd.read_csv(OUT / "holdout_metrics.csv", index_col=0)
    cv = pd.read_csv(OUT / "model_comparison_cv.csv", index_col=0)
    for m in ["Logistic Regression", "LightGBM", "XGBoost"]:
        assert abs(ho.loc[m, "ROC_AUC"] - cv.loc[m, "CV_AUC_mean"]) < 0.02, m


def test_production_model_matches_fixed_configuration():
    """The submitted model must follow src/config.PRODUCTION, never notebook 04's run-specific verdicts."""
    prod = C.PRODUCTION
    art = joblib.load(OUT / "final_model.joblib")
    if not prod["use_recency"]:
        assert not set(art["features"]) & set(F.RECENCY_FEATURES)
    for k, models in art["models"].items():
        assert all(isinstance(m, M.SeedBag) == (prod["n_seeds"] > 1) for m in models), k
        assert all(m.steps[0][0] != "te" for m in models if hasattr(m, "steps")) or prod["te_cols"]
    cached = pd.read_parquet(C.PROCESSED_DIR / "dev_features.parquet")
    fresh = F.build_features(C.DEV_DIR, "loan_applications.csv", verbose=False, dedup_previous=prod["dedup_previous"])
    assert cached["PREV_COUNT"].equals(fresh["PREV_COUNT"]), "feature cache not built with the production dedup setting"


def test_notebook_03_does_not_read_notebook_04_output():
    """Guards against re-introducing the circular dependency found in the clean-room run."""
    nb = nbformat.read(ROOT / "notebooks" / "03_modelling.ipynb", 4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "experiment_results.json" not in code and "experiment_config.json" not in code
    assert "C.PRODUCTION" in code
