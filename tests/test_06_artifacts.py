"""Step 5 – end-to-end: notebooks, saved model, submission file, reported numbers."""
import json
import sys

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest

from conftest import C, F, ROOT
from src import modelling as M

OUT = C.OUTPUT_DIR


@pytest.mark.parametrize("nb", ["01_eda", "02_feature_engineering", "03_modelling", "04_bias_and_improvements",
                                "asteria_full_pipeline"])
def test_notebook_fully_executed_without_errors(nb):
    book = nbformat.read(ROOT / "notebooks" / f"{nb}.ipynb", 4)
    code = [c for c in book.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code), "unexecuted cells"
    errs = [o for c in code for o in c.outputs if o.get("output_type") == "error"]
    assert not errs, errs[0].get("ename")
    counts = [c.execution_count for c in code]
    assert counts == sorted(counts), "cells executed out of order"
    assert not any("PLACEHOLDER" in c.source for c in book.cells)


def test_full_pipeline_notebook_matches_the_four_notebooks():
    """The single-notebook version must contain exactly the four notebooks' cells, in run order,
    with a variable reset between parts. Fails if a notebook was edited without rebuilding
    (python scripts/build_full_notebook.py)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_full_notebook as B
    full = nbformat.read(ROOT / "notebooks" / "asteria_full_pipeline.ipynb", 4)
    parts = [nbformat.read(ROOT / "notebooks" / f, 4) for f, _ in B.PARTS]
    assert B.source_code_cells(full) == [c.source for p in parts for c in p.cells if c.cell_type == "code"]
    md_full = [c.source for c in full.cells if c.cell_type == "markdown"]
    for p in parts:
        md = [c.source for c in p.cells if c.cell_type == "markdown"]
        assert all(m in md_full for m in md)
    seps = [c for c in full.cells if B.RESET_TAG in c.metadata.get("tags", [])]
    assert len(seps) == len(B.PARTS) - 1 and all("%reset -f" in c.source for c in seps)


def test_submission_format():
    """Brief: exactly two columns with a header and no index, in template order;
    TARGET is the predicted class, 1 = repayment difficulty and 0 otherwise."""
    sub, tmpl = pd.read_csv(OUT / "predictions.csv"), pd.read_csv(C.TEMPLATE_PATH)
    assert list(sub.columns) == ["SK_ID_CURR", "TARGET"] == list(tmpl.columns)
    assert (sub.SK_ID_CURR.values == tmpl.SK_ID_CURR.values).all()
    assert sub.TARGET.dtype.kind == "i", "TARGET must be written as integers 0/1, not floats"
    assert set(sub.TARGET.unique()) == {0, 1}, "TARGET must be a binary class label"
    assert 0.05 < sub.TARGET.mean() < 0.25, "share predicted 1 is implausible for an F1-optimal cut-off"
    first_line = (OUT / "predictions.csv").read_text().splitlines()[0]
    assert first_line == "SK_ID_CURR,TARGET", "header must be exactly the two columns (no index column)"


def test_probability_file_is_separate_and_consistent():
    """Calibrated PDs are kept in a supporting file; the submission labels are PD >= cut-off."""
    sub = pd.read_csv(OUT / "predictions.csv")
    proba = pd.read_csv(OUT / "predictions_proba.csv")
    art = joblib.load(OUT / "final_model.joblib")
    assert list(proba.columns) == ["SK_ID_CURR", "PD"]
    assert (proba.SK_ID_CURR.values == sub.SK_ID_CURR.values).all()
    assert proba.PD.between(0, 1).all() and proba.PD.nunique() > 2900, "probabilities look degenerate"
    assert 0.06 < proba.PD.mean() < 0.10, "calibrated mean PD should be near the 8% default rate"
    assert ((proba.PD >= art["cutoff"]).astype(int).values == sub.TARGET.values).all()


def test_cutoff_recorded_and_consistent():
    """The cut-off is stored with the model and summary, follows the F1 rule, and sits near the
    training-split F1 cut-off that was validated on the hold-out."""
    art = joblib.load(OUT / "final_model.joblib")
    summary = json.load(open(OUT / "final_summary.json"))["submission"]
    thr = pd.read_csv(OUT / "holdout_threshold_metrics.csv", index_col=0)
    sub = pd.read_csv(OUT / "predictions.csv")
    assert "F1-optimal" in art["cutoff_rule"] and summary["cutoff_rule"] == art["cutoff_rule"]
    assert summary["cutoff"] == pytest.approx(art["cutoff"], abs=1e-6)
    assert summary["n_predicted_1"] == sub.TARGET.sum() and summary["n_eval"] == len(sub)
    assert 0.05 < art["cutoff"] < 0.5, "a 0.5 default cut-off would flag almost nobody at an 8% base rate"
    assert abs(art["cutoff"] - thr.loc["F1-optimal (train)", "PD_threshold"]) < 0.05
    assert abs(summary["dev_oof_at_cutoff"]["declined"] - sub.TARGET.mean()) < 0.03, \
        "eval flag rate should match the dev OOF flag rate at the same cut-off"
    lo, hi = summary["cutoff_bootstrap_90"]
    assert lo <= art["cutoff"] <= hi, "submitted cut-off outside its own bootstrap range"


def test_submitted_cutoff_generalises_to_holdout():
    """The 0/1 labels must be useful out of sample: hold-out F1 at the submitted cut-off close to
    the dev OOF F1, well above the 0.5-default F1, and precision well above the 8% base rate."""
    s = json.load(open(OUT / "final_summary.json"))["submission"]
    ho, oof = s["holdout_at_cutoff"], s["dev_oof_at_cutoff"]
    thr = pd.read_csv(OUT / "holdout_threshold_metrics.csv", index_col=0)
    assert abs(ho["F1"] - oof["F1"]) < 0.04, "F1 at the cut-off does not generalise"
    assert ho["F1"] > 5 * thr.loc["0.50 (default)", "F1"]
    assert ho["precision"] > 2.5 * 0.0807 and ho["recall"] > 0.35
    assert abs(ho["declined"] - oof["declined"]) < 0.03


def test_cached_features_match_fresh_build(dev_features, eval_features):
    cached = pd.read_parquet(C.PROCESSED_DIR / "dev_features.parquet")
    pd.testing.assert_frame_equal(cached, dev_features, check_dtype=False)
    cached_e = pd.read_parquet(C.PROCESSED_DIR / "eval_features.parquet")
    pd.testing.assert_frame_equal(cached_e, F.align_to(eval_features, list(cached_e.columns)), check_dtype=False)


def test_submission_reproducible_from_raw_data_and_saved_model(eval_features, dev_features):
    """Rebuild eval features from the raw CSVs, score with the saved model and cut-off, compare to both files."""
    art = joblib.load(OUT / "final_model.joblib")
    train_cols = [c for c in dev_features.columns if c not in ("TARGET", "CODE_GENDER")]
    assert set(art["features"]) <= set(train_cols)
    X = F.align_to(eval_features, train_cols)[art["features"]]
    raw = sum(w * np.mean([M.predict_proba(m, k, X) for m in art["models"][k]], axis=0)
              for k, w in art["recipe"].items())
    lp = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    p = art["calibrator"].predict_proba(lp.reshape(-1, 1))[:, 1]
    proba = pd.read_csv(OUT / "predictions_proba.csv").set_index("SK_ID_CURR").loc[X.index]
    assert np.allclose(p, proba.PD.values, atol=1e-9)
    sub = pd.read_csv(OUT / "predictions.csv").set_index("SK_ID_CURR").loc[X.index]
    assert ((p >= art["cutoff"]).astype(int) == sub.TARGET.values).all()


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
