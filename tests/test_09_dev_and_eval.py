"""Step 8 – every data-level guarantee checked on BOTH datasets, plus dev-vs-eval consistency.

The 3,000 submitted predictions are made on evaluation features, so the evaluation pipeline must
be verified as rigorously as the development one, not just the final file format.
"""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from conftest import C, F
from src import modelling as M

SENT = 365243


# ----------------------------------------------------------------- data contract (both)
def test_every_column_documented(ds):
    dd = pd.read_csv(C.DICTIONARY_PATH, encoding="utf-8-sig")
    for t, df in ds.raw.items():
        missing = set(df.columns) - set(dd.Row)
        assert not missing, f"{ds.name}/{t}: undocumented {missing}"


def test_loan_belongs_to_same_applicant_everywhere(ds):
    owner = ds.raw["prev"].set_index("SK_ID_PREV").SK_ID_CURR
    for k in ["pos", "inst", "cc"]:
        m = ds.raw[k][["SK_ID_PREV", "SK_ID_CURR"]].drop_duplicates()
        assert m.SK_ID_PREV.is_unique, f"{ds.name}/{k}: a loan maps to several applicants"
        m = m[m.SK_ID_PREV.isin(owner.index)]
        assert (m.SK_ID_CURR.values == owner.loc[m.SK_ID_PREV].values).all(), f"{ds.name}/{k}"


def test_target_present_only_in_development(raw_dev, raw_eval, eval_features):
    assert "TARGET" in raw_dev["app"] and "TARGET" not in raw_eval["app"]
    assert "TARGET" not in eval_features


def test_child_ids_do_not_cross_datasets(raw_dev, raw_eval):
    for k, key in [("prev", "SK_ID_PREV"), ("bureau", "SK_ID_BUREAU")]:
        assert not set(raw_dev[k][key]) & set(raw_eval[k][key]), f"{k} records shared between dev and eval"


# ----------------------------------------------------------------- cleaning invariants (both)
def test_cleaning_invariants_hold(ds):
    f = ds.feats
    num = f.select_dtypes("number")
    assert not np.isinf(num.values).any(), f"{ds.name}: infinite values"
    assert not (num == SENT).any().any(), f"{ds.name}: 365243 sentinel survived cleaning"
    assert (f.DAYS_EMPLOYED.dropna() < 0).all()
    assert int(f.FLAG_DAYS_EMPLOYED_ANOM.sum()) == int((ds.raw["app"].DAYS_EMPLOYED == SENT).sum())
    assert not (f.ORGANIZATION_TYPE == "XNA").any()
    assert f.index.is_unique and set(f.index) == set(ds.raw["app"].SK_ID_CURR)
    assert f["POS_INSTALMENT_PROGRESS_MEAN"].dropna().between(0, 1).all()


def test_no_future_information(ds):
    b = F.clean_bureau(ds.raw["bureau"])
    assert (b.DAYS_CREDIT <= 0).all() and (b.DAYS_CREDIT_UPDATE.dropna() <= 0).all()
    assert (b.DAYS_ENDDATE_FACT.dropna() <= 0).all()
    assert (b.DAYS_CREDIT_ENDDATE.dropna() <= F.MAX_FUTURE_DAYS).all()
    assert (F.clean_previous(ds.raw["prev"]).DAYS_DECISION < 0).all()
    assert (ds.raw["inst"].DAYS_INSTALMENT < 0).all()


def test_row_independence(ds):
    """Features for an applicant don't depend on which other applicants are present, so the
    3,000 evaluation applicants get exactly the features they'd get in any other batch."""
    app = ds.raw["app"]
    ids = set(app.SK_ID_CURR.sample(min(800, len(app) // 3), random_state=3))
    bur = set(ds.raw["bureau"].loc[ds.raw["bureau"].SK_ID_CURR.isin(ids), "SK_ID_BUREAU"])
    sub = {k: (v[v.SK_ID_BUREAU.isin(bur)] if k == "bureau_bal" else v[v.SK_ID_CURR.isin(ids)])
           for k, v in ds.raw.items()}
    small = F.build_features_from_tables(sub, verbose=False)
    common = [c for c in small.columns if c in ds.feats.columns]
    a, b = small[common].select_dtypes("number"), ds.feats.loc[small.index, common].select_dtypes("number")
    assert (~np.isclose(a, b, equal_nan=True)).sum().sum() == 0


# ----------------------------------------------------------------- schema alignment
@pytest.fixture(scope="module")
def model():
    return joblib.load(C.OUTPUT_DIR / "final_model.joblib")


def test_eval_aligns_to_training_schema(dev_features, eval_features, model):
    train_cols = [c for c in dev_features.columns if c not in ("TARGET", "CODE_GENDER")]
    X = F.align_to(eval_features, train_cols)
    assert list(X.columns) == train_cols
    missing_in_eval = set(train_cols) - set(eval_features.columns)
    assert missing_in_eval <= {c for c in train_cols if c.endswith("_SHARE")}, missing_in_eval
    assert not set(model["features"]) & missing_in_eval, "a model feature never occurs in eval"
    for c in model["features"]:
        assert X[c].dtype.kind == dev_features[c].dtype.kind or X[c].dtype.kind in "OUSb", c


# ----------------------------------------------------------------- dev vs eval drift
def test_missingness_similar_for_model_features(dev_features, eval_features, model):
    gap = (dev_features[model["features"]].isna().mean() - eval_features[model["features"]].isna().mean()).abs()
    assert gap.max() < 0.05, gap.sort_values().tail(3)


def test_categorical_levels_seen_in_development(dev_features, eval_features, model):
    for c in model["categorical"]:
        unseen = ~eval_features[c].dropna().isin(set(dev_features[c].dropna()))
        assert unseen.mean() < 0.01, f"{c}: {unseen.mean():.1%} of eval values never seen in dev"


def test_adversarial_validation_no_drift(dev_features, eval_features, model):
    """A classifier shouldn't be able to tell dev rows from eval rows on the model's features."""
    feats = model["features"]
    X = pd.concat([dev_features[feats], F.align_to(eval_features, list(dev_features.columns))[feats]])
    y = pd.Series([0] * len(dev_features) + [1] * len(eval_features), index=X.index)
    cats = [c for c in model["categorical"] if c in feats]
    r = M.cross_validate("lgbm", X, y, cats, [c for c in feats if c not in cats],
                         {"learning_rate": 0.05, "n_estimators": 400}, n_splits=3)
    assert r["oof_auc"] < 0.60, f"dev/eval distinguishable: AUC {r['oof_auc']:.3f}"


# ----------------------------------------------------------------- submission vs eval data
def test_one_prediction_per_eval_applicant(eval_features):
    sub = pd.read_csv(C.OUTPUT_DIR / "predictions.csv")
    assert sub.SK_ID_CURR.is_unique
    assert set(sub.SK_ID_CURR) == set(eval_features.index)


def test_eval_score_distribution_matches_development(dev_features, eval_features, model):
    """Score both sets with the final model; the distributions should be similar (PSI < 0.1).
    Dev scores are in-sample, so they may be slightly more spread out, which is why the
    threshold is loose."""
    def score(X):
        X = F.align_to(X, [c for c in dev_features.columns if c not in ("TARGET", "CODE_GENDER")])[model["features"]]
        raw = sum(w * np.mean([M.predict_proba(m, k, X) for m in model["models"][k]], axis=0)
                  for k, w in model["recipe"].items())
        lp = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        return model["calibrator"].predict_proba(lp.reshape(-1, 1))[:, 1]
    pd_dev, pd_eval = score(dev_features), score(eval_features)
    edges = np.quantile(pd_dev, np.linspace(0, 1, 11)); edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(pd_dev, edges)[0] / len(pd_dev); b = np.histogram(pd_eval, edges)[0] / len(pd_eval)
    psi = np.sum((b - a) * np.log(np.maximum(b, 1e-6) / np.maximum(a, 1e-6)))
    assert psi < 0.10, f"PSI {psi:.3f}"
    assert abs(pd_eval.mean() - pd_dev.mean()) < 0.01
    assert roc_auc_score(dev_features.TARGET, pd_dev) > 0.75      # sanity: model applied correctly
