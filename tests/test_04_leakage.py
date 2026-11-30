"""Step 3 – leakage & independence guarantees."""
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from conftest import C, F, ROOT
from src import modelling as M


def test_no_target_or_ids_among_features(dev_features, eval_features):
    feats = [c for c in dev_features if c != "TARGET"]
    assert not [c for c in feats if c.startswith("SK_ID")]
    assert "TARGET" not in eval_features
    assert dev_features.index.name == "SK_ID_CURR"


def test_feature_code_never_reads_target():
    src = (ROOT / "src" / "features.py").read_text()
    assert "TARGET" not in src, "feature engineering must not reference the target"


def test_features_invariant_to_target_permutation(raw_dev):
    app = raw_dev["app"].head(2000).copy()
    a = F.application_features(F.clean_application(app)).drop(columns="TARGET")
    app["TARGET"] = np.random.default_rng(1).permutation(app.TARGET.values)
    b = F.application_features(F.clean_application(app)).drop(columns="TARGET")
    pd.testing.assert_frame_equal(a, b)


def test_row_independence_subset_equals_full(raw_dev, dev_features):
    """Features for an applicant must not depend on which OTHER applicants are in the data
    (i.e. no cross-row statistics are learned in the stateless stage). This is what makes it
    safe to build dev and eval features separately."""
    ids = set(raw_dev["app"].SK_ID_CURR.sample(800, random_state=3))
    bureau_ids = set(raw_dev["bureau"].loc[raw_dev["bureau"].SK_ID_CURR.isin(ids), "SK_ID_BUREAU"])
    sub = {k: (v[v.SK_ID_BUREAU.isin(bureau_ids)] if k == "bureau_bal" else v[v.SK_ID_CURR.isin(ids)])
           for k, v in raw_dev.items()}
    small = F.build_features_from_tables(sub, verbose=False)
    common = [c for c in small.columns if c in dev_features.columns]
    full = dev_features.loc[small.index, common]
    # one-hot share columns may exist only in one frame (category absent in subset) -> compare common
    diff = (~np.isclose(small[common].select_dtypes("number"), full.select_dtypes("number"),
                        equal_nan=True)).sum()
    assert diff.sum() == 0, diff[diff > 0].head()
    cats = small[common].select_dtypes(exclude="number").columns
    pd.testing.assert_frame_equal(small[cats].astype(object), full[cats].astype(object))


def test_no_future_information_after_cleaning(raw_dev):
    b = F.clean_bureau(raw_dev["bureau"])
    assert (b.DAYS_CREDIT <= 0).all() and (b.DAYS_CREDIT_UPDATE.dropna() <= 0).all()
    assert (b.DAYS_ENDDATE_FACT.dropna() <= 0).all()
    p = F.clean_previous(raw_dev["prev"])
    assert (p.DAYS_DECISION < 0).all()
    assert (raw_dev["inst"].DAYS_INSTALMENT < 0).all()


def test_holdout_split_disjoint_and_stratified(dev_features):
    y = dev_features.TARGET
    tr, ho = train_test_split(dev_features.index, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE)
    assert not set(tr) & set(ho) and len(tr) + len(ho) == len(y)
    assert abs(y.loc[tr].mean() - y.loc[ho].mean()) < 0.002


def test_selection_and_tuning_use_training_split_only():
    """Static check on notebook 03: selection / search / blending only ever see X_tr / y_tr."""
    nb = nbformat.read(ROOT / "notebooks" / "03_modelling.ipynb", 4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for call in ["filter_selection(", "permutation_selection(", "random_search(", "search_blend_weights("]:
        for m in re.finditer(re.escape(call) + r"[^\n]*", code):
            assert "X_ho" not in m.group(0) and "y_ho" not in m.group(0) and "X_all" not in m.group(0), m.group(0)
    assert "calibrator = LogisticRegression(C=1e6).fit(logit(oof_final)" in code      # calibrator on train OOF


def test_shuffled_labels_give_chance_auc(dev_features):
    """If the pipeline leaked label information, a model trained on permuted labels would still
    score above 0.5. Expect ~0.5."""
    X = dev_features.drop(columns="TARGET")
    y = pd.Series(np.random.default_rng(7).permutation(dev_features.TARGET.values), index=X.index)
    cats = F.categorical_columns(X)
    r = M.cross_validate("lgbm", X, y, cats, [c for c in X if c not in cats],
                         {"learning_rate": 0.1, "n_estimators": 300}, n_splits=3)
    assert abs(r["oof_auc"] - 0.5) < 0.03, r["oof_auc"]


def test_category_encoder_learns_only_from_training_fold():
    tr = pd.DataFrame({"c": ["a"] * 50 + ["b"] * 40 + ["rare"] * 2, "x": range(92)})
    va = pd.DataFrame({"c": ["a", "b", "rare", "unseen", None], "x": range(5)})
    cc = M.CategoryCaster(["c"], min_count=30).fit(tr)
    out = cc.transform(va)["c"]
    assert list(out.cat.categories) == ["a", "b", "__RARE__"]
    assert list(out.astype(object)[:4]) == ["a", "b", "__RARE__", "__RARE__"]
    assert pd.isna(out.iloc[4])
    codes = M.CategoryCaster(["c"], min_count=30, output="codes").fit(tr).transform(va)["c"]
    assert list(codes[:4]) == [0, 1, 2, 2] and np.isnan(codes.iloc[4])


def test_learned_preprocessing_lives_inside_model_pipeline():
    for name in ["logreg", "rf", "hgb", "lgbm", "xgb"]:
        m = M.make_model(name, ["c"], ["x"])
        assert hasattr(m, "steps") and m.steps[0][0] in {"prep", "cat"}, name
