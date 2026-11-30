"""Step 6 – improvement round: recency features, target encoding, seed bagging, decision rule."""
import numpy as np
import pandas as pd
import pytest

from conftest import F
from src import modelling as M


# ----------------------------------------------------------------- recency features (oracle)
def test_recency_features_registered_and_present(dev_features, eval_features):
    for f in F.RECENCY_FEATURES:
        assert f in dev_features.columns and f in eval_features.columns, f
    assert len(set(F.RECENCY_FEATURES)) == len(F.RECENCY_FEATURES)


def _collapsed(raw_dev, ids):
    ins = raw_dev["inst"][raw_dev["inst"].SK_ID_CURR.isin(ids)]
    rows = []
    for (prev, ver, num), g in ins.groupby(F.INSTALMENT_KEY):
        paid = g.AMT_PAYMENT.sum() if g.AMT_PAYMENT.notna().any() else np.nan
        last = g.DAYS_ENTRY_PAYMENT.max()
        due = g.DAYS_INSTALMENT.iloc[0]
        late = (np.isnan(paid)) or (last - due > 0)
        rows.append((g.SK_ID_CURR.iloc[0], due, float(late)))
    return pd.DataFrame(rows, columns=["cid", "due", "late"])


def test_last3_and_decay_lateness_oracle(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    ids = sample_ids[:120]
    c = _collapsed(raw_dev, ids)
    for cid, g in c.groupby("cid"):
        g = g.sort_values("due", ascending=False)
        assert dev_features.loc[cid, "INS_LAST3_IS_LATE_MEAN"] == pytest.approx(g.late.iloc[:3].mean())
        w = 0.5 ** (-g.due / F.HALF_LIFE_DAYS)
        assert dev_features.loc[cid, "INS_DECAY_IS_LATE"] == pytest.approx((w * g.late).sum() / w.sum())
        rec, pri = g[g.due >= -365].late, g[(g.due < -365) & (g.due >= -1095)].late
        exp = rec.mean() - pri.mean() if len(rec) and len(pri) else np.nan
        got = dev_features.loc[cid, "INS_TREND_IS_LATE"]
        assert (np.isnan(exp) and np.isnan(got)) or got == pytest.approx(exp)


def test_most_recent_previous_application_oracle(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    p = raw_dev["prev"]
    p = p[~p.drop(columns="SK_ID_PREV").duplicated()]      # duplicate applications removed (cleaning rule)
    for cid in sample_ids[:150]:
        g = p[p.SK_ID_CURR == cid].sort_values(["DAYS_DECISION", "SK_ID_PREV"])
        last = g.iloc[-1]
        assert dev_features.loc[cid, "PREV_LAST_REFUSED"] == float(last.NAME_CONTRACT_STATUS == "Refused")
        assert dev_features.loc[cid, "PREV_LAST_DAYS_DECISION"] == last.DAYS_DECISION
        assert dev_features.loc[cid, "PREV_REFUSED_COUNT_1Y"] == (
            (g.DAYS_DECISION >= -365) & (g.NAME_CONTRACT_STATUS == "Refused")).sum()


def test_cc_utilisation_trend_oracle(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    cc = raw_dev["cc"]
    for cid in sample_ids[:100]:
        g = cc[(cc.SK_ID_CURR == cid) & (cc.AMT_CREDIT_LIMIT_ACTUAL > 0)]
        u = g.AMT_BALANCE / g.AMT_CREDIT_LIMIT_ACTUAL
        u3, u12 = u[g.MONTHS_BALANCE >= -3], u[g.MONTHS_BALANCE >= -12]
        exp = u3.mean() - u12.mean() if len(u3) else np.nan
        got = dev_features.loc[cid, "CC_TREND_UTILISATION"]
        assert (np.isnan(exp) and np.isnan(got)) or got == pytest.approx(exp)


# ----------------------------------------------------------------- target encoding
def test_target_encoding_is_cross_fitted_no_self_leakage():
    """A category seen once must NOT be encoded with its own label in fit_transform; otherwise
    rare categories would perfectly 'predict' the target in training (classic TE leakage)."""
    n = 2000
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"c": [f"u{i}" for i in range(n)]})          # every category unique
    y = pd.Series(rng.integers(0, 2, n))
    te = M.TargetEncodeAdd(["c"]).fit_transform(X, y)["TE_c"]
    # With cross-fitting each unique level is unseen in its fitting fold -> encoded as prior,
    # so the encoding carries no information about the row's own label.
    from sklearn.metrics import roc_auc_score
    assert abs(roc_auc_score(y, te) - 0.5) < 0.05


def test_target_encoding_learns_real_signal_and_applies_to_new_rows():
    X = pd.DataFrame({"c": ["risky"] * 500 + ["safe"] * 500})
    y = pd.Series([1] * 250 + [0] * 250 + [1] * 25 + [0] * 475)
    t = M.TargetEncodeAdd(["c"]).fit(X, y)
    new = t.transform(pd.DataFrame({"c": ["risky", "safe", "never_seen", None]}))["TE_c"].values
    assert new[0] > 0.4 and new[1] < 0.1
    assert new[1] < new[2] < new[0]          # unseen -> shrunk toward the prior
    assert np.isfinite(new[3])


def test_logreg_target_encoding_replaces_one_hot():
    m = M.make_model("logreg", ["A", "B"], ["x"], te_cols=["A"])
    assert m.steps[0][0] == "te" and m.steps[0][1].drop_original
    trees = M.make_model("lgbm", ["A", "B"], ["x"], te_cols=["A"])
    assert not trees.steps[0][1].drop_original


# ----------------------------------------------------------------- seed bagging & protocol
def test_seed_bag_averages_members_and_differs_from_single(dev_features):
    X = dev_features.drop(columns=["TARGET", "CODE_GENDER"]).iloc[:3000, :40]
    y = dev_features.TARGET.iloc[:3000]
    cats = F.categorical_columns(X)
    nums = [c for c in X if c not in cats]
    r = M.cross_validate("lgbm", X, y, cats, nums, {"learning_rate": 0.1}, n_seeds=3, n_splits=3)
    bag = r["models"][0]
    assert isinstance(bag, M.SeedBag) and len(bag.members) == 3
    p = M.predict_proba(bag, "lgbm", X.iloc[:20])
    manual = np.mean([M.predict_proba(m, "lgbm", X.iloc[:20]) for m in bag.members], axis=0)
    assert np.allclose(p, manual)
    seeds = {m.named_steps["clf"].random_state for m in bag.members}
    assert len(seeds) == 3


def test_paired_comparison_decision_rule():
    base = {"fold_auc": [0.770, 0.760, 0.780, 0.775, 0.765], "auc_mean": 0.770, "oof_auc": 0.769}
    good = {"fold_auc": [0.772, 0.762, 0.782, 0.776, 0.764], "auc_mean": 0.7712, "oof_auc": 0.771}
    noise = {"fold_auc": [0.775, 0.755, 0.785, 0.770, 0.767], "auc_mean": 0.7704, "oof_auc": 0.770}
    assert M.paired_comparison(base, good)["accept"]             # +0.0012, 4/5 folds
    assert not M.paired_comparison(base, noise)["accept"]        # big swings, 3/5 folds


def test_early_stopping_patience_default():
    assert M.EARLY_STOPPING >= 300
