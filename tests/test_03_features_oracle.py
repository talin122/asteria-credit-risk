"""Step 2 – feature correctness on REAL data (development AND evaluation datasets).

Each test re-derives features for 300 random applicants with an independent, deliberately
naive implementation (plain per-client loops over the raw tables) and compares them with
what ``build_features`` produced. Agreement means the vectorised pipeline computes what it
claims to.
"""
import numpy as np
import pandas as pd
import pytest

SENT = 365243


def _close(a, b):
    if (a is None or (isinstance(a, float) and np.isnan(a))) and np.isnan(b):
        return True
    return np.isclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)


def _check(feats, ids, col, oracle):
    bad = []
    for cid in ids:
        exp, got = oracle(cid), feats.loc[cid, col]
        if not _close(exp, got):
            bad.append((cid, exp, got))
    assert not bad, f"{col}: {len(bad)} mismatches, e.g. {bad[:3]}"


# ----------------------------------------------------------------- application
def test_application_values_and_flags(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    a = raw_dev["app"].set_index("SK_ID_CURR")
    for cid in sample_ids:
        r, f = a.loc[cid], dev_features.loc[cid]
        if ds.labelled:
            assert f.TARGET == r.TARGET
        else:
            assert "TARGET" not in dev_features.columns
        assert f.FLAG_DAYS_EMPLOYED_ANOM == int(r.DAYS_EMPLOYED == SENT)
        assert _close(np.nan if r.DAYS_EMPLOYED == SENT else r.DAYS_EMPLOYED, f.DAYS_EMPLOYED)
        assert _close(r.AMT_CREDIT / r.AMT_INCOME_TOTAL, f.APP_CREDIT_INCOME_RATIO)
        assert _close(r.AMT_CREDIT / r.AMT_GOODS_PRICE if r.AMT_GOODS_PRICE else np.nan, f.APP_CREDIT_GOODS_RATIO)
        docs = sum(r[c] for c in a.columns if c.startswith("FLAG_DOCUMENT_"))
        assert f.APP_DOCUMENT_COUNT == docs


# ----------------------------------------------------------------- previous applications
def test_previous_counts_and_shares(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    p = raw_dev["prev"]
    p = p[~p.drop(columns="SK_ID_PREV").duplicated()]      # duplicate applications removed (cleaning rule)
    grp = {cid: g for cid, g in p[p.SK_ID_CURR.isin(sample_ids)].groupby("SK_ID_CURR")}
    _check(dev_features, sample_ids, "PREV_COUNT", lambda c: len(grp[c]))
    _check(dev_features, sample_ids, "PREV_REF_COUNT", lambda c: (grp[c].NAME_CONTRACT_STATUS == "Refused").sum())
    _check(dev_features, sample_ids, "PREV_NAME_CONTRACT_STATUS_Refused_SHARE",
           lambda c: (grp[c].NAME_CONTRACT_STATUS == "Refused").mean())
    _check(dev_features, sample_ids, "PREV_DAYS_DECISION_MAX", lambda c: grp[c].DAYS_DECISION.max())

    def tmax(c):
        v = grp[c].DAYS_TERMINATION.replace(SENT, np.nan)
        return v.max() if v.notna().any() else np.nan
    _check(dev_features, sample_ids, "PREV_DAYS_TERMINATION_MAX", tmax)


# ----------------------------------------------------------------- bureau
def test_bureau_aggregates(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    b = raw_dev["bureau"]
    grp = {cid: g for cid, g in b[b.SK_ID_CURR.isin(sample_ids)].groupby("SK_ID_CURR")}
    _check(dev_features, sample_ids, "BUR_COUNT", lambda c: len(grp[c]))
    _check(dev_features, sample_ids, "BUR_ACT_COUNT", lambda c: (grp[c].CREDIT_ACTIVE == "Active").sum())
    _check(dev_features, sample_ids, "BUR_AMT_CREDIT_SUM_SUM", lambda c: grp[c].AMT_CREDIT_SUM.sum())
    _check(dev_features, sample_ids, "BUR_CREDIT_DAY_OVERDUE_MAX", lambda c: grp[c].CREDIT_DAY_OVERDUE.max())

    def act_debt(c):
        g = grp[c][grp[c].CREDIT_ACTIVE == "Active"].AMT_CREDIT_SUM_DEBT
        return g.sum() if len(g) else np.nan
    _check(dev_features, sample_ids, "BUR_ACT_AMT_CREDIT_SUM_DEBT_SUM", act_debt)


def test_bureau_history_worst_status(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    b, bb = raw_dev["bureau"], raw_dev["bureau_bal"]
    acc = b[b.SK_ID_CURR.isin(sample_ids)][["SK_ID_CURR", "SK_ID_BUREAU"]]
    h = bb[bb.SK_ID_BUREAU.isin(acc.SK_ID_BUREAU)].merge(acc, on="SK_ID_BUREAU")
    worst = {}
    for cid, g in h.groupby("SK_ID_CURR"):
        s = [int(x) for x in g.STATUS.astype(str) if x.isdigit()] + [0 for x in g.STATUS.astype(str) if x == "C"]
        worst[cid] = max(s) if s else np.nan
    _check(dev_features, sample_ids, "BUR_BB_WORST_STATUS_MAX", lambda c: worst.get(c, np.nan))


# ----------------------------------------------------------------- instalments (instalment level!)
def test_instalment_lateness_and_underpayment(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    ins = raw_dev["inst"]
    sub = ins[ins.SK_ID_CURR.isin(sample_ids)]
    exp = {}
    for cid, g in sub.groupby("SK_ID_CURR"):
        late, under, n = [], [], 0
        for _, inst in g.groupby(["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]):
            n += 1
            due, amt = inst.DAYS_INSTALMENT.iloc[0], inst.AMT_INSTALMENT.iloc[0]
            paid = inst.AMT_PAYMENT.sum() if inst.AMT_PAYMENT.notna().any() else np.nan
            last = inst.DAYS_ENTRY_PAYMENT.max()
            late.append(max(last - due, 0) if not np.isnan(last) else np.nan)
            under.append(max(amt - (0 if np.isnan(paid) else paid), 0))
        exp[cid] = dict(n=n, late_max=np.nanmax(late) if not np.all(np.isnan(late)) else np.nan,
                        under_sum=sum(under))
    _check(dev_features, sample_ids, "INS_COUNT", lambda c: exp[c]["n"])
    _check(dev_features, sample_ids, "INS_DAYS_LATE_MAX", lambda c: exp[c]["late_max"])
    _check(dev_features, sample_ids, "INS_UNDERPAID_SUM", lambda c: exp[c]["under_sum"])


# ----------------------------------------------------------------- POS & credit card
def test_pos_and_cc(ds):
    dev_features, raw_dev, sample_ids = ds.feats, ds.raw, ds.ids
    pos, cc = raw_dev["pos"], raw_dev["cc"]
    gp = {c: g for c, g in pos[pos.SK_ID_CURR.isin(sample_ids)].groupby("SK_ID_CURR")}
    gc = {c: g for c, g in cc[cc.SK_ID_CURR.isin(sample_ids)].groupby("SK_ID_CURR")}
    _check(dev_features, sample_ids, "POS_SK_DPD_MAX", lambda c: gp[c].SK_DPD.max())
    _check(dev_features, sample_ids, "POS_N_LOANS", lambda c: gp[c].SK_ID_PREV.nunique())
    _check(dev_features, sample_ids, "CC_N_CARDS", lambda c: gc[c].SK_ID_PREV.nunique())

    def util_max(c):
        g = gc[c][gc[c].AMT_CREDIT_LIMIT_ACTUAL > 0]
        return (g.AMT_BALANCE / g.AMT_CREDIT_LIMIT_ACTUAL).max() if len(g) else np.nan
    _check(dev_features, sample_ids, "CC_UTILISATION_MAX", util_max)


# ----------------------------------------------------------------- structural consistency
@pytest.mark.parametrize("block,prefix", [("BUR", "BUR_"), ("PREV", "PREV_"), ("INS", "INS_"),
                                          ("POS", "POS_"), ("CC", "CC_")])
def test_has_flags_consistent_with_aggregates(ds, block, prefix):
    dev_features = ds.feats
    cols = [c for c in dev_features if c.startswith(prefix)]
    no_hist = dev_features[f"HAS_{block}"] == 0
    assert dev_features.loc[no_hist, cols].isna().all().all(), f"{block}: values present without history"
    count_col = {"BUR": "BUR_COUNT", "PREV": "PREV_COUNT", "INS": "INS_COUNT",
                 "POS": "POS_N_LOANS", "CC": "CC_N_CARDS"}[block]
    assert (dev_features.loc[~no_hist, count_col] >= 1).all()


def test_has_flags_match_raw_coverage(ds):
    dev_features, raw_dev = ds.feats, ds.raw
    for block, t in [("BUR", "bureau"), ("PREV", "prev"), ("INS", "inst"), ("POS", "pos"), ("CC", "cc")]:
        exp = dev_features.index.isin(raw_dev[t].SK_ID_CURR).astype(int)
        assert (dev_features[f"HAS_{block}"].values == exp).all(), block
