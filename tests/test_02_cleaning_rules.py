"""Step 1 – cleaning rules: unit tests on hand-made inputs with known correct answers."""
import numpy as np
import pandas as pd
import pytest

from conftest import F


# ----------------------------------------------------------------- application
@pytest.fixture
def app5(raw_dev):
    return raw_dev["app"].head(5).copy().reset_index(drop=True)


def test_days_employed_sentinel_flagged_then_nulled(app5):
    app5.loc[0, "DAYS_EMPLOYED"] = 365243
    app5.loc[1, "DAYS_EMPLOYED"] = -1000
    out = F.clean_application(app5)
    assert out.loc[0, "FLAG_DAYS_EMPLOYED_ANOM"] == 1 and np.isnan(out.loc[0, "DAYS_EMPLOYED"])
    assert out.loc[1, "FLAG_DAYS_EMPLOYED_ANOM"] == 0 and out.loc[1, "DAYS_EMPLOYED"] == -1000


def test_org_type_xna_nulled_but_real_values_kept(app5):
    app5.loc[0, "ORGANIZATION_TYPE"] = "XNA"
    app5.loc[1, "ORGANIZATION_TYPE"] = "School"
    out = F.clean_application(app5)
    assert pd.isna(out.loc[0, "ORGANIZATION_TYPE"]) and out.loc[1, "ORGANIZATION_TYPE"] == "School"


def test_redundant_and_constant_columns_dropped_but_categoricals_kept(app5):
    out = F.clean_application(app5)
    assert not [c for c in out if c.endswith("_MEDI")]
    assert not [c for c in out if c.endswith("_MODE") and c not in F._KEEP_MODE]
    for c in ["FLAG_DOCUMENT_10", "FLAG_DOCUMENT_12", "FLAG_MOBIL"]:
        assert c not in out
    for c in F._KEEP_MODE | {"APARTMENTS_AVG", "TARGET", "SK_ID_CURR"}:
        assert c in out, c


def test_clean_application_does_not_mutate_input(app5):
    before = app5.copy()
    app5.loc[0, "DAYS_EMPLOYED"] = 365243
    snap = app5.copy()
    F.clean_application(app5)
    pd.testing.assert_frame_equal(app5, snap)
    assert before.shape == app5.shape


def test_ratio_features_math(app5):
    out = F.application_features(F.clean_application(app5))
    r = out.iloc[0]
    assert r.APP_CREDIT_INCOME_RATIO == pytest.approx(r.AMT_CREDIT / r.AMT_INCOME_TOTAL)
    assert r.APP_ANNUITY_INCOME_RATIO == pytest.approx(r.AMT_ANNUITY / r.AMT_INCOME_TOTAL)
    assert r.APP_CREDIT_TERM == pytest.approx(r.AMT_ANNUITY / r.AMT_CREDIT)
    assert r.APP_AGE_YEARS == pytest.approx(-r.DAYS_BIRTH / 365.25)
    ext = [r.EXT_SOURCE_1, r.EXT_SOURCE_2, r.EXT_SOURCE_3]
    assert r.APP_EXT_MEAN == pytest.approx(np.nanmean(ext))
    assert r.APP_EXT_N_MISSING == int(np.isnan(ext).sum())


def test_safe_div_zero_denominator_gives_nan():
    out = F._safe_div(pd.Series([1.0, 2.0]), pd.Series([0.0, 4.0]))
    assert np.isnan(out[0]) and out[1] == 0.5


# ----------------------------------------------------------------- previous applications
def _prev(**over):
    base = dict(SK_ID_PREV=1, SK_ID_CURR=10, DAYS_FIRST_DRAWING=365243, DAYS_FIRST_DUE=-100,
                DAYS_LAST_DUE_1ST_VERSION=365243, DAYS_LAST_DUE=-50, DAYS_TERMINATION=365243,
                SELLERPLACE_AREA=-1, AMT_APPLICATION=0.0, AMT_CREDIT=0.0, AMT_GOODS_PRICE=0.0,
                NAME_CASH_LOAN_PURPOSE="XAP", NAME_GOODS_CATEGORY="XNA", NAME_CONTRACT_STATUS="Refused")
    base.update(over)
    return pd.DataFrame([base])


def test_previous_sentinels_and_placeholders():
    out = F.clean_previous(_prev()).iloc[0]
    for c in ["DAYS_FIRST_DRAWING", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_TERMINATION",
              "SELLERPLACE_AREA", "AMT_APPLICATION", "AMT_CREDIT", "AMT_GOODS_PRICE",
              "NAME_CASH_LOAN_PURPOSE", "NAME_GOODS_CATEGORY"]:
        assert pd.isna(out[c]), c
    assert out.DAYS_FIRST_DUE == -100 and out.NAME_CONTRACT_STATUS == "Refused"


def test_duplicate_previous_applications_removed():
    a = _prev(SK_ID_PREV=1); b = _prev(SK_ID_PREV=2)                  # identical except the ID
    c = _prev(SK_ID_PREV=3, DAYS_FIRST_DUE=-200)                       # differs in one column -> kept
    p = pd.concat([a, b, c], ignore_index=True)
    out = F.clean_previous(p)
    assert sorted(out.SK_ID_PREV) == [1, 3]
    assert len(F.clean_previous(p, dedup=False)) == 3                  # switch for the experiment
    other_client = _prev(SK_ID_PREV=4, SK_ID_CURR=11)                  # same content, other applicant
    assert len(F.clean_previous(pd.concat([a, other_client]))) == 2


def test_duplicate_counts_match_documentation(raw_dev, raw_eval):
    """README / notebooks quote these counts: 4,138 dev rows removed (7,398 rows in 3,260 groups), 455 eval."""
    for raw, removed, in_groups, groups in [(raw_dev, 4138, 7398, 3260), (raw_eval, 455, 824, 369)]:
        p = raw["prev"]
        key = [c for c in p.columns if c != "SK_ID_PREV"]
        assert len(p) - len(F.clean_previous(p)) == removed
        dup_all = p[p.duplicated(subset=key, keep=False)]
        assert len(dup_all) == in_groups
        assert dup_all.groupby(key, dropna=False).ngroups == groups == in_groups - removed


def test_implied_interest_undefined_for_zero_term_loans():
    """CNT_PAYMENT = 0 (revolving / not-yet-scheduled) must not produce a bogus -100% interest."""
    p = _prev(AMT_APPLICATION=1000.0, AMT_CREDIT=1000.0, AMT_GOODS_PRICE=1000.0,
              NAME_CONTRACT_STATUS="Approved")
    p["AMT_ANNUITY"], p["CNT_PAYMENT"], p["AMT_DOWN_PAYMENT"], p["RATE_DOWN_PAYMENT"] = 100.0, 0.0, 0.0, 0.0
    p["DAYS_DECISION"], p["HOUR_APPR_PROCESS_START"], p["NFLAG_INSURED_ON_APPROVAL"] = -10, 10, 0
    out = F.previous_features(p)
    assert np.isnan(out.loc[10, "PREV_SIMPLE_INTEREST_MEAN"])


# ----------------------------------------------------------------- bureau
def _bureau(**over):
    base = dict(SK_ID_CURR=10, SK_ID_BUREAU=1, CREDIT_ACTIVE="Active", CREDIT_CURRENCY="currency 2",
                DAYS_CREDIT=-500, CREDIT_DAY_OVERDUE=0, DAYS_CREDIT_ENDDATE=500, DAYS_ENDDATE_FACT=np.nan,
                DAYS_CREDIT_UPDATE=16, AMT_CREDIT_SUM=1000.0, AMT_CREDIT_SUM_DEBT=-50.0)
    base.update(over)
    return pd.DataFrame([base])


def test_bureau_future_update_clipped_and_currency_grouped():
    out = F.clean_bureau(_bureau()).iloc[0]
    assert out.DAYS_CREDIT_UPDATE == 0
    assert out.CREDIT_CURRENCY == "other"
    assert out.AMT_CREDIT_SUM_DEBT == -50.0        # overpayment is legitimate -> kept


def test_bureau_impossible_dates_nulled():
    out = F.clean_bureau(_bureau(DAYS_CREDIT_ENDDATE=-42060, DAYS_CREDIT_UPDATE=-41943)).iloc[0]
    assert np.isnan(out.DAYS_CREDIT_ENDDATE) and np.isnan(out.DAYS_CREDIT_UPDATE)


def test_bureau_open_ended_enddates_nulled():
    """End dates > 50 years in the future (open-ended revolving cards) are not real maturities."""
    out = F.clean_bureau(_bureau(DAYS_CREDIT_ENDDATE=31198)).iloc[0]
    assert np.isnan(out.DAYS_CREDIT_ENDDATE)
    assert out.FLAG_OPEN_ENDED == 1


def test_bureau_bad_debt_merged_into_sold():
    assert F.clean_bureau(_bureau(CREDIT_ACTIVE="Bad debt")).iloc[0].CREDIT_ACTIVE == "Sold"


def test_bureau_balance_status_mapping():
    bb = pd.DataFrame({"SK_ID_BUREAU": [1] * 5, "MONTHS_BALANCE": [-5, -4, -3, -2, -1],
                       "STATUS": ["C", "X", "0", "3", "1"]})
    out = F.bureau_balance_per_account(bb).loc[1]
    assert out.BB_MONTHS == 5
    assert out.BB_WORST_STATUS == 3
    assert out.BB_DPD_SHARE == pytest.approx(2 / 4)        # 'X' excluded from denominator
    assert out.BB_UNKNOWN_SHARE == pytest.approx(1 / 5)
    assert out.BB_MONTHS_SINCE_DPD == 1


# ----------------------------------------------------------------- instalments
def _inst(rows):
    cols = ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
    return pd.DataFrame(rows, columns=cols)


def test_split_payments_are_combined_per_instalment():
    """One instalment of 1000 paid as 600 + 400 (both on time) is fully paid, not under-paid."""
    i = _inst([[1, 10, 1, 1, -100, -105, 1000.0, 600.0],
               [1, 10, 1, 1, -100, -101, 1000.0, 400.0]])
    out = F.instalment_features(i).loc[10]
    assert out.INS_COUNT == 1
    assert out.INS_IS_UNDERPAID_MEAN == 0
    assert out.INS_PAYMENT_RATIO_MIN == pytest.approx(1.0)
    assert out.INS_IS_LATE_MEAN == 0


def test_late_split_payment_uses_last_payment_date():
    i = _inst([[1, 10, 1, 1, -100, -105, 1000.0, 600.0],
               [1, 10, 1, 1, -100, -90, 1000.0, 400.0]])
    out = F.instalment_features(i).loc[10]
    assert out.INS_DAYS_LATE_MAX == 10 and out.INS_IS_LATE_MEAN == 1


def test_genuine_underpayment_detected():
    i = _inst([[1, 10, 1, 1, -100, -100, 1000.0, 700.0],
               [1, 10, 1, 2, -70, -75, 1000.0, 1000.0]])
    out = F.instalment_features(i).loc[10]
    assert out.INS_UNDERPAID_SUM == pytest.approx(300)
    assert out.INS_IS_UNDERPAID_MEAN == pytest.approx(0.5)
    assert out.INS_DAYS_EARLY_MAX == 5


def test_unpaid_instalment_counts_as_unpaid_and_late():
    i = _inst([[1, 10, 1, 1, -100, np.nan, 1000.0, np.nan],
               [1, 10, 1, 2, -70, -70, 1000.0, 1000.0]])
    out = F.instalment_features(i).loc[10]
    assert out.INS_UNPAID_SUM == 1
    assert out.INS_IS_LATE_MEAN == pytest.approx(0.5)


# ----------------------------------------------------------------- POS / credit card
def test_pos_instalment_progress_bounded():
    pos = pd.DataFrame({"SK_ID_PREV": [1, 1], "SK_ID_CURR": [10, 10], "MONTHS_BALANCE": [-2, -1],
                        "CNT_INSTALMENT": [10, 10], "CNT_INSTALMENT_FUTURE": [12, 15],  # future > total: data error
                        "NAME_CONTRACT_STATUS": ["Active", "Active"], "SK_DPD": [0, 3], "SK_DPD_DEF": [0, 0]})
    out = F.pos_features(pos).loc[10]
    assert out.POS_INSTALMENT_PROGRESS_MEAN == 0                  # clipped to [0, 1], not negative
    assert out.POS_SK_DPD_MAX == 3 and out.POS_HAS_DPD_MEAN == 0.5
    assert out.POS_LAST_CNT_INSTALMENT_FUTURE_SUM == 15           # latest month only


def test_credit_card_zero_limit_utilisation_nan(raw_dev):
    cc = raw_dev["cc"].head(2).copy()
    cc["SK_ID_CURR"], cc["SK_ID_PREV"], cc["MONTHS_BALANCE"] = 10, 1, [-2, -1]
    cc["AMT_CREDIT_LIMIT_ACTUAL"], cc["AMT_BALANCE"] = [0.0, 1000.0], [500.0, 250.0]
    out = F.credit_card_features(cc).loc[10]
    assert out.CC_UTILISATION_MAX == pytest.approx(0.25)          # zero-limit month ignored
