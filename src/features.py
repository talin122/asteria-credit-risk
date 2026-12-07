"""Data cleaning and feature engineering for the Asteria credit-default prototype.

Design principles
-----------------
* Every function here is **stateless**: it applies fixed, domain-driven rules
  (sentinel replacement, ratio construction, per-client aggregation) and never
  looks at the target or learns parameters from the data. That means it can be
  run on the development and evaluation sets independently with zero leakage.
* Anything that *learns* from data (imputation medians, outlier caps, rare
  category grouping, encoders, scalers) lives inside the sklearn Pipelines in
  ``src/modelling.py`` so it is re-fitted inside every CV fold.
* One row per applicant (``SK_ID_CURR``) is produced by aggregating each child
  table with a generic helper; every feature is prefixed with its source table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID = "SK_ID_CURR"
SENTINEL_DAYS = 365243          # "missing" placeholder used in DAYS_* columns
MAX_PLAUSIBLE_DAYS = 20 * 365   # bureau dates older than ~20 years are treated as errors
MAX_FUTURE_DAYS = 50 * 365      # end dates further ahead than this = open-ended credit line

# Recency / trend features added in the improvement round (notebook 04). Registered by name so
# their incremental value can be tested as one block.
RECENCY_FEATURES = (
    [f"INS_LAST{n}_{c}" for n in (3, 10)
     for c in ["DAYS_LATE_MEAN", "DAYS_LATE_MAX", "IS_LATE_MEAN", "PAYMENT_RATIO_MEAN"]]
    + ["INS_DECAY_IS_LATE", "INS_DECAY_DAYS_LATE", "INS_TREND_IS_LATE",
       "POS_3M_SK_DPD_MAX", "POS_3M_HAS_DPD_MEAN", "POS_TREND_DPD",
       "CC_3M_UTILISATION_MEAN", "CC_3M_AMT_BALANCE_MEAN", "CC_3M_BELOW_MIN_PAYMENT_MEAN",
       "CC_TREND_UTILISATION",
       "PREV_LAST_REFUSED", "PREV_LAST_DAYS_DECISION", "PREV_LAST_AMT_CREDIT",
       "PREV_LAST_APP_CREDIT_RATIO", "PREV_LAST_CNT_PAYMENT", "PREV_COUNT_1Y", "PREV_REFUSED_COUNT_1Y",
       "BUR_COUNT_1Y", "BUR_ACT_OVERDUE_COUNT"])
HALF_LIFE_DAYS = 365            # time-decay weight for instalment behaviour


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_div(a, b):
    """Element-wise a / b, returning NaN where b is 0 or missing."""
    b = b.replace(0, np.nan) if isinstance(b, pd.Series) else (np.nan if b == 0 else b)
    return a / b


def _cat_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "string", "category"]).columns.tolist()


def aggregate(df: pd.DataFrame, by: str, spec: dict, prefix: str) -> pd.DataFrame:
    """Group ``df`` by ``by`` and apply ``spec`` ({column: [agg funcs]}).

    Returns a frame indexed by ``by`` with columns ``{prefix}_{col}_{FUNC}``.
    """
    spec = {c: f for c, f in spec.items() if c in df.columns}
    out = df.groupby(by).agg(spec)
    out.columns = [f"{prefix}_{c}_{f.upper()}" for c, f in out.columns]
    return out


def one_hot_mean(df: pd.DataFrame, by: str, cols: list[str], prefix: str) -> pd.DataFrame:
    """Share of each category per client – e.g. % of refused applications.

    All categories are kept (no data-dependent thresholding) so that development and
    evaluation sets produce the same columns; near-empty columns are removed later by
    the feature-selection step, which is fitted on training data only.
    """
    frames = []
    for c in cols:
        if c not in df.columns:
            continue
        d = pd.get_dummies(df[c], prefix=c, dtype=float)
        d[by] = df[by].values
        frames.append(d.groupby(by).mean())
    out = pd.concat(frames, axis=1)
    out.columns = [f"{prefix}_{c.replace(' ', '_')}_SHARE" for c in out.columns]
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_tables(folder: Path, app_file: str) -> dict[str, pd.DataFrame]:
    folder = Path(folder)
    return {
        "app": pd.read_csv(folder / app_file),
        "bureau": pd.read_csv(folder / "external_credit_accounts.csv"),
        "bureau_bal": pd.read_csv(folder / "external_account_history.csv"),
        "prev": pd.read_csv(folder / "previous_loan_applications.csv"),
        "pos": pd.read_csv(folder / "pos_cash_balance.csv"),
        "inst": pd.read_csv(folder / "instalment_payments.csv"),
        "cc": pd.read_csv(folder / "credit_card_balance.csv"),
    }


# --------------------------------------------------------------------------- #
# 1. Application table
# --------------------------------------------------------------------------- #
# Building-information columns come in three near-identical statistics; keep AVG only.
_KEEP_MODE = {"TOTALAREA_MODE", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE",
              "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"}
_CONSTANT_COLS = ["FLAG_DOCUMENT_10", "FLAG_DOCUMENT_12", "FLAG_MOBIL"]


def clean_application(app: pd.DataFrame) -> pd.DataFrame:
    df = app.copy()

    # DAYS_EMPLOYED = 365243 marks pensioners/unemployed (all have ORGANIZATION_TYPE='XNA').
    # It is informative (lower default rate) so we keep a flag before nulling the value.
    df["FLAG_DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == SENTINEL_DAYS).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == SENTINEL_DAYS, "DAYS_EMPLOYED"] = np.nan
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", np.nan)

    # Constant / near-constant columns and redundant building statistics.
    redundant = [c for c in df.columns
                 if (c.endswith("_MODE") or c.endswith("_MEDI")) and c not in _KEEP_MODE]
    df = df.drop(columns=[c for c in _CONSTANT_COLS if c in df.columns] + redundant)

    # DAYS_* = 0 for phone change means "changed on application day" -> legitimate, keep.
    return df


def application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    inc, cred, ann, goods = (df["AMT_INCOME_TOTAL"], df["AMT_CREDIT"],
                             df["AMT_ANNUITY"], df["AMT_GOODS_PRICE"])

    # Affordability / leverage ratios (standard credit-risk constructs)
    df["APP_CREDIT_INCOME_RATIO"] = _safe_div(cred, inc)
    df["APP_ANNUITY_INCOME_RATIO"] = _safe_div(ann, inc)          # debt-to-income
    df["APP_CREDIT_TERM"] = _safe_div(ann, cred)                  # ~1 / loan length
    df["APP_CREDIT_GOODS_RATIO"] = _safe_div(cred, goods)         # over-financing
    df["APP_CREDIT_MINUS_GOODS"] = cred - goods
    df["APP_INCOME_PER_PERSON"] = _safe_div(inc, df["CNT_FAM_MEMBERS"])
    df["APP_ANNUITY_PER_PERSON_INCOME"] = _safe_div(ann, df["APP_INCOME_PER_PERSON"])
    df["APP_CHILDREN_RATIO"] = _safe_div(df["CNT_CHILDREN"], df["CNT_FAM_MEMBERS"])

    # Life-stage / stability
    df["APP_AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["APP_EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["APP_EMPLOYED_TO_AGE"] = _safe_div(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])
    df["APP_ID_PUBLISH_TO_AGE"] = _safe_div(df["DAYS_ID_PUBLISH"], df["DAYS_BIRTH"])
    df["APP_REGISTRATION_TO_AGE"] = _safe_div(df["DAYS_REGISTRATION"], df["DAYS_BIRTH"])
    df["APP_PHONE_CHANGE_TO_AGE"] = _safe_div(df["DAYS_LAST_PHONE_CHANGE"], df["DAYS_BIRTH"])
    df["APP_CAR_TO_AGE"] = _safe_div(df["OWN_CAR_AGE"], df["APP_AGE_YEARS"])

    # External scores – historically the strongest signals
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["APP_EXT_MEAN"] = ext.mean(axis=1)
    df["APP_EXT_MIN"] = ext.min(axis=1)
    df["APP_EXT_MAX"] = ext.max(axis=1)
    df["APP_EXT_STD"] = ext.std(axis=1)
    df["APP_EXT_PROD"] = ext.prod(axis=1, min_count=3)
    df["APP_EXT_N_MISSING"] = ext.isna().sum(axis=1)
    df["APP_EXT_WEIGHTED"] = (2 * df["EXT_SOURCE_1"].fillna(df["APP_EXT_MEAN"])
                              + 3 * df["EXT_SOURCE_2"].fillna(df["APP_EXT_MEAN"])
                              + 4 * df["EXT_SOURCE_3"].fillna(df["APP_EXT_MEAN"])) / 9

    # Documentation / contactability / enquiry behaviour
    docs = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["APP_DOCUMENT_COUNT"] = df[docs].sum(axis=1)
    contact = ["FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]
    df["APP_CONTACT_COUNT"] = df[contact].sum(axis=1)
    addr = ["REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
            "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"]
    df["APP_ADDRESS_MISMATCH_COUNT"] = df[addr].sum(axis=1)
    enq = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["APP_BUREAU_ENQUIRIES_TOTAL"] = df[enq].sum(axis=1, min_count=1)
    df["APP_SOCIAL_DEF_RATE_30"] = _safe_div(df["DEF_30_CNT_SOCIAL_CIRCLE"], df["OBS_30_CNT_SOCIAL_CIRCLE"])

    building = [c for c in df.columns if c.endswith("_AVG")]
    df["APP_BUILDING_N_MISSING"] = df[building].isna().sum(axis=1)
    return df


# --------------------------------------------------------------------------- #
# 2. Bureau (external credit accounts + monthly history)
# --------------------------------------------------------------------------- #
_STATUS_DPD = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": 0, "X": np.nan}


def bureau_balance_per_account(bb: pd.DataFrame) -> pd.DataFrame:
    """Level 1: monthly status history -> one row per bureau account."""
    bb = bb.copy()
    bb["STATUS"] = bb["STATUS"].astype(str)
    bb["DPD_BUCKET"] = bb["STATUS"].map(_STATUS_DPD)
    bb["IS_DPD"] = (bb["DPD_BUCKET"] > 0).astype(float)
    bb.loc[bb["DPD_BUCKET"].isna(), "IS_DPD"] = np.nan
    bb["IS_UNKNOWN"] = (bb["STATUS"] == "X").astype(float)
    bb["RECENT_DPD"] = np.where(bb["MONTHS_BALANCE"] >= -12, bb["IS_DPD"], np.nan)
    g = bb.groupby("SK_ID_BUREAU")
    out = pd.DataFrame({
        "BB_MONTHS": g["MONTHS_BALANCE"].size(),
        "BB_DPD_SHARE": g["IS_DPD"].mean(),
        "BB_WORST_STATUS": g["DPD_BUCKET"].max(),
        "BB_UNKNOWN_SHARE": g["IS_UNKNOWN"].mean(),
        "BB_DPD_SHARE_12M": g["RECENT_DPD"].mean(),
    })
    last_dpd = bb.loc[bb["IS_DPD"] == 1].groupby("SK_ID_BUREAU")["MONTHS_BALANCE"].max()
    out["BB_MONTHS_SINCE_DPD"] = -last_dpd
    return out


def clean_bureau(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    # Future-dated updates are impossible at application time -> clip to 0 (leak guard).
    b["DAYS_CREDIT_UPDATE"] = b["DAYS_CREDIT_UPDATE"].clip(upper=0)
    for c in ["DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE"]:
        b.loc[b[c] < -MAX_PLAUSIBLE_DAYS, c] = np.nan
    b["DAYS_ENDDATE_FACT"] = b["DAYS_ENDDATE_FACT"].clip(upper=0)
    # End dates > 50 years ahead (2,851 accounts, ~all credit cards) are open-ended revolving
    # lines, not real maturities -> flag, then NaN so they don't distort duration statistics.
    b["FLAG_OPEN_ENDED"] = (b["DAYS_CREDIT_ENDDATE"] > MAX_FUTURE_DAYS).astype(int)
    b.loc[b["DAYS_CREDIT_ENDDATE"] > MAX_FUTURE_DAYS, "DAYS_CREDIT_ENDDATE"] = np.nan
    # Rare currencies -> single "other" bucket
    b["CREDIT_CURRENCY"] = np.where(b["CREDIT_CURRENCY"] == "currency 1", "main", "other")
    # Consolidate the single 'Bad debt' account into 'Sold' (both = written-off)
    b["CREDIT_ACTIVE"] = b["CREDIT_ACTIVE"].replace({"Bad debt": "Sold"})
    return b


def bureau_features(b: pd.DataFrame, bb: pd.DataFrame) -> pd.DataFrame:
    b = clean_bureau(b).merge(bureau_balance_per_account(bb), how="left",
                              left_on="SK_ID_BUREAU", right_index=True)
    b["DEBT_CREDIT_RATIO"] = _safe_div(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM"])
    b["OVERDUE_DEBT_RATIO"] = _safe_div(b["AMT_CREDIT_SUM_OVERDUE"], b["AMT_CREDIT_SUM_DEBT"])
    b["CREDIT_DURATION"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_CREDIT"]
    b["ENDDATE_DIFF"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_ENDDATE_FACT"]   # closed early/late
    b["IS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(float)
    b["LIMIT_UTILISATION"] = _safe_div(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM_LIMIT"])

    num = {
        "DAYS_CREDIT": ["min", "max", "mean"],
        "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["max", "sum"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_ANNUITY": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "DEBT_CREDIT_RATIO": ["max", "mean"],
        "OVERDUE_DEBT_RATIO": ["max", "mean"],
        "CREDIT_DURATION": ["mean"],
        "FLAG_OPEN_ENDED": ["sum"],
        "ENDDATE_DIFF": ["mean"],
        "IS_OVERDUE": ["mean", "sum"],
        "BB_MONTHS": ["mean", "sum"],
        "BB_DPD_SHARE": ["max", "mean"],
        "BB_WORST_STATUS": ["max", "mean"],
        "BB_UNKNOWN_SHARE": ["mean"],
        "BB_DPD_SHARE_12M": ["max", "mean"],
        "BB_MONTHS_SINCE_DPD": ["min"],
    }
    out = aggregate(b, ID, num, "BUR")
    out["BUR_COUNT"] = b.groupby(ID).size()
    out["BUR_CREDIT_TYPE_NUNIQUE"] = b.groupby(ID)["CREDIT_TYPE"].nunique()
    out = out.join(one_hot_mean(b, ID, ["CREDIT_ACTIVE", "CREDIT_TYPE", "CREDIT_CURRENCY"], "BUR"))

    # Active vs closed accounts behave differently – aggregate separately
    sub_spec = {"DAYS_CREDIT": ["max", "mean"], "AMT_CREDIT_SUM": ["sum", "mean"],
                "AMT_CREDIT_SUM_DEBT": ["sum", "mean"], "AMT_CREDIT_SUM_OVERDUE": ["sum"],
                "DEBT_CREDIT_RATIO": ["mean", "max"], "DAYS_CREDIT_ENDDATE": ["max", "mean"],
                "AMT_CREDIT_MAX_OVERDUE": ["max"], "BB_DPD_SHARE": ["mean"]}
    for status, tag in [("Active", "ACT"), ("Closed", "CLS")]:
        sub = b[b["CREDIT_ACTIVE"] == status]
        out = out.join(aggregate(sub, ID, sub_spec, f"BUR_{tag}"))
        out[f"BUR_{tag}_COUNT"] = sub.groupby(ID).size()
    out["BUR_ACT_COUNT"] = out["BUR_ACT_COUNT"].fillna(0)
    out["BUR_CLS_COUNT"] = out["BUR_CLS_COUNT"].fillna(0)
    # Recency: credit-seeking in the last year, accounts overdue right now
    out["BUR_COUNT_1Y"] = b[b["DAYS_CREDIT"] >= -365].groupby(ID).size().reindex(out.index).fillna(0)
    out["BUR_ACT_OVERDUE_COUNT"] = ((b["CREDIT_ACTIVE"] == "Active") & (b["CREDIT_DAY_OVERDUE"] > 0)) \
        .groupby(b[ID]).sum().reindex(out.index).astype(float)
    return out


# --------------------------------------------------------------------------- #
# 3. Previous applications
# --------------------------------------------------------------------------- #
_PREV_DAYS = ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"]


def clean_previous(p: pd.DataFrame, dedup: bool = True) -> pd.DataFrame:
    """Clean previous applications.

    ``dedup``: drop rows identical to another row in *every* column except the record ID, keeping
    the first of each group. Dev data: 7,398 rows in 3,260 groups, so 4,138 redundant rows are
    removed (84% cancelled, zero-amount applications); eval data: 455 removed. The data dictionary
    notes that duplicate applications can arise from "error in our system"; they inflate counts
    and shares. Kept for data correctness: the paired CV test (notebook 04, C1) is performance-neutral.
    """
    p = p.copy()
    if dedup:
        p = p.drop_duplicates(subset=[c for c in p.columns if c != "SK_ID_PREV"], keep="first")
    for c in _PREV_DAYS:
        p.loc[p[c] == SENTINEL_DAYS, c] = np.nan
    p.loc[p["SELLERPLACE_AREA"] == -1, "SELLERPLACE_AREA"] = np.nan
    # Zero amounts (77% on cancelled applications) mean "not applicable", not a real zero.
    for c in ["AMT_APPLICATION", "AMT_CREDIT", "AMT_GOODS_PRICE"]:
        p.loc[p[c] == 0, c] = np.nan
    p = p.replace({"XNA": np.nan, "XAP": np.nan})
    return p


def previous_features(p: pd.DataFrame, dedup: bool = True) -> pd.DataFrame:
    p = clean_previous(p, dedup=dedup)
    p["APP_CREDIT_RATIO"] = _safe_div(p["AMT_APPLICATION"], p["AMT_CREDIT"])   # asked vs granted
    p["CREDIT_GOODS_RATIO"] = _safe_div(p["AMT_CREDIT"], p["AMT_GOODS_PRICE"])
    p["ANNUITY_CREDIT_RATIO"] = _safe_div(p["AMT_ANNUITY"], p["AMT_CREDIT"])
    p["DAYS_LAST_DUE_DIFF"] = p["DAYS_LAST_DUE_1ST_VERSION"] - p["DAYS_LAST_DUE"]  # paid off early/late
    # Implied total interest; undefined when there is no payment schedule (CNT_PAYMENT = 0 for
    # revolving / unused offers - 7,203 approved loans) which would otherwise give a fake -100%.
    p["SIMPLE_INTEREST"] = _safe_div(p["CNT_PAYMENT"].replace(0, np.nan) * p["AMT_ANNUITY"] - p["AMT_CREDIT"],
                                     p["AMT_CREDIT"])

    num = {
        "AMT_ANNUITY": ["max", "mean"],
        "AMT_APPLICATION": ["max", "mean"],
        "AMT_CREDIT": ["max", "mean", "sum"],
        "AMT_DOWN_PAYMENT": ["max", "mean"],
        "RATE_DOWN_PAYMENT": ["max", "mean"],
        "APP_CREDIT_RATIO": ["min", "max", "mean"],
        "CREDIT_GOODS_RATIO": ["mean"],
        "ANNUITY_CREDIT_RATIO": ["mean"],
        "SIMPLE_INTEREST": ["mean", "max"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
        "HOUR_APPR_PROCESS_START": ["mean"],
        "DAYS_LAST_DUE_DIFF": ["mean"],
        "DAYS_TERMINATION": ["max"],
        "NFLAG_INSURED_ON_APPROVAL": ["mean"],
    }
    out = aggregate(p, ID, num, "PREV")
    out["PREV_COUNT"] = p.groupby(ID).size()
    cats = ["NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "NAME_CLIENT_TYPE", "NAME_YIELD_GROUP",
            "NAME_PORTFOLIO", "CHANNEL_TYPE", "NAME_PRODUCT_TYPE", "CODE_REJECT_REASON",
            "NAME_PAYMENT_TYPE"]
    out = out.join(one_hot_mean(p, ID, cats, "PREV"))

    sub_spec = {"AMT_CREDIT": ["mean", "sum"], "APP_CREDIT_RATIO": ["mean"],
                "DAYS_DECISION": ["max", "mean"], "CNT_PAYMENT": ["mean"],
                "AMT_ANNUITY": ["mean"], "SIMPLE_INTEREST": ["mean"]}
    for status, tag in [("Approved", "APR"), ("Refused", "REF")]:
        sub = p[p["NAME_CONTRACT_STATUS"] == status]
        out = out.join(aggregate(sub, ID, sub_spec, f"PREV_{tag}"))
        out[f"PREV_{tag}_COUNT"] = sub.groupby(ID).size()
    for c in ["PREV_APR_COUNT", "PREV_REF_COUNT"]:
        out[c] = out[c].fillna(0)

    # Recency: what happened in the last 2 years
    recent = p[p["DAYS_DECISION"] >= -730]
    out["PREV_COUNT_2Y"] = recent.groupby(ID).size()
    out["PREV_REFUSED_SHARE_2Y"] = recent.assign(
        r=(recent["NAME_CONTRACT_STATUS"] == "Refused").astype(float)).groupby(ID)["r"].mean()

    # Most recent application (ties broken by SK_ID_PREV for determinism) + last-year activity
    last = p.sort_values(["DAYS_DECISION", "SK_ID_PREV"], kind="stable").groupby(ID).tail(1).set_index(ID)
    out["PREV_LAST_REFUSED"] = (last["NAME_CONTRACT_STATUS"] == "Refused").astype(float)
    out["PREV_LAST_DAYS_DECISION"] = last["DAYS_DECISION"]
    out["PREV_LAST_AMT_CREDIT"] = last["AMT_CREDIT"]
    out["PREV_LAST_APP_CREDIT_RATIO"] = last["APP_CREDIT_RATIO"]
    out["PREV_LAST_CNT_PAYMENT"] = last["CNT_PAYMENT"]
    y1 = p[p["DAYS_DECISION"] >= -365]
    out["PREV_COUNT_1Y"] = y1.groupby(ID).size().reindex(out.index).fillna(0)
    out["PREV_REFUSED_COUNT_1Y"] = (y1["NAME_CONTRACT_STATUS"] == "Refused").groupby(y1[ID]).sum() \
        .reindex(out.index).fillna(0).astype(float)
    return out


# --------------------------------------------------------------------------- #
# 4. Instalment payments
# --------------------------------------------------------------------------- #
INSTALMENT_KEY = ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]


def collapse_instalments(ins: pd.DataFrame) -> pd.DataFrame:
    """One row per *scheduled instalment*.

    The raw table has one row per *payment*: 5.1% of instalments are paid in several parts
    (e.g. 3,546.00 + 4.10). Comparing each part with the full amount due would flag ~9.8% of
    rows as under-paid when only ~0.05% of instalments truly are. Partial payments are
    therefore summed, and the instalment counts as paid on its *last* payment date.
    """
    g = ins.groupby(INSTALMENT_KEY, sort=False)
    out = g.agg(SK_ID_CURR=("SK_ID_CURR", "first"), DAYS_INSTALMENT=("DAYS_INSTALMENT", "first"),
                AMT_INSTALMENT=("AMT_INSTALMENT", "first"), DAYS_ENTRY_PAYMENT=("DAYS_ENTRY_PAYMENT", "max"),
                N_PAYMENTS=("AMT_PAYMENT", "count"))
    out["AMT_PAYMENT"] = g["AMT_PAYMENT"].sum(min_count=1)      # all-NaN -> NaN (never paid)
    return out.reset_index()


def instalment_features(ins: pd.DataFrame) -> pd.DataFrame:
    i = collapse_instalments(ins)
    # A missing payment means the instalment was never paid -> amount 0 + flag (do NOT drop);
    # an unpaid instalment is by definition also late.
    i["UNPAID"] = i["AMT_PAYMENT"].isna().astype(float)
    i["AMT_PAYMENT"] = i["AMT_PAYMENT"].fillna(0)
    i["DAYS_LATE"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["DAYS_EARLY"] = (i["DAYS_INSTALMENT"] - i["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    i["IS_LATE"] = ((i["DAYS_LATE"] > 0) | (i["UNPAID"] == 1)).astype(float)
    i["IS_LATE_30"] = ((i["DAYS_LATE"] > 30) | (i["UNPAID"] == 1)).astype(float)
    i["PAYMENT_RATIO"] = _safe_div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"])
    i["UNDERPAID"] = (i["AMT_INSTALMENT"] - i["AMT_PAYMENT"]).clip(lower=0)
    i["IS_UNDERPAID"] = (i["UNDERPAID"] > 0.01).astype(float)     # tolerance for float rounding
    i["IS_SPLIT_PAYMENT"] = (i["N_PAYMENTS"] > 1).astype(float)

    spec = {
        "DAYS_LATE": ["max", "mean", "sum"],
        "DAYS_EARLY": ["max", "mean"],
        "IS_LATE": ["mean", "sum"],
        "IS_LATE_30": ["mean", "sum"],
        "PAYMENT_RATIO": ["min", "mean"],
        "UNDERPAID": ["max", "mean", "sum"],
        "IS_UNDERPAID": ["mean"],
        "UNPAID": ["sum"],
        "AMT_INSTALMENT": ["max", "mean", "sum"],
        "AMT_PAYMENT": ["max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["max", "mean"],
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "IS_SPLIT_PAYMENT": ["mean"],
    }
    out = aggregate(i, ID, spec, "INS")
    out["INS_COUNT"] = i.groupby(ID).size()
    out["INS_N_LOANS"] = i.groupby(ID)["SK_ID_PREV"].nunique()

    recent_spec = {"DAYS_LATE": ["max", "mean"], "IS_LATE": ["mean"], "IS_LATE_30": ["mean"],
                   "PAYMENT_RATIO": ["mean", "min"], "UNDERPAID": ["sum"], "IS_UNDERPAID": ["mean"]}
    for days, tag in [(365, "1Y"), (180, "6M")]:
        out = out.join(aggregate(i[i["DAYS_INSTALMENT"] >= -days], ID, recent_spec, f"INS_{tag}"))

    # Recency: last N scheduled instalments, exponentially time-decayed lateness, and trend
    i = i.sort_values([ID, "DAYS_INSTALMENT"], ascending=[True, False], kind="stable")
    i["RECENCY_RANK"] = i.groupby(ID).cumcount()
    last_spec = {"DAYS_LATE": ["mean", "max"], "IS_LATE": ["mean"], "PAYMENT_RATIO": ["mean"]}
    for n in (3, 10):
        out = out.join(aggregate(i[i["RECENCY_RANK"] < n], ID, last_spec, f"INS_LAST{n}"))
    w = 0.5 ** (-i["DAYS_INSTALMENT"] / HALF_LIFE_DAYS)
    out["INS_DECAY_IS_LATE"] = (w * i["IS_LATE"]).groupby(i[ID]).sum() / w.groupby(i[ID]).sum()
    wd = w.where(i["DAYS_LATE"].notna())
    out["INS_DECAY_DAYS_LATE"] = (wd * i["DAYS_LATE"]).groupby(i[ID]).sum() / wd.groupby(i[ID]).sum().replace(0, np.nan)
    recent_late = i[i["DAYS_INSTALMENT"] >= -365].groupby(ID)["IS_LATE"].mean()
    prior_late = i[(i["DAYS_INSTALMENT"] < -365) & (i["DAYS_INSTALMENT"] >= -1095)].groupby(ID)["IS_LATE"].mean()
    out["INS_TREND_IS_LATE"] = recent_late - prior_late          # > 0 = deteriorating
    return out


# --------------------------------------------------------------------------- #
# 5. POS / cash loan monthly balances
# --------------------------------------------------------------------------- #
def pos_features(pos: pd.DataFrame) -> pd.DataFrame:
    p = pos.copy()
    p["HAS_DPD"] = (p["SK_DPD"] > 0).astype(float)
    p["HAS_DPD_DEF"] = (p["SK_DPD_DEF"] > 0).astype(float)
    # 551 rows have more future instalments than total (data error) -> bound progress to [0, 1]
    p["INSTALMENT_PROGRESS"] = (1 - _safe_div(p["CNT_INSTALMENT_FUTURE"], p["CNT_INSTALMENT"])).clip(0, 1)
    spec = {"MONTHS_BALANCE": ["min", "max", "size"], "SK_DPD": ["max", "mean"],
            "SK_DPD_DEF": ["max", "mean"], "HAS_DPD": ["mean"], "HAS_DPD_DEF": ["mean"],
            "CNT_INSTALMENT": ["mean", "max"], "INSTALMENT_PROGRESS": ["mean"]}
    out = aggregate(p, ID, spec, "POS")
    out["POS_N_LOANS"] = p.groupby(ID)["SK_ID_PREV"].nunique()
    out = out.join(one_hot_mean(p, ID, ["NAME_CONTRACT_STATUS"], "POS"))

    # Latest snapshot of each loan: how much is still outstanding today
    last = p.sort_values("MONTHS_BALANCE").groupby("SK_ID_PREV").tail(1)
    out = out.join(aggregate(last, ID, {"CNT_INSTALMENT_FUTURE": ["sum", "mean"],
                                        "INSTALMENT_PROGRESS": ["mean"]}, "POS_LAST"))
    out = out.join(aggregate(p[p["MONTHS_BALANCE"] >= -12], ID,
                             {"SK_DPD": ["max", "mean"], "HAS_DPD": ["mean"]}, "POS_1Y"))
    out = out.join(aggregate(p[p["MONTHS_BALANCE"] >= -3], ID, {"SK_DPD": ["max"], "HAS_DPD": ["mean"]}, "POS_3M"))
    out["POS_TREND_DPD"] = out["POS_3M_HAS_DPD_MEAN"] - out["POS_HAS_DPD_MEAN"]
    return out


# --------------------------------------------------------------------------- #
# 6. Credit-card monthly balances
# --------------------------------------------------------------------------- #
def credit_card_features(cc: pd.DataFrame) -> pd.DataFrame:
    c = cc.copy()
    c["UTILISATION"] = _safe_div(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["PAYMENT_MIN_RATIO"] = _safe_div(c["AMT_PAYMENT_CURRENT"], c["AMT_INST_MIN_REGULARITY"])
    c["BELOW_MIN_PAYMENT"] = (c["AMT_PAYMENT_CURRENT"] < c["AMT_INST_MIN_REGULARITY"]).astype(float)
    c["ATM_SHARE"] = _safe_div(c["AMT_DRAWINGS_ATM_CURRENT"], c["AMT_DRAWINGS_CURRENT"])
    c["HAS_DPD"] = (c["SK_DPD"] > 0).astype(float)
    c["PAYMENT_BALANCE_RATIO"] = _safe_div(c["AMT_PAYMENT_TOTAL_CURRENT"], c["AMT_BALANCE"])
    spec = {
        "AMT_BALANCE": ["max", "mean"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["max", "mean"],
        "UTILISATION": ["max", "mean"],
        "AMT_DRAWINGS_CURRENT": ["max", "mean", "sum"],
        "AMT_DRAWINGS_ATM_CURRENT": ["max", "mean"],
        "CNT_DRAWINGS_CURRENT": ["max", "mean"],
        "ATM_SHARE": ["mean"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean", "sum"],
        "PAYMENT_MIN_RATIO": ["mean", "min"],
        "BELOW_MIN_PAYMENT": ["mean"],
        "PAYMENT_BALANCE_RATIO": ["mean"],
        "AMT_RECEIVABLE_PRINCIPAL": ["mean"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max"],
        "HAS_DPD": ["mean"],
        "MONTHS_BALANCE": ["min", "size"],
        "CNT_INSTALMENT_MATURE_CUM": ["max"],
    }
    out = aggregate(c, ID, spec, "CC")
    out["CC_N_CARDS"] = c.groupby(ID)["SK_ID_PREV"].nunique()
    last = c.sort_values("MONTHS_BALANCE").groupby("SK_ID_PREV").tail(1)
    out = out.join(aggregate(last, ID, {"UTILISATION": ["mean"], "AMT_BALANCE": ["sum"]}, "CC_LAST"))
    out = out.join(aggregate(c[c["MONTHS_BALANCE"] >= -6], ID,
                             {"UTILISATION": ["mean", "max"], "HAS_DPD": ["mean"],
                              "BELOW_MIN_PAYMENT": ["mean"]}, "CC_6M"))
    out = out.join(aggregate(c[c["MONTHS_BALANCE"] >= -3], ID,
                             {"UTILISATION": ["mean"], "AMT_BALANCE": ["mean"], "BELOW_MIN_PAYMENT": ["mean"]}, "CC_3M"))
    u12 = c[c["MONTHS_BALANCE"] >= -12].groupby(ID)["UTILISATION"].mean()
    out["CC_TREND_UTILISATION"] = out["CC_3M_UTILISATION_MEAN"] - u12   # > 0 = utilisation rising
    return out


# --------------------------------------------------------------------------- #
# Master builder
# --------------------------------------------------------------------------- #
def build_features(folder: Path, app_file: str, verbose: bool = True, dedup_previous: bool = True) -> pd.DataFrame:
    """Full cleaning + feature-engineering pipeline -> one row per SK_ID_CURR."""
    return build_features_from_tables(load_tables(folder, app_file), verbose=verbose, dedup_previous=dedup_previous)


def build_features_from_tables(t: dict, verbose: bool = True, dedup_previous: bool = True) -> pd.DataFrame:
    """Same as ``build_features`` but from already-loaded tables (used by the tests)."""
    app = application_features(clean_application(t["app"])).set_index(ID)

    blocks = {
        "BUR": bureau_features(t["bureau"], t["bureau_bal"]),
        "PREV": previous_features(t["prev"], dedup=dedup_previous),
        "INS": instalment_features(t["inst"]),
        "POS": pos_features(t["pos"]),
        "CC": credit_card_features(t["cc"]),
    }
    # Absence of history is itself a signal -> HAS_<table> flags
    flags = pd.DataFrame({f"HAS_{n}": app.index.isin(b.index).astype(int)
                          for n, b in blocks.items()}, index=app.index)
    df = pd.concat([app, *[b.reindex(app.index) for b in blocks.values()], flags], axis=1)
    if verbose:
        for n, b in blocks.items():
            print(f"{n:5s}: {b.shape[1]:4d} features, coverage {flags[f'HAS_{n}'].mean():.1%}")

    # Cross-table features: total obligations relative to income
    inc = df["AMT_INCOME_TOTAL"]
    cross = pd.DataFrame({
        "X_BUR_ACT_DEBT_INCOME": _safe_div(df["BUR_ACT_AMT_CREDIT_SUM_DEBT_SUM"], inc),
        "X_TOTAL_ANNUITY_INCOME": _safe_div(df["AMT_ANNUITY"] + df["BUR_AMT_ANNUITY_MEAN"].fillna(0), inc),
        "X_PREV_CREDIT_TO_CURRENT": _safe_div(df["PREV_AMT_CREDIT_MEAN"], df["AMT_CREDIT"]),
        "X_ANY_PAST_DELINQUENCY": ((df["INS_IS_LATE_MEAN"].fillna(0) > 0)
                                   | (df["POS_HAS_DPD_MEAN"].fillna(0) > 0)
                                   | (df["BUR_BB_DPD_SHARE_MAX"].fillna(0) > 0)).astype(int),
    }, index=df.index)
    df = pd.concat([df, cross], axis=1).replace([np.inf, -np.inf], np.nan)
    if verbose:
        print(f"TOTAL: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return _cat_cols(df)


def align_to(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reindex a scoring frame to the training schema.

    A category *share* column that is absent from the scoring data means that category
    never occurred, so for clients who do have history in that table the share is 0 (not
    NaN). Any other missing column stays NaN.
    """
    out = df.reindex(columns=columns)
    for c in set(columns) - set(df.columns):
        if c.endswith("_SHARE"):
            block = c.split("_")[0] if not c.startswith("BUR_") else "BUR"
            has = f"HAS_{block}"
            if has in out.columns:
                out.loc[out[has] == 1, c] = 0.0
    return out
