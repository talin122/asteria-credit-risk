"""Step 0 – raw data contract: files, schemas, keys, referential integrity, template."""
import pandas as pd
import pytest

from conftest import C

TABLES = ["app", "bureau", "bureau_bal", "prev", "pos", "inst", "cc"]


def test_all_files_present():
    for d in (C.DEV_DIR, C.EVAL_DIR):
        assert d.exists(), d
    assert C.TEMPLATE_PATH.exists() and C.DICTIONARY_PATH.exists()


def test_dev_and_eval_schemas_identical(raw_dev, raw_eval):
    for t in TABLES:
        dev_cols = [c for c in raw_dev[t].columns if c != "TARGET"]
        assert dev_cols == list(raw_eval[t].columns), f"schema differs for {t}"


def test_every_column_documented_in_dictionary(raw_dev):
    dd = pd.read_csv(C.DICTIONARY_PATH, encoding="utf-8-sig")
    documented = set(dd.Row)
    for t in TABLES:
        missing = set(raw_dev[t].columns) - documented
        assert not missing, f"{t}: undocumented columns {missing}"


def test_target_is_binary_and_complete(raw_dev):
    y = raw_dev["app"].TARGET
    assert y.notna().all() and set(y.unique()) == {0, 1}
    assert 0.07 < y.mean() < 0.09          # 8.07% expected


@pytest.mark.parametrize("which", ["dev", "eval"])
def test_primary_keys_unique(which, raw_dev, raw_eval):
    t = raw_dev if which == "dev" else raw_eval
    assert t["app"].SK_ID_CURR.is_unique
    assert t["bureau"].SK_ID_BUREAU.is_unique
    assert t["prev"].SK_ID_PREV.is_unique
    assert not t["pos"].duplicated(["SK_ID_PREV", "MONTHS_BALANCE"]).any()
    assert not t["cc"].duplicated(["SK_ID_PREV", "MONTHS_BALANCE"]).any()
    assert not t["bureau_bal"].duplicated(["SK_ID_BUREAU", "MONTHS_BALANCE"]).any()


@pytest.mark.parametrize("which", ["dev", "eval"])
def test_no_orphan_child_rows(which, raw_dev, raw_eval):
    t = raw_dev if which == "dev" else raw_eval
    ids = set(t["app"].SK_ID_CURR)
    for k in ["bureau", "prev", "pos", "inst", "cc"]:
        assert t[k].SK_ID_CURR.isin(ids).all(), f"orphans in {k}"
    assert t["bureau_bal"].SK_ID_BUREAU.isin(set(t["bureau"].SK_ID_BUREAU)).all()


def test_child_sk_id_curr_consistent_with_previous_table(raw_dev):
    """A loan (SK_ID_PREV) must belong to the same applicant in every table."""
    owner = raw_dev["prev"].set_index("SK_ID_PREV").SK_ID_CURR
    for k in ["pos", "inst", "cc"]:
        m = raw_dev[k][["SK_ID_PREV", "SK_ID_CURR"]].drop_duplicates()
        m = m[m.SK_ID_PREV.isin(owner.index)]
        assert (m.SK_ID_CURR.values == owner.loc[m.SK_ID_PREV].values).all(), k


def test_dev_and_eval_applicants_disjoint(raw_dev, raw_eval):
    assert not set(raw_dev["app"].SK_ID_CURR) & set(raw_eval["app"].SK_ID_CURR)


def test_template_matches_eval_applicants(raw_eval):
    tmpl = pd.read_csv(C.TEMPLATE_PATH)
    assert list(tmpl.columns) == ["SK_ID_CURR", "TARGET"]
    assert tmpl.SK_ID_CURR.is_unique and len(tmpl) == 3000
    assert set(tmpl.SK_ID_CURR) == set(raw_eval["app"].SK_ID_CURR)


def test_monthly_tables_only_contain_past_months(raw_dev, raw_eval):
    for t in (raw_dev, raw_eval):
        for k in ["pos", "cc", "bureau_bal"]:
            assert (t[k].MONTHS_BALANCE <= 0).all(), k
