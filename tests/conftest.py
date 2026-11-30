"""Shared fixtures. Raw tables and built feature matrices are cached per test session."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C          # noqa: E402
from src import features as F        # noqa: E402

RNG = np.random.default_rng(0)


@pytest.fixture(scope="session")
def raw_dev():
    return F.load_tables(C.DEV_DIR, "loan_applications.csv")


@pytest.fixture(scope="session")
def raw_eval():
    return F.load_tables(C.EVAL_DIR, "new_loan_applications.csv")


@pytest.fixture(scope="session")
def dev_features():
    return F.build_features(C.DEV_DIR, "loan_applications.csv", verbose=False)


@pytest.fixture(scope="session")
def eval_features():
    return F.build_features(C.EVAL_DIR, "new_loan_applications.csv", verbose=False)


@pytest.fixture(scope="session")
def sample_ids(raw_dev):
    """300 random applicants that have history in every table (for oracle tests)."""
    ids = set(raw_dev["app"].SK_ID_CURR)
    for k in ["bureau", "prev", "inst", "pos", "cc"]:
        ids &= set(raw_dev[k].SK_ID_CURR)
    ids = sorted(ids)
    return list(RNG.choice(ids, size=min(300, len(ids)), replace=False))


def _sample(raw, n=300, seed=0):
    """n random applicants with history in every child table (deterministic per dataset)."""
    ids = set(raw["app"].SK_ID_CURR)
    for k in ["bureau", "prev", "inst", "pos", "cc"]:
        ids &= set(raw[k].SK_ID_CURR)
    ids = sorted(ids)
    return list(np.random.default_rng(seed).choice(ids, size=min(n, len(ids)), replace=False))


class Dataset:
    def __init__(self, name, raw, feats):
        self.name, self.raw, self.feats = name, raw, feats
        self.ids = _sample(raw)
        self.labelled = name == "dev"


@pytest.fixture(scope="session", params=["dev", "eval"])
def ds(request):
    """Runs a test once on the DEVELOPMENT and once on the EVALUATION dataset."""
    if request.param == "dev":
        return Dataset("dev", request.getfixturevalue("raw_dev"), request.getfixturevalue("dev_features"))
    return Dataset("eval", request.getfixturevalue("raw_eval"), request.getfixturevalue("eval_features"))
