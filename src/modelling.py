"""Model pipelines, cross-validation, feature selection and evaluation utilities.

Everything that *learns from data* lives here so it is fitted inside each CV fold:
rare-category grouping, encoders, imputers, scalers and feature selection.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp, rankdata
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, FunctionTransformer, TargetEncoder

RANDOM_STATE = 42


def _performance_cores() -> int:
    """Physical performance cores (Apple silicon) - using efficiency cores or hyper-threads
    makes OpenMP-based boosters *slower* on small data because of barrier overhead."""
    import os, subprocess
    if "ASTERIA_N_JOBS" in os.environ:
        return int(os.environ["ASTERIA_N_JOBS"])
    for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            return int(subprocess.check_output(["sysctl", "-n", key], text=True).strip())
        except Exception:
            pass
    return max(1, (os.cpu_count() or 2) // 2)


N_JOBS = _performance_cores()
EARLY_STOPPING = 300   # rounds of patience; 100 proved unstable on ~350-positive validation folds
PROGRESS_LOG = None   # set to a Path to append progress lines (visible while a notebook runs)


def log(msg: str):
    print(msg, flush=True)
    if PROGRESS_LOG is not None:
        with open(PROGRESS_LOG, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")


# --------------------------------------------------------------------------- #
# Transformers
# --------------------------------------------------------------------------- #
class CategoryCaster(BaseEstimator, TransformerMixin):
    """Learns category levels on the training fold and casts columns consistently.

    * Levels seen fewer than ``min_count`` times are merged into ``'__RARE__'``
      (e.g. NAME_INCOME_TYPE 'Student' with 1 row).
    * Unseen levels at transform time also map to ``'__RARE__'``.
    * ``output='category'`` -> pandas category dtype (LightGBM / XGBoost / HistGB native).
      ``output='codes'``    -> integer codes with NaN for missing (Random Forest).
    """

    def __init__(self, cat_cols=None, min_count=30, output="category"):
        self.cat_cols = cat_cols
        self.min_count = min_count
        self.output = output

    def fit(self, X, y=None):
        self.levels_ = {}
        for c in self.cat_cols:
            vc = X[c].value_counts()
            self.levels_[c] = sorted(vc[vc >= self.min_count].index.astype(str)) + ["__RARE__"]
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        for c, levels in self.levels_.items():
            s = X[c].astype(object)
            known = s.isin(levels)
            s = s.where(known | s.isna(), "__RARE__")
            cat = pd.Categorical(s, categories=levels)
            X[c] = cat if self.output == "category" else pd.Series(cat.codes, index=X.index).replace(-1, np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class TargetEncodeAdd(BaseEstimator, TransformerMixin):
    """Adds smoothed target-mean encodings ``TE_<col>`` for high-cardinality categoricals.

    Leakage control: ``fit_transform`` (what a Pipeline calls on the training fold) uses
    sklearn's *cross-fitting*: each training row is encoded by a model that never saw its
    own label. ``transform`` (validation / test rows) uses the encoder fitted on the whole
    training fold. Smoothing shrinks rare categories toward the global default rate.
    """

    def __init__(self, cols=None, drop_original=False, random_state=RANDOM_STATE):
        self.cols = cols
        self.drop_original = drop_original
        self.random_state = random_state

    def _prep(self, X):
        return X[self.cols].astype(object).where(X[self.cols].notna(), "__NA__")

    def fit(self, X, y):
        self.enc_ = TargetEncoder(target_type="binary", smooth="auto",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=self.random_state)).fit(self._prep(X), y)
        return self

    def _attach(self, X, enc):
        X = X.copy()
        for j, c in enumerate(self.cols):
            X[f"TE_{c}"] = enc[:, j]
        return X.drop(columns=self.cols) if self.drop_original else X

    def fit_transform(self, X, y=None, **kw):
        self.enc_ = TargetEncoder(target_type="binary", smooth="auto",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=self.random_state))
        return self._attach(X, self.enc_.fit_transform(self._prep(X), y))

    def transform(self, X):
        return self._attach(X, self.enc_.transform(self._prep(X)))


class SeedBag:
    """K copies of one model trained with different seeds; predictions are averaged.
    Reduces the variance of stochastic learners (row/column subsampling) at K x cost."""

    def __init__(self, members):
        self.members = members


def _to_object(X):
    return X.astype(object).where(X.notna(), "missing")


def linear_preprocessor(cat_cols, num_cols):
    """Impute -> robust (quantile-normal) scaling for numerics; one-hot for categoricals.

    QuantileTransformer acts as an outlier-proof scaler: extreme incomes or overdue
    amounts can no longer dominate the linear model.
    """
    cat_pipe = make_pipeline(
        FunctionTransformer(_to_object, feature_names_out="one-to-one"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                      sparse_output=False))
    num_pipe = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        QuantileTransformer(output_distribution="normal", n_quantiles=200,
                            random_state=RANDOM_STATE))
    return ColumnTransformer([("cat", cat_pipe, cat_cols), ("num", num_pipe, num_cols)])


# --------------------------------------------------------------------------- #
# Model factories
# --------------------------------------------------------------------------- #
def make_model(name: str, cat_cols: list[str], num_cols: list[str], te_cols=None, **params):
    """Return an unfitted sklearn-compatible estimator/pipeline for ``name``.

    ``te_cols``: categoricals to target-encode inside the pipeline. For the linear model they
    *replace* the one-hot block (58 dummies -> 1 risk-ordered column); for trees the encoding
    is *added* next to the native categorical.
    """
    te_cols = [c for c in (te_cols or []) if c in cat_cols]
    if te_cols:
        inner = make_model(name, [c for c in cat_cols if c not in te_cols] if name == "logreg" else cat_cols,
                           num_cols + [f"TE_{c}" for c in te_cols], **params)
        te = TargetEncodeAdd(te_cols, drop_original=(name == "logreg"))
        return Pipeline([("te", te)] + inner.steps)
    if name == "logreg":
        p = dict(C=0.05, class_weight=None, max_iter=2000)
        p.update(params)
        return Pipeline([("prep", linear_preprocessor(cat_cols, num_cols)),
                         ("clf", LogisticRegression(**p))])
    if name == "rf":
        p = dict(n_estimators=500, min_samples_leaf=20, max_features=0.2,
                 class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=RANDOM_STATE)
        p.update(params)
        return Pipeline([("cat", CategoryCaster(cat_cols, output="codes")),
                         ("clf", RandomForestClassifier(**p))])
    if name == "hgb":
        p = dict(learning_rate=0.05, max_iter=1000, max_leaf_nodes=31, min_samples_leaf=40,
                 l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                 n_iter_no_change=50, scoring="roc_auc", categorical_features="from_dtype",
                 random_state=RANDOM_STATE)
        p.update(params)
        return Pipeline([("cat", CategoryCaster(cat_cols, output="category")),
                         ("clf", HistGradientBoostingClassifier(**p))])
    if name == "lgbm":
        p = dict(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=0.1,
                 reg_lambda=1.0, metric="auc", n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=-1)
        p.update(params)
        return Pipeline([("cat", CategoryCaster(cat_cols, output="category")),
                         ("clf", lgb.LGBMClassifier(**p))])
    if name == "xgb":
        p = dict(n_estimators=3000, learning_rate=0.02, max_depth=5, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=1.0,
                 tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
                 eval_metric="auc", n_jobs=N_JOBS, random_state=RANDOM_STATE)
        p.update(params)
        return Pipeline([("cat", CategoryCaster(cat_cols, output="category")),
                         ("clf", xgb.XGBClassifier(**p))])
    raise ValueError(name)


BOOSTERS = {"lgbm", "xgb"}


def fit_model(model, name, X_tr, y_tr, X_val=None, y_val=None, early_stopping=None):
    """Fit; for LightGBM/XGBoost use the validation fold for early stopping.

    All preprocessing steps (target encoding, category casting) are fitted on the training
    fold only (``model[:-1].fit_transform``), then applied to the validation fold.
    """
    early_stopping = early_stopping or EARLY_STOPPING
    if name in BOOSTERS and X_val is not None:
        prep = model[:-1]
        Xt = prep.fit_transform(X_tr, y_tr)
        Xv = prep.transform(X_val)
        clf = model.named_steps["clf"]
        if name == "lgbm":
            clf.fit(Xt, y_tr, eval_X=(Xv,), eval_y=(y_val,), eval_metric="auc",
                    callbacks=[lgb.early_stopping(early_stopping, first_metric_only=True, verbose=False)])
            best = clf.best_iteration_
        else:
            clf.set_params(early_stopping_rounds=early_stopping)
            clf.fit(Xt, y_tr, eval_set=[(Xv, y_val)], verbose=False)
            best = clf.best_iteration + 1
        return model, best
    model.fit(X_tr, y_tr)
    return model, None


def predict_proba(model, name, X):
    if isinstance(model, SeedBag):
        return np.mean([predict_proba(m, name, X) for m in model.members], axis=0)
    if name == "xgb":
        clf = model.named_steps["clf"]
        Xt = model[:-1].transform(X)
        it = getattr(clf, "best_iteration", None)
        if it is not None:
            return clf.predict_proba(Xt, iteration_range=(0, it + 1))[:, 1]
        return clf.predict_proba(Xt)[:, 1]
    return model.predict_proba(X)[:, 1]


def cross_validate(name, X, y, cat_cols, num_cols, params=None, n_splits=5, seed=RANDOM_STATE,
                   verbose=False, n_seeds=1, te_cols=None, early_stopping=None):
    """Stratified K-fold CV. Returns dict with fold AUCs, OOF predictions, best iterations.

    ``n_seeds > 1`` trains a SeedBag per fold (stochastic models only). Folds are always
    defined by ``seed`` so results of different configurations are *paired* fold by fold.
    """
    params = params or {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    aucs, iters, models = [], [], []
    t0 = time.time()
    seeds = [RANDOM_STATE + 1000 * s for s in range(n_seeds)] if name != "logreg" else [RANDOM_STATE]
    for k, (tr, va) in enumerate(skf.split(X, y)):
        members, its = [], []
        for sd in seeds:
            m = make_model(name, cat_cols, num_cols, te_cols=te_cols, **{**params, "random_state": sd})
            m, best = fit_model(m, name, X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], early_stopping)
            members.append(m); its.append(best)
        m = members[0] if len(members) == 1 else SeedBag(members)
        best = its[0] if len(its) == 1 else (int(np.mean(its)) if its[0] else None)
        oof[va] = predict_proba(m, name, X.iloc[va])
        aucs.append(roc_auc_score(y.iloc[va], oof[va]))
        iters.append(best)
        models.append(m)
        if verbose:
            print(f"  fold {k}: AUC {aucs[-1]:.4f}" + (f"  best_iter {best}" if best else ""))
    return {"name": name, "params": params, "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)), "fold_auc": aucs, "oof": oof,
            "oof_auc": roc_auc_score(y, oof), "best_iters": iters, "models": models,
            "seconds": time.time() - t0, "n_seeds": n_seeds, "te_cols": te_cols}


def paired_comparison(base, new, label=""):
    """Fold-paired comparison of two CV runs on the SAME folds.
    Decision rule: accept if mean gain >= +0.001 AND the gain is positive in >= 4/5 folds."""
    d = np.array(new["fold_auc"]) - np.array(base["fold_auc"])
    out = {"change": label, "base_auc": base["auc_mean"], "new_auc": new["auc_mean"],
           "mean_gain": d.mean(), "folds_better": int((d > 0).sum()), "n_folds": len(d),
           "paired_t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else np.inf,
           "pooled_oof_gain": new["oof_auc"] - base["oof_auc"]}
    out["accept"] = bool(out["mean_gain"] >= 0.001 and out["folds_better"] >= len(d) - 1)
    return out


def random_search(name, X, y, cat_cols, num_cols, space, n_iter=20, n_splits=5,
                  seed=RANDOM_STATE, base_params=None, te_cols=None):
    """Random search over ``space`` (dict of lists / scipy distributions) with CV."""
    from sklearn.model_selection import ParameterSampler
    rows, best = [], None
    for i, p in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=seed)):
        p = {**(base_params or {}), **p}
        r = cross_validate(name, X, y, cat_cols, num_cols, p, n_splits=n_splits, seed=seed, te_cols=te_cols)
        rows.append({**{k: v for k, v in p.items()}, "auc_mean": r["auc_mean"],
                     "auc_std": r["auc_std"], "mean_best_iter": np.mean([b or 0 for b in r["best_iters"]]),
                     "seconds": r["seconds"]})
        if best is None or r["auc_mean"] > best["auc_mean"]:
            best = r
        log(f"{name} [{i + 1:2d}/{n_iter}] AUC {r['auc_mean']:.4f} ± {r['auc_std']:.4f} "
              f"({r['seconds']:.0f}s)  best so far {best['auc_mean']:.4f}")
    return pd.DataFrame(rows).sort_values("auc_mean", ascending=False), best


# --------------------------------------------------------------------------- #
# Feature selection (fit on training data only)
# --------------------------------------------------------------------------- #
def univariate_auc(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """|AUC - 0.5| + 0.5 of each numeric feature on its own (NaN filled with median)."""
    out = {}
    for c in X.select_dtypes("number").columns:
        x = X[c]
        if x.notna().sum() < 50 or x.nunique() < 2:
            out[c] = 0.5
            continue
        a = roc_auc_score(y, x.fillna(x.median()))
        out[c] = max(a, 1 - a)
    return pd.Series(out).sort_values(ascending=False)


def filter_selection(X: pd.DataFrame, y: pd.Series, max_missing=0.97, max_dominant=0.995,
                     corr_threshold=0.95):
    """Stage-1 filter: drop near-empty, near-constant and highly-correlated features.

    For each highly correlated pair the feature with the *higher univariate AUC* is kept.
    Returns (kept_columns, report_dataframe).
    """
    report = []
    num = X.select_dtypes("number")
    miss = num.isna().mean()
    dominant = num.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
    drop_missing = set(miss[miss > max_missing].index)
    drop_const = set(dominant[dominant > max_dominant].index) - drop_missing
    report += [(c, "missing>{:.0%}".format(max_missing)) for c in drop_missing]
    report += [(c, "near-constant") for c in drop_const]

    remaining = [c for c in num.columns if c not in drop_missing | drop_const]
    uauc = univariate_auc(num[remaining], y)
    order = uauc.index.tolist()                       # strongest first
    corr = num[order].corr(method="spearman").abs()
    drop_corr = set()
    for i, c in enumerate(order):
        if c in drop_corr:
            continue
        partners = corr.index[(corr[c] > corr_threshold) & (corr.index != c)]
        for p in partners:
            if p not in drop_corr and order.index(p) > i:
                drop_corr.add(p)
                report.append((p, f"corr>{corr_threshold} with {c}"))
    drops = drop_missing | drop_const | drop_corr
    kept = [c for c in X.columns if c not in drops]
    return kept, pd.DataFrame(report, columns=["feature", "reason"]), uauc


def permutation_selection(cv_result, X, y, cat_cols, n_repeats=3, seed=RANDOM_STATE, n_splits=5):
    """Stage-2 embedded selection: permutation importance on each CV *validation* fold.

    Uses the fold models already trained in ``cv_result`` so importance is measured on
    data the model has not seen (unlike gain importance, which is biased toward
    high-cardinality / noisy features).
    """
    rng = np.random.default_rng(seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    imp = pd.DataFrame(0.0, index=X.columns, columns=range(n_splits))
    for k, ((_, va), m) in enumerate(zip(skf.split(X, y), cv_result["models"])):
        Xv, yv = X.iloc[va].copy(), y.iloc[va]
        base = roc_auc_score(yv, predict_proba(m, cv_result["name"], Xv))
        for c in X.columns:
            orig = Xv[c].copy()
            drops = []
            for _ in range(n_repeats):
                Xv[c] = orig.sample(frac=1.0, random_state=int(rng.integers(1e9))).values
                drops.append(base - roc_auc_score(yv, predict_proba(m, cv_result["name"], Xv)))
            Xv[c] = orig
            imp.loc[c, k] = np.mean(drops)
        log(f"permutation importance: fold {k + 1}/{n_splits} done")
    out = pd.DataFrame({"importance_mean": imp.mean(axis=1), "importance_std": imp.std(axis=1),
                        "folds_positive": (imp > 0).sum(axis=1)})
    return out.sort_values("importance_mean", ascending=False)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def ks_statistic(y, p):
    p = np.asarray(p)
    y = np.asarray(y)
    return ks_2samp(p[y == 1], p[y == 0]).statistic


def credit_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"ROC_AUC": auc, "Gini": 2 * auc - 1, "PR_AUC": average_precision_score(y, p),
            "KS": ks_statistic(y, p), "Brier": brier_score_loss(y, p),
            "Brier_baseline": brier_score_loss(y, np.full(len(y), np.mean(y)))}


def decile_table(y, p, n=10) -> pd.DataFrame:
    """Lift / gains table: applicants sorted riskiest-first into ``n`` equal bands."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["band"] = pd.qcut(rankdata(-df["p"], method="ordinal"), n, labels=range(1, n + 1))
    t = df.groupby("band", observed=True).agg(applicants=("y", "size"), defaults=("y", "sum"),
                                              mean_pd=("p", "mean"), min_pd=("p", "min"))
    t["default_rate"] = t["defaults"] / t["applicants"]
    t["lift"] = t["default_rate"] / df["y"].mean()
    t["cum_defaults_captured"] = t["defaults"].cumsum() / df["y"].sum()
    return t


def fold_average_predict(cv_result, X) -> np.ndarray:
    """Predict new data by averaging the K fold models of a CV run (a K-model bag)."""
    return np.mean([predict_proba(m, cv_result["name"], X) for m in cv_result["models"]], axis=0)


def search_blend_weights(oofs: dict, y, step=0.1):
    """Grid-search non-negative weights (summing to 1) for a probability blend on OOF preds."""
    import itertools
    names = list(oofs)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 3)
    best = (None, -1)
    for w in itertools.product(grid, repeat=len(names)):
        if not np.isclose(sum(w), 1):
            continue
        p = sum(wi * oofs[n] for wi, n in zip(w, names))
        a = roc_auc_score(y, p)
        if a > best[1]:
            best = (dict(zip(names, w)), a)
    return best


def fbeta_from_counts(tp, fp, fn, beta=1.0) -> float:
    """F-beta = (1 + b^2) * P * R / (b^2 * P + R). beta > 1 weights recall more (F2: recall x2)."""
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / denom) if denom else 0.0


def best_fbeta_threshold(y, p, beta=1.0) -> float:
    """PD cut-off that maximises F-beta on (y, p). Call it on TRAINING (OOF) predictions only;
    choosing a cut-off on the evaluation set would make that evaluation optimistic."""
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    b2 = beta * beta
    f = (1 + b2) * pr[:-1] * rc[:-1] / np.maximum(b2 * pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f))])


def threshold_metrics(y, p, thresholds: dict) -> pd.DataFrame:
    """Confusion-matrix metrics (incl. accuracy, F1, F2, MCC) at each named PD cut-off."""
    from sklearn.metrics import matthews_corrcoef
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for name, t in thresholds.items():
        yh = (p >= t).astype(int)
        tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
        fn = int(((yh == 0) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
        rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        rows.append({"cut_off": name, "PD_threshold": t, "declined": yh.mean(),
                     "accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + spec) / 2,
                     "precision": tp / max(tp + fp, 1), "recall": rec, "specificity": spec,
                     "F1": fbeta_from_counts(tp, fp, fn, 1), "F2": fbeta_from_counts(tp, fp, fn, 2),
                     "MCC": matthews_corrcoef(y, yh), "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    return pd.DataFrame(rows).set_index("cut_off")


def bootstrap_ci(y, p, compare: dict | None = None, n_boot: int = 2000, seed: int = RANDOM_STATE,
                 level: float = 0.95) -> pd.DataFrame:
    """Percentile-bootstrap confidence intervals for hold-out metrics.

    Resamples applicants with replacement. ``compare`` = {name: predictions} adds the paired
    AUC difference (``p`` minus each), which shows whether two models are really different on
    the same applicants (an interval containing 0 means "statistically tied").
    """
    y, p = np.asarray(y), np.asarray(p)
    compare = {k: np.asarray(v) for k, v in (compare or {}).items()}
    rng = np.random.default_rng(seed)
    point = {"ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p)}
    point["Gini"] = 2 * point["ROC_AUC"] - 1
    point.update({f"AUC diff vs {k}": point["ROC_AUC"] - roc_auc_score(y, q) for k, q in compare.items()})
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a = roc_auc_score(y[i], p[i])
        draws["ROC_AUC"].append(a); draws["Gini"].append(2 * a - 1)
        draws["PR_AUC"].append(average_precision_score(y[i], p[i])); draws["Brier"].append(brier_score_loss(y[i], p[i]))
        for k, q in compare.items():
            draws[f"AUC diff vs {k}"].append(a - roc_auc_score(y[i], q[i]))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    rows = [{"metric": k, "estimate": point[k], "ci_low": np.percentile(v, lo), "ci_high": np.percentile(v, hi)}
            for k, v in draws.items()]
    out = pd.DataFrame(rows).set_index("metric")
    out["significant"] = np.where(out.index.str.startswith("AUC diff"), (out.ci_low > 0) | (out.ci_high < 0), np.nan)
    return out


def rank_average(preds: list[np.ndarray], weights=None) -> np.ndarray:
    weights = weights or [1] * len(preds)
    r = sum(w * rankdata(p) / len(p) for w, p in zip(weights, preds))
    return r / sum(weights)
