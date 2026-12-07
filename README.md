# Asteria Credit-Default Prototype

Prototype probability-of-default (PD) model. It predicts `TARGET` (1 = payment difficulties on a new loan, 0 = otherwise) for 3,000 new applicants, using the application form plus six tables of past loans and credit-bureau history.

**Documentation:** [Model card](MODEL_CARD.md) (intended use, performance with confidence intervals, fairness, limitations, monitoring) · [Licence](LICENSE) (MIT; the course dataset isn't included or covered)

## Project layout

```
asteria-credit-risk/
├── README.md, MODEL_CARD.md, LICENSE, requirements.txt
├── src/
│   ├── config.py        paths & constants (raw data in data/processed/asteria_student_data; override via ASTERIA_DATA_DIR)
│   ├── features.py      stateless cleaning + feature engineering (same code for dev & eval)
│   └── modelling.py     pipelines, CV engine, random search, feature selection, metrics
├── notebooks/
│   ├── 01_eda.ipynb                     problem framing, data-quality audit, drivers
│   ├── 02_feature_engineering.ipynb     build 407 features, verify cleaning, adversarial validation
│   ├── 03_modelling.ipynb               selection, 5 tuned models, blend, hold-out, SHAP, fairness, scoring
│   └── 04_bias_and_improvements.ipynb   bias audit + improvement experiments (train CV only; reports, does not feed back)
├── data/processed/
│   ├── asteria_student_data/   raw data (development + evaluation datasets, template, dictionary)
│   ├── dev_features.parquet    cached feature matrix, 27,000 labelled applicants
│   └── eval_features.parquet   cached feature matrix, 3,000 applicants to score
└── outputs/
    ├── predictions.csv               ← submission (SK_ID_CURR, TARGET = predicted class 1/0, cut-off PD ≥ 0.148)
    ├── predictions_proba.csv         ← supporting file: calibrated PD per applicant (not the submission)
    ├── model_comparison_cv.csv, holdout_metrics.csv, holdout_decile_table.csv, holdout_segments.csv
    ├── holdout_threshold_metrics.csv, holdout_fbeta_metrics.csv, holdout_bootstrap_ci.csv
    ├── experiment_decisions.csv, experiment_results.json   (notebook 04, report only)
    ├── search_*.csv                  full hyper-parameter search logs
    ├── selected_features.txt, final_summary.json, final_model.joblib
    └── figures/                      all plots
```

## Getting the data

The course data is **not included** in this repository; it isn't ours to redistribute. Place the provided `asteria_student_data` folder here:

```
data/processed/asteria_student_data/
├── data_dictionary.csv
├── prediction_template.csv
├── development dataset/   loan_applications.csv + 6 history tables (27,000 labelled applicants)
└── evaluation dataset/    new_loan_applications.csv + 6 history tables (3,000 applicants to score)
```
Or keep it anywhere and point the project at it: `export ASTERIA_DATA_DIR=/path/to/asteria_student_data`.

## How to run (from a fresh clone)

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.14 (developed with 3.14.6)
pip install -r requirements.txt                        # exact versions the project was tested with

cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb 02_feature_engineering.ipynb 03_modelling.ipynb 04_bias_and_improvements.ipynb
cd ..
python tests/independent_fbeta_check.py   # independent F1/F2 reference for the tests (~1 min)
python -m pytest tests -q                 # full test suite: 137 tests (~50 s)
```
**Why this order:** 02 builds the feature cache. 03 trains, evaluates and scores using the **fixed production configuration** in `src/config.py`. 04 runs the bias audit and improvement experiments against 03's results and *reports* them. It doesn't feed back into 03: a from-scratch run showed that feeding ±0.001-sized verdicts back made the pipeline circular and path-dependent. The whole sequence takes about 30 minutes, mostly random search. Results are deterministic (fixed seeds): a from-scratch run from an empty `outputs/` folder reproduced the predictions byte for byte, and later re-runs of notebook 03 after the switch to 0/1 labels reproduced `predictions.csv` exactly.

Boosters use the performance-core count for threads (override with `ASTERIA_N_JOBS`). `QUICK=1` runs notebook 03 with one search iteration per model as a 3-minute smoke test. In VS Code or Jupyter, select the kernel of the environment you installed `requirements.txt` into.

## Approach in one page

**1. Framing.** Binary PD classification with an 8.07% default rate (11.4 : 1). Models are selected on ROC-AUC (also reported as Gini and KS), with PR-AUC as a secondary metric and Brier score for calibration. Accuracy isn't used.

**2. Cleaning (fixed rules, no leakage).**
- `DAYS_EMPLOYED = 365243` (4,959 applicants, all but one of them pensioners): kept as a flag, then set to NaN.
- `365243` placeholders in previous-application dates, `XNA`/`XAP` codes, `SELLERPLACE_AREA = -1` and zero application/credit/goods amounts (mostly cancelled applications, where the amount is not applicable): set to NaN.
- Future-dated and impossible (more than 20 years old) bureau dates: clipped or set to NaN.
- Unpaid instalments: paid amount set to 0 plus an `UNPAID` flag, and counted as late.
- Split payments (5.1% of instalments are paid in parts): summed per instalment before computing lateness and under-payment.
- Duplicate previous applications (rows identical in every column except the ID): 4,138 redundant rows removed, keeping one row per group (3,260 groups covering 7,398 rows; 84% are cancelled, zero-amount applications).
- Open-ended bureau end dates (more than 50 years ahead): flagged, then NaN. Zero-term loans: implied interest NaN. POS progress bounded to [0, 1].
- Constant columns and duplicate `_MODE`/`_MEDI` building statistics: dropped.
- IDs are never used as features (dev and eval use different ID ranges).

**3. Feature engineering (407 features).**
- Affordability ratios (annuity/income, credit/income, credit/goods, loan term).
- External-score combinations.
- Per-client aggregates of bureau history (DPD share, worst status, debt ratio, active vs closed).
- Previous applications (refusal share, asked-vs-granted, implied interest).
- Instalments (days late, under-payment, all-time / 1-year / 6-month windows).
- POS and credit card (DPD, utilisation, paying below the minimum).
- `HAS_<table>` thin-file flags.

**4. Leakage control.**
- Every learned preprocessing step runs inside each CV fold: rare-category grouping, imputation, missing indicators, quantile scaling and encoders.
- Feature selection uses the training split only (never the hold-out). It is not nested inside the folds, so CV scores for the selected set are slightly optimistic; the hold-out gives the unbiased estimate.
- 20% stratified hold-out kept aside, used once.
- Adversarial validation (dev vs eval) AUC = 0.512, close to chance, so no material distribution shift.

**5. Feature selection.**
1. Filter: near-empty, near-constant, Spearman |ρ| > 0.95 (the stronger feature of each pair is kept).
2. Permutation importance on CV validation folds.
3. Keep the smallest set within 0.001 AUC of the best.

**6. Models.**
- Logistic Regression (quantile-normal scaling, one-hot), Random Forest, HistGradientBoosting, **LightGBM**, **XGBoost**.
- Random search with 5-fold stratified CV; early stopping on each validation fold for the boosters.
- Class weighting is tuned, not assumed (`class_weight` for LR and RF, `scale_pos_weight` for LightGBM and XGBoost; HistGB unweighted). No SMOTE or resampling.

**7. Final recipe.**
- Each model is a 5-fold bag.
- Probability blend, with weights chosen on out-of-fold predictions.
- Platt calibration (monotone, so AUC is unchanged).
- Refit on all 27,000 rows and score the 3,000 eval applicants.
- Convert the calibrated PD to the predicted class (1/0) with the F1-optimal cut-off, chosen on out-of-fold predictions.

**8. Responsible-AI.** `CODE_GENDER` is excluded by policy, and the AUC cost of that is measured. Hold-out AUC and calibration are reported by gender, age, income type, contract type and thin-file status.

## Testing

```bash
python tests/independent_fbeta_check.py   # after notebook 03: rebuilds the independent F1/F2 reference (~1 min)
python -m pytest tests -q                # 137 tests, ~50 s
```
Data-level and feature tests run on **both the development and the evaluation datasets**, and dev-vs-eval consistency is tested directly (adversarial validation, score PSI, missingness and unseen categories). The tests cover the raw-data contract, a unit test per cleaning rule, oracle tests (features recomputed independently from raw data for 300 applicants), leakage (target-permutation invariance, row independence, shuffled-label AUC ≈ 0.5, train-only selection), modelling utilities, the improvement-round components (recency features, cross-fitted target encoding, seed bagging, decision rule), threshold metrics (F1/F2 helpers checked against sklearn, train-only cut-off selection, cross-check against an independent calculation), and end-to-end artefacts (notebooks error-free, submission format as the brief specifies (binary 0/1 `TARGET`, exact header, template order), cut-off recorded, stable and validated on the hold-out, and **predictions reproduced from raw CSVs + saved model + cut-off**).

## Results

**Result.** On the 20% hold-out, the final calibrated blend scores **ROC-AUC 0.778 (95% bootstrap CI 0.755–0.800), Gini 0.556 (0.510–0.601), KS 0.437, PR-AUC 0.280 (0.241–0.325)**, against a no-skill PR-AUC of 0.081. Refit on all 27,000 rows, the same recipe scores 0.781 OOF AUC. CV (0.779 OOF), hold-out and full-data estimates agree to within about 0.003, so the model generalises stably.

| | CV AUC (train 80%) | Hold-out AUC | Hold-out Brier |
|---|---|---|---|
| Logistic Regression | 0.769 | 0.765 | 0.0670 |
| Random Forest | 0.764 | 0.767 | 0.0680 |
| HistGradientBoosting | 0.765 | 0.773 | 0.0667 |
| LightGBM | 0.775 | 0.776 | 0.0814 |
| XGBoost | **0.776** | **0.779** | 0.0698 |
| **Final blend (0.4 LR + 0.3 XGB + 0.2 HGB + 0.1 LGBM), calibrated** | 0.779 (OOF) | **0.778** | **0.0661** |

*Hold-out usage:* the hold-out has scored three model versions: the original pipeline (0.777), the version after the improvement round (0.776) and this one (0.778). Every change between them was decided on training-split CV only (notebook 04), so read this as a confirmation; the differences are well inside the hold-out's 95% CI (about ±0.02). The later switch to 0/1 labels re-ran the same model (identical AUC); the hold-out was used to report F1 at the submitted cut-off, not to choose it.

**Key findings**
1. **Feature engineering mattered more than the choice of algorithm.** The child-table aggregates and ratios lifted AUC from 0.742 (raw application data) to 0.771 (notebook 02). The five tuned algorithms are within about 0.015 AUC of each other.
2. **Feature selection** reduced 406 features to **150** and improved CV AUC from 0.765 to 0.772. The permutation-selected candidates (100, 147 and 150 features) are within about 0.003 of each other, so the exact set chosen is somewhat noisy; that's normal for permutation-based selection.
3. **Improvement and cleaning experiments (notebook 04), and a reproducibility lesson.** Recency features, target encoding, seed bagging, previous-application de-duplication and more tuning were each tested with paired-fold CV. **None gives a reliable gain:** the effects are about ±0.001, and a from-scratch (clean-room) run showed several verdicts *flip sign* when the baseline shifts slightly. Notebook 04 therefore reports experiments but no longer feeds back into this notebook; that feedback had made the pipeline circular and path-dependent. The production configuration is fixed in `src/config.py` and justified by mechanism or correctness: early-stopping patience 300 (a safeguard against the unstable early stops seen in XGBoost), de-duplication of previous applications, removing 4,138 redundant rows (data correctness; performance-neutral), and no recency features, target encoding, seed bagging or extra tuning (no consistent gain; the search landscape is flat). With this design, a from-scratch run reproduces the submission **byte for byte**. **The pipeline is at the information limit of this data;** further gains would need new data.
4. **The blend was chosen on OOF predictions, never on the hold-out.** Paired bootstrap on the hold-out: the blend is **statistically tied** with XGBoost (AUC difference −0.0007, CI −0.004 to +0.003), LightGBM and HistGB, and **significantly better** than logistic regression (+0.013, CI +0.006 to +0.020) and random forest (+0.012, CI +0.002 to +0.021). The blend has the best calibration (Brier 0.0661) and PR-AUC.
5. **Calibration is good.** Mean predicted PD matches the observed 8.1% default rate. The scores can be used directly as probabilities.
6. **Business value.** Declining the riskiest 10% of applicants catches 38% of defaults (lift 3.85× in the top decile) and cuts the default rate among approved applicants from 8.1% to 5.5%. 7.5% of good customers would be declined. The top 30% band captures 70% of defaults.

   **Threshold metrics (cut-offs chosen on training-split OOF, applied to the hold-out).** These validate the cut-off *rules*. For the submission, the F1 rule was re-applied to the final model's OOF predictions on all 27,000 rows, giving PD ≥ 0.148 (see *Submission* below).

   | Cut-off | Declined | Accuracy | Precision | Recall | **F1** | **F2** |
   |---|---|---|---|---|---|---|
   | 0.50 (default) | 0.2% | 91.9% | 46.2% | 1.4% | 0.027 | 0.017 |
   | Decline riskiest 10% (PD ≥ 0.19) | 9.7% | 88.3% | 31.3% | 37.6% | 0.342 | 0.362 |
   | F1-optimal (PD ≥ 0.17) | 11.8% | 87.2% | 29.9% | 43.8% | **0.356** | 0.401 |
   | F2-optimal (PD ≥ 0.086) | 29.6% | 73.5% | 18.9% | 69.3% | 0.297 | **0.452** |

   Accuracy is misleading at an 8% default rate: approving everyone scores 91.9% with zero recall. F1 (precision and recall weighted equally) peaks at about 0.36 for a 10–12% decline rate. F2 (recall weighted twice) peaks at 0.45 with a lower cut-off that catches 69% of defaulters, which suits a cautious lender. Training and hold-out F-scores agree to within about 0.03, so the cut-offs generalise. The right cut-off depends on the cost of a missed default compared with a declined good customer, which is a business decision.
7. **Drivers make domain sense.** The combined external credit scores dominate, followed by occupation and organisation type, loan-to-goods ratio, recent instalment lateness, bureau debt ratio and employment length.
8. **Fairness (full audit in notebook 04).**
   * Excluding `CODE_GENDER` costs 0.0025 AUC. But gender can still be **predicted from the remaining features with AUC 0.89** (mainly through occupation, organisation type and car age), so excluding it is necessary but not sufficient. Fairness is therefore judged on outcomes.
   * **Ranking quality is essentially equal across genders** on the 21,600-row training OOF (AUC F 0.775, M 0.772). The hold-out gap (F 0.765, M 0.789) is sampling noise from only about 1,900 men.
   * Male risk is slightly **under-predicted** (hold-out: 9.1% predicted vs 9.8% actual). This is a side-effect of not using gender, and can't be corrected without using it. It's documented for monitoring.
   * At a decline-riskiest-10% policy (training OOF), men are declined more often (13.1% vs 8.4%), in line with their higher default rate (10.8% vs 6.7%). Exact parity on both calibration and error rates is mathematically impossible when base rates differ.
   * Age-derived features add **no reliable value**: removing them changed AUC by −0.0012, −0.0009 and +0.0015 across three runs. A lender could drop them at no measurable cost; they're kept here pending a policy decision.
9. **Tested.** 137 automated tests (`tests/`) cover, for both the development and the evaluation datasets, the data contract, every cleaning rule, independent recomputation of features from the raw data, leakage, dev-vs-eval drift, the improvement-round components, the F1/F2 threshold metrics, the binary submission format and cut-off, and exact reproduction of the submission from the raw CSVs.

**Limitations and next steps**
* With 27k rows and 2,180 defaults, each hold-out AUC estimate has a 95% uncertainty of about ±0.02 (CV fold-to-fold spread about ±0.009), so the differences between the top models aren't significant.
* **Selection bias:** outcomes exist only for approved loans. Reject inference would need the lender's declined-applicant data.
* **Temporal:** the split is random. Validate on a later cohort (out-of-time) and monitor PSI after deployment.
* The external scores are third-party and opaque, and dominate the model. Monitor them, and ask the vendor for their methodology.
* Next steps worth trying: new data sources (rejected applicants, internal bureau), monotone constraints for regulatory explainability, and a WoE scorecard version of the logistic regression.


**Submission (`outputs/predictions.csv`).** As the brief requires, `TARGET` is the **predicted class: 1 = repayment difficulty, 0 = otherwise**, for the 3,000 evaluation applicants in template order (two columns, header, no index). The class comes from the calibrated PD with a cut-off of **PD ≥ 0.148**, chosen by the F1-optimal rule on the final model's out-of-fold predictions (all 27,000 rows; hold-out and evaluation labels not used). The model's role is to flag applications for further review in a resource-efficient way, and F1 weighs reviewers' time on genuine risks (precision) equally against defaulters caught (recall). The F1 curve is flat near its peak (F1 changes by less than 0.01 between PD 0.13 and 0.18; bootstrap 90% range of the cut-off 0.133–0.170), so the cut-off is a sensible operating point rather than a precise optimum.

| Submitted labels | Flagged (TARGET = 1) | Accuracy | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|---|
| Evaluation set (3,000) | 455 (15.2%) | n/a | n/a | n/a | n/a | n/a |
| Dev out-of-fold (27,000) | 15.4% | n/a | 25.6% | 48.8% | 0.336 | 0.413 |
| Hold-out (5,400), expected quality | 15.1% | 84.6% | 25.6% | 47.7% | 0.333 | 0.407 |

Flagged applicants default at about 3× the base rate, and about half of all defaulters are flagged. About three in four flagged applicants would still repay, which is why the label is meant for referral to review, not automatic decline. The calibrated probabilities are kept in `outputs/predictions_proba.csv` (`SK_ID_CURR`, `PD`) for ranking, pricing and other cut-offs.
