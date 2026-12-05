# Model Card: Asteria Credit-Default Prototype

## Model details
| | |
|---|---|
| **Type** | Binary classifier: calibrated **probability of default (PD)**, converted to a predicted class with a cut-off |
| **Architecture** | Probability blend of classical ML models: 0.4 Logistic Regression + 0.3 XGBoost + 0.2 HistGradientBoosting + 0.1 LightGBM, each a 5-fold bag, followed by Platt calibration |
| **Inputs** | 150 features per applicant, selected from 407 engineered features (application form, previous loans, POS/cash and credit-card balances, instalment payments, credit-bureau history) |
| **Output** | `TARGET` ∈ {0, 1}: predicted class, 1 = payment difficulties (late by more than X days on at least one of the first Y instalments), set by PD ≥ 0.148 (F1-optimal on out-of-fold predictions). The calibrated PD is also provided (`predictions_proba.csv`) |
| **Status** | **Prototype** for coursework. Not validated for production lending decisions |
| **Code** | `src/` (cleaning, features, modelling), `notebooks/` (analysis), `tests/` (136 tests) |

## Intended use
- **Intended:** ranking and scoring new loan applicants by default risk, to support (not replace) a human credit decision; risk-based pricing or limit-setting using the calibrated PD.
- **Out of scope:** fully automated approve/decline without human review; populations unlike the training data (other countries, products or time periods); any use of the protected attribute `CODE_GENDER`.

## Training and evaluation data
- **Development:** 27,000 labelled applicants (8.07% default rate), split 80/20 (stratified, seed 42) into training (21,600) and a hold-out (5,400).
- **Scoring:** 3,000 unlabelled applicants. `outputs/predictions.csv` holds the predicted class (455 predicted 1, 15.2%); `outputs/predictions_proba.csv` holds the calibrated PD.
- **Data quality:** placeholder values (`365243`), impossible and future dates, split instalment payments, duplicate previous applications and other issues were cleaned with fixed, tested rules (see notebook 01 and `src/features.py`).
- **Dev vs eval drift:** none detected (adversarial AUC 0.513 on the model's 150 features; PSI of the score distribution 0.005).

## Performance (hold-out, 5,400 applicants; 95% bootstrap CIs)
| Metric | Value | 95% CI | No-skill |
|---|---|---|---|
| ROC-AUC | **0.778** | 0.755 – 0.800 | 0.500 |
| Gini | 0.556 | 0.510 – 0.601 | 0 |
| KS | 0.437 | n/a | 0 |
| PR-AUC | 0.280 | 0.241 – 0.325 | 0.081 |
| Brier | 0.0661 | 0.061 – 0.072 | 0.0742 |

The same recipe scores 0.781 OOF AUC when refit on all 27,000 rows. Mean predicted PD matches the observed default rate (8.1%).

**At decision cut-offs** (chosen on training data, applied to the hold-out):

| Policy | Declined | Accuracy | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|---|
| Decline riskiest 10% | 9.7% | 88.3% | 31.3% | 37.6% | 0.342 | 0.362 |
| F1-optimal (PD ≥ 0.17) | 11.8% | 87.2% | 29.9% | 43.8% | **0.356** | 0.401 |
| F2-optimal (PD ≥ 0.086) | 29.6% | 73.5% | 18.9% | 69.3% | 0.297 | **0.452** |

**Submitted cut-off (PD ≥ 0.148).** Re-derived with the F1 rule on the final model's out-of-fold predictions (all 27,000 rows). The F1 curve is flat between PD 0.13 and 0.18 (bootstrap 90% range of the cut-off 0.133–0.170), so 0.148 and the training-split value 0.17 (at the edge of that range) give practically the same out-of-fold F1; choosing 0.17 because it scores better on the hold-out would be selecting on the hold-out. Expected quality of the submitted labels (hold-out): 15.1% flagged, accuracy 84.6%, precision 25.6%, recall 47.7%, **F1 0.333**, F2 0.407.

Accuracy is not a meaningful headline metric: approving everyone is 91.9% accurate. The cut-off is a business choice that depends on the cost of a default compared with a declined good customer.

**Main drivers** (SHAP): external credit scores, occupation and organisation type, loan-to-goods ratio, recent instalment lateness, bureau debt ratio, employment length.

## Fairness
- `CODE_GENDER` is **excluded** from the model (a protected characteristic in consumer credit). Including it would add only about 0.002 AUC.
- **Proxies remain:** gender can be predicted from the model's features with AUC 0.89 (occupation, organisation type, car age), so fairness is assessed on outcomes.
- **Ranking:** essentially equal (training OOF AUC: women 0.775, men 0.772).
- **Calibration:** good for women. Men's risk is slightly under-predicted (max decile error 0.033 vs 0.018). This can't be corrected without using gender, so it is documented for monitoring.
- **Decisions:** at a decline-10% policy, men are declined more often (13.0% vs 8.4%), in line with their higher actual default rate (10.8% vs 6.7%).
- **Age:** age-derived features add no reliable value (−0.0012 / −0.0009 / +0.0015 AUC across runs). Removing them is a low-cost option and needs a policy decision.
- Performance holds across segments (AUC 0.75–0.84 by contract type, income type, age band, bureau history and new vs repeat client).

## Limitations and risks
- **Selection bias:** outcomes exist only for approved loans (no reject inference), so risk may be under-estimated for profiles that were historically declined.
- **Temporal validity:** the split is random, not by time. Validate on a later cohort before any use.
- **Vendor dependence:** the external scores (`EXT_SOURCE_*`) dominate the model and are opaque third-party inputs.
- **Statistical precision:** every AUC carries about ±0.02 uncertainty. The blend is statistically tied with XGBoost alone, and significantly better than logistic regression and random forest.
- **Information limit:** tested improvements (recency features, target encoding, seed bagging, more tuning) gave no reliable gain. Effects of about ±0.001 were not stable across runs.

## Monitoring (if deployed)
- Population stability (PSI) of the score and the top features; alert at PSI > 0.1.
- Monthly AUC and calibration once outcomes mature, overall and by gender and age band.
- External-score availability and distribution.
- Re-check the decline policy against realised losses.

## Reproducibility
Deterministic (fixed seeds, pinned package versions). A from-scratch run (empty `outputs/`) reproduces `outputs/predictions.csv` byte for byte, and all 136 tests pass. See the README for run instructions.
