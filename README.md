# Non-Invasive Prediabetes and Diabetes Screening (NHANES 2011-2018)

This project builds a machine learning screening model to find adults at risk of prediabetes or undiagnosed diabetes without using blood tests. We use simple body measurements, blood pressure, and health survey questions from NHANES 2011-2018.

The model is a screening tool for early risk ranking. It is not a medical diagnosis and does not replace an HbA1c lab test.

## 1. Dataset and Study Group

We combined four NHANES cycles (2011-2012, 2013-2014, 2015-2016, and 2017-2018) using participant ID (SEQN).

Study group rules:
- Age 20 years or older and completed the physical exam
- Valid HbA1c measurement
- No previous diabetes or prediabetes diagnosis and no diabetes medicine
- Not pregnant (RIDEXPRG != 1)

Target label:
- 1 (positive): HbA1c >= 5.7% (prediabetes or undiagnosed diabetes)
- 0 (negative): HbA1c < 5.7%

Data split (80% train / 20% test, stratified by cycle and target, seed 42):

| File | Rows | Columns | Positive Rate |
|---|---:|---:|---:|
| results/nhanes_2011_2018_dataset.csv | 15,473 | 66 | 29.6% |
| results/train.csv | 12,378 | 66 | 29.6% |
| results/test.csv | 3,095 | 66 | 29.6% |

The test file (results/test.csv) was kept locked during EDA, feature selection, model tuning, and threshold selection. It was opened only once in the final notebook.

## 2. Final Held-Out Test Results

We compared Logistic Regression, Random Forest, CatBoost, and an equal 50/50 blend of Logistic Regression and CatBoost on the locked 20-feature set (practical_20). We also compared them against a 7-feature ADA-like baseline. All thresholds were locked on 5-fold cross-validation before looking at the test set.

| Model | Features | Locked Threshold | Test ROC-AUC | Test PR-AUC | Test F2 | Test Recall | Test Specificity | Test Brier | Extra Cases vs ADA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADA-like 7 (baseline) | ada_like_7 | 0.319 | 0.7445 | 0.5123 | 0.6033 | 64.5% | 70.5% | 0.1783 | 0 |
| Logistic Regression | practical_20 | 0.313 | 0.7609 | 0.5422 | 0.6464 | 70.0% | 70.0% | 0.1728 | +50 |
| Random Forest | practical_20 | 0.343 | 0.7593 | 0.5423 | 0.6399 | 69.2% | 69.9% | 0.1730 | +43 |
| CatBoost | practical_20 | 0.326 | 0.7654 | 0.5582 | 0.6476 | 70.4% | 69.2% | 0.1709 | +54 |
| Blend 50/50 LR+CB (Final) | practical_20 | 0.319 | 0.7659 | 0.5551 | 0.6466 | 70.2% | 69.5% | 0.1709 | +52 |

Final 50/50 Blend with 95% bootstrap confidence intervals (1,000 stratified resamples):
- ROC-AUC: 0.7659 [0.7476, 0.7834] (Train 5-fold CV: 0.7665)
- PR-AUC: 0.5551 [0.5264, 0.5841] (1.88x lift over 29.6% base rate)
- F2 score: 0.6466 [0.6208, 0.6707]
- Recall: 70.2% [67.1%, 73.0%] (643 of 916 positive cases found)
- Specificity: 69.5% [67.5%, 71.3%] (1,514 of 2,179 negative cases spared)
- Brier score: 0.1709 [0.1657, 0.1765]

Fixed referral budgets on the test set (Final 50/50 Blend):
- Top 20% referred (619 people): 39.0% recall, 57.7% precision (1.95x lift), +26 extra cases vs ADA
- Top 30% referred (928 people): 55.1% recall, 54.4% precision (1.84x lift), +34 extra cases vs ADA
- Top 40% referred (1,238 people): 67.8% recall, 50.2% precision (1.69x lift), +27 extra cases vs ADA

Key checks from earlier validation notebooks:
- Temporal check (trained on 2011-2016, tested on 2017-2018): 50/50 Blend stayed first with 0.7556 ROC-AUC and 72.7% recall.
- Clinical severity check: on cross-validation, the 50/50 Blend caught 81.8% of undiagnosed diabetes cases (HbA1c >= 6.5%), and 94.9% of missed cases were mild prediabetes.
- Main feature groups by CatBoost SHAP share: Demographics and Age (35.6%), Body Size and Central Adiposity (17.5%), Alcohol, Smoking and Diet (16.2%), Long-Term Weight History (12.6%), Sleep, Family and Oral Health (11.9%), and Blood Pressure (6.1%).

## 3. Notebooks and Saved Outputs

Notebooks in order:
1. notebooks/01_eda.ipynb - Target balance, missing values, feature correlations, and cycle shifts.
2. notebooks/02_preprocessing.ipynb - Leakage-safe preprocessing pipelines for linear and tree models.
3. notebooks/03_feature_selection.ipynb - Feature set comparison (from ADA-like 7 up to all 63 features) and selection of practical_20.
4. notebooks/04a_logreg.ipynb - Regularized Logistic Regression tuning and threshold analysis.
5. notebooks/04b_random_forest.ipynb - Random Forest tuning and calibration check.
6. notebooks/04c_catboost.ipynb - CatBoost tuning, missing-value handling, and calibration check.
7. notebooks/05a_model_comparison.ipynb - Cross-validation comparison, calibration, blending, and locking the final model.
8. notebooks/05b_error_analysis.ipynb - Subgroup performance (age, sex, BMI, cycle, family history), error profiles, and clinical severity.
9. notebooks/05c_explainability_and_temporal.ipynb - TreeSHAP feature importance, model agreement, and 2017-2018 temporal validation.
10. notebooks/05d_subset_models.ipynb - Cycle-specific and age-36+ subset experiments.
11. notebooks/06_final_test.ipynb - Single-shot evaluation on results/test.csv, bootstrap CIs, learning curve, and model export.
12. notebooks/07_app_fallback_models.ipynb - Shorter 50/50 blend fallback models (no_device_15, custom_10, ada_like_7) trained on train.csv.

Saved final model files:
- results/models/logreg_practical20.joblib - Fitted Logistic Regression pipeline
- results/models/catboost_practical20.cbm - Fitted CatBoost model (600 trees)
- results/models/catboost_prep_practical20.joblib - CatBoost feature preprocessor
- results/models/model_info.json - Feature list, blend weights, and locked threshold (0.319)
- results/final_metrics.json - Full held-out test metrics and bootstrap CIs
- results/final_test_predictions.csv - Out-of-sample test probabilities and predictions
- results/fallback_models/ - Saved 15-, 10-, and 7-feature fallback blend models and CV thresholds

## 4. Setup and How to Run

The project was tested with Python 3.12. Run commands from the project root folder.

Install dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download raw NHANES files (skip if raw/ is already present):

```bash
python data_prep/prepare_sources.py
```

Build the dataset and create the train/test split:

```bash
python data_prep/build_dataset.py
python data_prep/split_dataset.py
```

Run unit tests:

```bash
pytest -q
```

## 5. Data Notes and Limitations

- NHANES survey weights (such as WTMEC2YR) were not used, so the 29.6% positive rate is the sample rate and not the official US population rate.
- Age (RIDAGEYR) is top-coded at 80 by NHANES for all participants aged 80 and older.
- Positive values in weight_change_1y_kg and reported_weight_change_10y_kg mean weight gain; negative values mean weight loss.
- Single diastolic blood pressure readings below 30 mmHg (including 0) were set to missing before taking the mean.
- For 2011-2016 participants who never drank alcohol in their lifetime, alcohol_frequency was set to 0 to match 2017-2018 coding, and drinks_per_drinking_day was capped at 15.
- Participants who intentionally lost 10+ lb in the past year (WHQ060 == 1) had attempted_weight_loss_1y filled as 1.

## 6. Team

- Osman Kalkan - Data, Feature Selection and Final Modeling
- İrmak Köse - Baseline Modeling and Explainability
- Ferdi Derebaşı - Tree Modeling and Error Analysis
