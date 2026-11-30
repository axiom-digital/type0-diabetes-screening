# Type0: Non-Invasive Prediabetes and Diabetes Screening

Machine learning screening tool to rank adults at risk of prediabetes or undiagnosed diabetes (HbA1c >= 5.7%) without blood tests, built on NHANES 2011-2018 body measurements and health survey data.

Live Web App: https://type0-diabetes-screening-iy3tujxwrjvhwjhrd3tkl2.streamlit.app/

> Note: This is an educational screening tool for early risk ranking. It is not a medical diagnosis and does not replace an HbA1c lab test.

## At a Glance

| Metric | Result | Context |
|---|---|---|
| Study Cohort | 15,473 adults | NHANES 2011-2018 (29.6% HbA1c >= 5.7%) |
| Held-Out Test ROC-AUC | 0.7659 [0.7476, 0.7834] | 50/50 LogReg + CatBoost blend (Train CV: 0.7665) |
| Undiagnosed Diabetes Caught | 81.8% (247 / 302) | HbA1c >= 6.5%; 94.9% of missed cases are mild prediabetes |
| Gain Over ADA-7 Baseline | +52 extra cases | Same locked 3,095-person test set (threshold 0.319) |
| Home No-Device Fallback | 0.7655 CV ROC-AUC | 15 questions without blood pressure cuff or waist tape |

## 1. Dataset and Study Group

Four NHANES cycles (2011-2012, 2013-2014, 2015-2016, 2017-2018) were joined by participant ID (SEQN) using strict screening rules:
- Age 20+ with a completed physical exam and valid HbA1c lab value
- No prior diabetes or prediabetes diagnosis and no diabetes medication
- Not pregnant (RIDEXPRG != 1)

Data was split 80% train / 20% test stratified by cycle and target (seed 42). The test split remained locked until final evaluation.

| Split | File | Rows | Positive Rate |
|---|---|---:|---:|
| Full cohort | results/nhanes_2011_2018_dataset.csv | 15,473 | 29.6% |
| Train (5-fold CV) | results/train.csv | 12,378 | 29.6% |
| Held-out test | results/test.csv | 3,095 | 29.6% |

## 2. Final Held-Out Test Results

All models were trained on the locked 20-feature set (practical_20) and compared against a 7-feature ADA-like baseline. Thresholds were fixed on 5-fold CV (maximizing F2 with specificity >= 70%) before opening results/test.csv.

| Model | Features | Threshold | ROC-AUC | PR-AUC | F2 | Recall | Specificity | Brier | Extra Cases vs ADA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADA-like 7 (Baseline) | ada_like_7 | 0.319 | 0.7445 | 0.5123 | 0.6033 | 64.5% | 70.5% | 0.1783 | 0 |
| Logistic Regression | practical_20 | 0.313 | 0.7609 | 0.5422 | 0.6464 | 70.0% | 70.0% | 0.1728 | +50 |
| Random Forest | practical_20 | 0.343 | 0.7593 | 0.5423 | 0.6399 | 69.2% | 69.9% | 0.1730 | +43 |
| CatBoost | practical_20 | 0.326 | 0.7654 | 0.5582 | 0.6476 | 70.4% | 69.2% | 0.1709 | +54 |
| **50/50 Blend (Final)** | **practical_20** | **0.319** | **0.7659** | **0.5551** | **0.6466** | **70.2%** | **69.5%** | **0.1709** | **+52** |

Referral budget performance on the test set (Final 50/50 Blend):

| Referral Budget | People Referred | Recall | Precision | Lift vs Random | Extra Cases vs ADA |
|---|---:|---:|---:|---:|---:|
| Top 20% | 619 | 39.0% | 57.7% | 1.95x | +26 |
| Top 30% | 928 | 55.1% | 54.4% | 1.84x | +34 |
| Top 40% | 1,238 | 67.8% | 50.2% | 1.69x | +27 |

Additional validation checks:
- 95% bootstrap CIs (1,000 resamples): ROC-AUC [0.7476, 0.7834], PR-AUC [0.5264, 0.5841], Recall [67.1%, 73.0%], Specificity [67.5%, 71.3%].
- Temporal check (2011-2016 train -> 2017-2018 test): 50/50 Blend led with 0.7556 ROC-AUC and 72.7% recall.
- Top SHAP signal groups: Demographics and Age (35.6%), Body Size (17.5%), Lifestyle and Diet (16.2%), Weight History (12.6%), Sleep/Family/Oral Health (11.9%), and Blood Pressure (6.1%).

## 3. Pipeline and Repository Map

### Notebook Stages

| Stage | Notebooks | Summary |
|---|---|---|
| Data and Features | 01_eda, 02_preprocessing, 03_feature_selection | Cohort EDA, leakage-safe pipelines, selection of practical_20 from 63 features |
| Single Models | 04a_logreg, 04b_random_forest, 04c_catboost | 5-fold CV tuning, threshold analysis, and calibration checks |
| Validation and Analysis | 05a_model_comparison, 05b_error_analysis, 05c_explainability_and_temporal, 05d_subset_models | Model blending, subgroup/severity analysis, TreeSHAP, temporal and subset checks |
| Final Evaluation | 06_final_test | Single-shot test evaluation, bootstrap CIs, 1500-tree learning curve, model export |
| App Fallbacks | 07_app_fallback_models | Train-only 50/50 fallback tiers (no_device_15, custom_10, ada_like_7) |
| External Years (separate branches) | 08_external_validation_2009_2010, 08_external_validation_2021_2023 | Out-of-time checks on NHANES 2009-2010 (0.7634 AUC) and 2021-2023 (0.7411 AUC) |

### Key Folders

| Path | Contents |
|---|---|
| data_prep/ | NHANES download, cleaning, cohort filtering, and train/test split scripts |
| src/ | Shared preprocessing pipelines, feature sets, and evaluation helpers |
| results/models/ | Locked final practical_20 blend artifacts, model_info.json, and final test outputs |
| results/fallback_models/ | Saved 15-, 10-, and 7-feature fallback blends for the web app |
| app/streamlit_app.py | Interactive 4-tier screening web app with live TreeSHAP explanations |
| tests/ | Automated unit tests for data integrity, split separation, and pipelines |

## 4. Setup and Quick Start

Tested with Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the interactive web app locally:

```bash
streamlit run app/streamlit_app.py
```

Run unit tests (11 checks):

```bash
pytest -q
```

Rebuild the dataset from raw NHANES files (optional, outputs are already included):

```bash
python data_prep/prepare_sources.py
python data_prep/build_dataset.py
python data_prep/split_dataset.py
```

## 5. Notes and Limitations

- NHANES survey weights (WTMEC2YR) were not applied; the 29.6% positive rate is the sample rate rather than the US national prevalence.
- Age (RIDAGEYR) is top-coded at 80 by NHANES.
- Single diastolic readings below 30 mmHg (including 0) were set to missing before averaging; alcohol coding was harmonized across 2011-2016 and 2017-2018.
- Survey variables such as alcohol frequency reflect observational NHANES correlations (correlation != causation) and are used only for statistical risk ranking.

## 6. Team

- Osman Kalkan - Data, Feature Selection and Final Modeling
- İrmak Köse - Baseline Modeling and Explainability
- Ferdi Derebaşı - Tree Modeling and Error Analysis
