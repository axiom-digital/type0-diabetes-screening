# interactive non-invasive diabetes screening demo for all 4 model tiers
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_sets import FEATURE_SETS, raw_input_cols

st.set_page_config(
    page_title="Type0 Diabetes Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# custom clinical styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #115E59 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.10);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #CCFBF1;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #E2E8F0;
        margin: 0;
        max-width: 820px;
    }
    .card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0D9488;
        margin-bottom: 0.5rem;
    }
    .result-card-high {
        background: linear-gradient(180deg, #FFF7ED 0%, #FFFFFF 100%);
        border: 1.5px solid #FB923C;
        border-radius: 16px;
        padding: 1.35rem 1.4rem;
        margin-bottom: 1rem;
    }
    .result-card-low {
        background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
        border: 1.5px solid #14B8A6;
        border-radius: 16px;
        padding: 1.35rem 1.4rem;
        margin-bottom: 1rem;
    }
    .pill-high {
        display: inline-block;
        background: #FFEDD5;
        color: #C2410C;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
    }
    .pill-low {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
    }
    .big-prob {
        font-size: 2.8rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
        margin: 0.45rem 0 0.25rem 0;
    }
    .risk-bar-wrap {
        position: relative;
        height: 14px;
        background: #E2E8F0;
        border-radius: 999px;
        margin: 0.85rem 0 0.4rem 0;
        overflow: visible;
    }
    .risk-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .thr-marker {
        position: absolute;
        top: -4px;
        width: 3px;
        height: 22px;
        background: #0F172A;
        border-radius: 2px;
    }
    .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.6rem;
        margin-top: 0.85rem;
    }
    .mini-stat {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.6rem 0.7rem;
        text-align: center;
    }
    .mini-stat-label {
        font-size: 0.72rem;
        color: #64748B;
        font-weight: 600;
    }
    .mini-stat-val {
        font-size: 1.05rem;
        color: #0F172A;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .disclaimer {
        background: #F8FAFC;
        border-left: 4px solid #64748B;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.75rem;
    }
    div[data-testid="stRadio"] > div {
        gap: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TIER_META = {
    "practical_20": {
        "title": "Full Screening (20 Features)",
        "short": "Full (20)",
        "desc": "Best accuracy. Uses blood pressure, waist, weight history, and lifestyle.",
        "auc_label": "Held-Out Test ROC-AUC: 0.7659",
        "dir": ROOT / "results" / "models",
        "lr_file": "logreg_practical20.joblib",
        "cb_file": "catboost_practical20.cbm",
        "prep_file": "catboost_prep_practical20.joblib",
        "info_file": "model_info.json",
    },
    "no_device_15": {
        "title": "Home No-Device (15 Features)",
        "short": "No-Device (15)",
        "desc": "No blood pressure cuff or measuring tape needed.",
        "auc_label": "5-Fold CV ROC-AUC: 0.7655",
        "dir": ROOT / "results" / "fallback_models" / "no_device_15",
        "lr_file": "logreg.joblib",
        "cb_file": "catboost.cbm",
        "prep_file": "catboost_prep.joblib",
        "info_file": "model_info.json",
    },
    "custom_10": {
        "title": "Quick Survey (10 Features)",
        "short": "Quick (10)",
        "desc": "Short phone survey with no medical devices.",
        "auc_label": "5-Fold CV ROC-AUC: 0.7598",
        "dir": ROOT / "results" / "fallback_models" / "custom_10",
        "lr_file": "logreg.joblib",
        "cb_file": "catboost.cbm",
        "prep_file": "catboost_prep.joblib",
        "info_file": "model_info.json",
    },
    "ada_like_7": {
        "title": "Basic ADA-7 (7 Features)",
        "short": "ADA-7 (7)",
        "desc": "Minimal 7-question classic screening baseline.",
        "auc_label": "5-Fold CV ROC-AUC: 0.7419",
        "dir": ROOT / "results" / "fallback_models" / "ada_like_7",
        "lr_file": "logreg.joblib",
        "cb_file": "catboost.cbm",
        "prep_file": "catboost_prep.joblib",
        "info_file": "model_info.json",
    },
}

PRESETS = {
    "low": {
        "age": 28,
        "sex": 2,
        "height_cm": 166.0,
        "weight_kg": 60.0,
        "waist_cm": 74.0,
        "systolic_mean": 110.0,
        "highest_ever_weight_kg": 63.0,
        "weight_1year_ago_kg": 60.0,
        "reported_weight_change_10y_kg": 2.0,
        "family_diabetes": 2,
        "education": 5,
        "alcohol_frequency": 1,
        "drinks_per_drinking_day": 1,
        "smoking_status": 0,
        "cigarettes_per_smoking_day": 0,
        "sleep_workday_hours": 7.5,
        "sleep_problems_or_oversleep_frequency": 0,
        "self_rated_diet_quality": 2,
        "frozen_meals_pizza_30d": 1,
        "self_suspected_gum_disease": 2,
        "self_rated_teeth_and_gums": 2,
        "nightly_urination_count_5plus": 0,
        "urge_urinary_leakage": 2,
        "leisure_activity_min_week": 180,
    },
    "moderate": {
        "age": 48,
        "sex": 1,
        "height_cm": 175.0,
        "weight_kg": 86.0,
        "waist_cm": 99.0,
        "systolic_mean": 128.0,
        "highest_ever_weight_kg": 92.0,
        "weight_1year_ago_kg": 84.0,
        "reported_weight_change_10y_kg": 8.0,
        "family_diabetes": 2,
        "education": 4,
        "alcohol_frequency": 2,
        "drinks_per_drinking_day": 2,
        "smoking_status": 1,
        "cigarettes_per_smoking_day": 0,
        "sleep_workday_hours": 6.5,
        "sleep_problems_or_oversleep_frequency": 1,
        "self_rated_diet_quality": 3,
        "frozen_meals_pizza_30d": 3,
        "self_suspected_gum_disease": 2,
        "self_rated_teeth_and_gums": 3,
        "nightly_urination_count_5plus": 1,
        "urge_urinary_leakage": 2,
        "leisure_activity_min_week": 60,
    },
    "high": {
        "age": 63,
        "sex": 1,
        "height_cm": 173.0,
        "weight_kg": 102.0,
        "waist_cm": 115.0,
        "systolic_mean": 148.0,
        "highest_ever_weight_kg": 108.0,
        "weight_1year_ago_kg": 100.0,
        "reported_weight_change_10y_kg": 16.0,
        "family_diabetes": 1,
        "education": 2,
        "alcohol_frequency": 0,
        "drinks_per_drinking_day": 0,
        "smoking_status": 2,
        "cigarettes_per_smoking_day": 15,
        "sleep_workday_hours": 5.5,
        "sleep_problems_or_oversleep_frequency": 2,
        "self_rated_diet_quality": 4,
        "frozen_meals_pizza_30d": 6,
        "self_suspected_gum_disease": 1,
        "self_rated_teeth_and_gums": 4,
        "nightly_urination_count_5plus": 3,
        "urge_urinary_leakage": 1,
        "leisure_activity_min_week": 0,
    },
}

FRIENDLY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "bmi": "BMI",
    "height_cm": "Height",
    "weight_kg": "Current weight",
    "waist_cm": "Waist size",
    "waist_height_ratio": "Waist / height ratio",
    "systolic_mean": "Systolic BP",
    "highest_ever_weight_kg": "Highest ever weight",
    "weight_1year_ago_kg": "Weight 1 year ago",
    "weight_to_highest_ratio": "Current / highest weight",
    "reported_weight_change_10y_kg": "10-year weight change",
    "family_diabetes": "Family diabetes history",
    "education": "Education level",
    "alcohol_frequency": "Alcohol frequency",
    "drinks_per_drinking_day": "Drinks per occasion",
    "smoking_status": "Smoking status",
    "cigarettes_per_smoking_day": "Cigarettes per day",
    "sleep_workday_hours": "Workday sleep hours",
    "sleep_problems_or_oversleep_frequency": "Sleep problems",
    "self_rated_diet_quality": "Diet quality",
    "frozen_meals_pizza_30d": "Frozen meals (30d)",
    "self_suspected_gum_disease": "Gum disease history",
    "self_rated_teeth_and_gums": "Teeth & gums health",
    "nightly_urination_count_5plus": "Nightly urination",
    "urge_urinary_leakage": "Urinary leakage",
    "leisure_activity_min_week": "Weekly activity (min)",
}


@st.cache_resource
def load_tier_bundle(tier_key):
    meta = TIER_META[tier_key]
    base = meta["dir"]
    info = json.loads((base / meta["info_file"]).read_text(encoding="utf-8"))
    lr_model = joblib.load(base / meta["lr_file"])
    cb_prep = joblib.load(base / meta["prep_file"])
    cb_model = CatBoostClassifier()
    cb_model.load_model(str(base / meta["cb_file"]))
    thr = float(info.get("locked_threshold", info.get("locked_cv_threshold", 0.319)))
    return {
        "info": info,
        "lr": lr_model,
        "cb": cb_model,
        "cb_prep": cb_prep,
        "threshold": thr,
    }


def apply_preset(preset_key):
    st.session_state["saved_vals"] = dict(PRESETS[preset_key])
    for k, v in PRESETS[preset_key].items():
        st.session_state[f"inp_{k}"] = v


def get_val(k):
    return st.session_state.get(f"inp_{k}", st.session_state["saved_vals"][k])


# initialize defaults once and re-seed any unmounted widget keys when switching tiers
if "saved_vals" not in st.session_state:
    apply_preset("moderate")
else:
    for k, v in st.session_state["saved_vals"].items():
        if f"inp_{k}" not in st.session_state:
            st.session_state[f"inp_{k}"] = v

# hero banner
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">NHANES 2011-2018 &bull; Non-Invasive Screening &bull; 50/50 Blend (LogReg + CatBoost)</div>
        <div class="hero-title">Prediabetes &amp; Undiagnosed Diabetes Risk Screener</div>
        <p class="hero-sub">
            Estimate the probability of elevated HbA1c (&ge; 5.7%) using simple body measurements and health survey questions.
            Switch between 4 screening tiers depending on what measurements you have available.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# top bar: tier selector + demo presets
top_left, top_right = st.columns([2.2, 1.3], gap="medium")

with top_left:
    tier_keys = list(TIER_META.keys())
    selected_tier = st.radio(
        "Screening Mode",
        options=tier_keys,
        format_func=lambda k: TIER_META[k]["short"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.caption(f"{TIER_META[selected_tier]['title']}  |  {TIER_META[selected_tier]['desc']}  |  {TIER_META[selected_tier]['auc_label']}")

with top_right:
    p1, p2, p3 = st.columns(3)
    if p1.button("Low Risk", width="stretch"):
        apply_preset("low")
    if p2.button("Moderate", width="stretch"):
        apply_preset("moderate")
    if p3.button("High Risk", width="stretch"):
        apply_preset("high")

bundle = load_tier_bundle(selected_tier)
needed_cols = set(raw_input_cols(FEATURE_SETS[selected_tier]))

left_col, right_col = st.columns([1.25, 1.0], gap="large")

with left_col:
    # Card 1: Core demographics & body measurements
    st.markdown('<div class="card"><div class="section-label">1. Demographics &amp; Body Measurements</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    age = c1.slider("Age (years)", 20, 80, key="inp_age")
    sex_map = {1: "Male", 2: "Female"}
    sex = c2.selectbox("Sex", [1, 2], format_func=lambda x: sex_map[x], key="inp_sex")

    if "education" in needed_cols:
        edu_map = {
            1: "Less than 9th grade",
            2: "9-11th grade",
            3: "High school / GED",
            4: "Some college",
            5: "College graduate+",
        }
        education = c3.selectbox("Education", [1, 2, 3, 4, 5], format_func=lambda x: edu_map[x], key="inp_education")
    else:
        education = st.session_state["inp_education"]

    c4, c5, c6 = st.columns(3)
    height_cm = c4.number_input("Height (cm)", min_value=130.0, max_value=210.0, step=1.0, key="inp_height_cm")
    weight_kg = c5.number_input("Current weight (kg)", min_value=35.0, max_value=200.0, step=0.5, key="inp_weight_kg")
    bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
    c6.metric("Calculated BMI", f"{bmi:.1f}")

    # device measurements only when needed by selected tier
    if "waist_cm" in needed_cols or "waist_height_ratio" in needed_cols or "systolic_mean" in needed_cols:
        d1, d2, d3 = st.columns(3)
        if "waist_cm" in needed_cols or "waist_height_ratio" in needed_cols:
            waist_cm = d1.number_input("Waist (cm)", min_value=55.0, max_value=175.0, step=1.0, key="inp_waist_cm")
            waist_height_ratio = round(waist_cm / height_cm, 3)
            d2.metric("Waist / Height", f"{waist_height_ratio:.2f}")
        else:
            waist_cm = st.session_state["inp_waist_cm"]
            waist_height_ratio = round(waist_cm / height_cm, 3)

        if "systolic_mean" in needed_cols:
            systolic_mean = d3.number_input("Systolic BP (mmHg)", min_value=75.0, max_value=220.0, step=1.0, key="inp_systolic_mean")
        else:
            systolic_mean = st.session_state["inp_systolic_mean"]
    else:
        waist_cm = st.session_state["inp_waist_cm"]
        waist_height_ratio = round(waist_cm / height_cm, 3)
        systolic_mean = st.session_state["inp_systolic_mean"]
    st.markdown("</div>", unsafe_allow_html=True)

    # Card 2: Weight history (only if tier uses any weight history feature)
    if any(c in needed_cols for c in ["highest_ever_weight_kg", "weight_1year_ago_kg", "reported_weight_change_10y_kg"]):
        st.markdown('<div class="card"><div class="section-label">2. Weight History</div>', unsafe_allow_html=True)
        w1, w2, w3 = st.columns(3)
        if "highest_ever_weight_kg" in needed_cols:
            highest_ever_weight_kg = w1.number_input(
                "Highest ever weight (kg)", min_value=35.0, max_value=250.0, step=0.5, key="inp_highest_ever_weight_kg"
            )
        else:
            highest_ever_weight_kg = st.session_state["inp_highest_ever_weight_kg"]

        if "weight_1year_ago_kg" in needed_cols:
            weight_1year_ago_kg = w2.number_input(
                "Weight 1 year ago (kg)", min_value=35.0, max_value=220.0, step=0.5, key="inp_weight_1year_ago_kg"
            )
        else:
            weight_1year_ago_kg = st.session_state["inp_weight_1year_ago_kg"]

        if "reported_weight_change_10y_kg" in needed_cols:
            reported_weight_change_10y_kg = w3.slider(
                "10-yr weight change (kg)", -40.0, 50.0, step=1.0, key="inp_reported_weight_change_10y_kg"
            )
        else:
            reported_weight_change_10y_kg = st.session_state["inp_reported_weight_change_10y_kg"]
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        highest_ever_weight_kg = st.session_state["inp_highest_ever_weight_kg"]
        weight_1year_ago_kg = st.session_state["inp_weight_1year_ago_kg"]
        reported_weight_change_10y_kg = st.session_state["inp_reported_weight_change_10y_kg"]

    # Card 3: Family history, lifestyle, sleep & symptoms
    st.markdown('<div class="card"><div class="section-label">3. Family History, Lifestyle &amp; Health</div>', unsafe_allow_html=True)
    yes_no_map = {1: "Yes", 2: "No"}
    alc_map = {
        0: "Never",
        1: "Rarely (1-11/yr)",
        2: "Monthly (1-3/mo)",
        3: "Weekly (1-4/wk)",
        4: "Nearly daily (5+/wk)",
    }
    smoke_map = {0: "Never", 1: "Former", 2: "Current"}
    diet_map = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
    sleep_prob_map = {0: "Not at all", 1: "Several days", 2: "Half the days+", 3: "Nearly every day"}

    l1, l2 = st.columns(2)
    family_diabetes = l1.selectbox(
        "Close family history of diabetes?", [1, 2], format_func=lambda x: yes_no_map[x], key="inp_family_diabetes"
    )

    if "leisure_activity_min_week" in needed_cols:
        leisure_activity_min_week = l2.slider(
            "Weekly leisure activity (min)", 0, 600, step=15, key="inp_leisure_activity_min_week"
        )
    else:
        leisure_activity_min_week = st.session_state["inp_leisure_activity_min_week"]

    if "alcohol_frequency" in needed_cols:
        a1, a2 = st.columns(2)
        alcohol_frequency = a1.selectbox(
            "Alcohol frequency", [0, 1, 2, 3, 4], format_func=lambda x: alc_map[x], key="inp_alcohol_frequency"
        )
        if "drinks_per_drinking_day" in needed_cols:
            if alcohol_frequency == 0:
                drinks_per_drinking_day = 0.0
                a2.text_input("Drinks per drinking day", value="0 (non-drinker)", disabled=True)
            else:
                drinks_per_drinking_day = float(
                    a2.slider("Drinks per drinking day", 1, 15, key="inp_drinks_per_drinking_day")
                )
        else:
            drinks_per_drinking_day = float(st.session_state["inp_drinks_per_drinking_day"])
    else:
        alcohol_frequency = st.session_state["inp_alcohol_frequency"]
        drinks_per_drinking_day = float(st.session_state["inp_drinks_per_drinking_day"])

    if "smoking_status" in needed_cols or "cigarettes_per_smoking_day" in needed_cols:
        s1, s2 = st.columns(2)
        if "smoking_status" in needed_cols:
            smoking_status = s1.selectbox(
                "Smoking status", [0, 1, 2], format_func=lambda x: smoke_map[x], key="inp_smoking_status"
            )
        else:
            smoking_status = st.session_state["inp_smoking_status"]

        if "cigarettes_per_smoking_day" in needed_cols:
            cigs_val = s2.slider(
                "Cigarettes / day (0 if non-smoker)", 0, 40, key="inp_cigarettes_per_smoking_day"
            )
            cigarettes_per_smoking_day = np.nan if cigs_val == 0 else float(cigs_val)
        else:
            cigarettes_per_smoking_day = np.nan
    else:
        smoking_status = st.session_state["inp_smoking_status"]
        cigarettes_per_smoking_day = np.nan

    if "sleep_workday_hours" in needed_cols or "sleep_problems_or_oversleep_frequency" in needed_cols:
        sl1, sl2 = st.columns(2)
        if "sleep_workday_hours" in needed_cols:
            sleep_workday_hours = sl1.slider(
                "Workday sleep (hours)", 3.0, 12.0, step=0.5, key="inp_sleep_workday_hours"
            )
        else:
            sleep_workday_hours = st.session_state["inp_sleep_workday_hours"]

        if "sleep_problems_or_oversleep_frequency" in needed_cols:
            sleep_problems_or_oversleep_frequency = sl2.selectbox(
                "Trouble sleeping / oversleeping (2 wks)",
                [0, 1, 2, 3],
                format_func=lambda x: sleep_prob_map[x],
                key="inp_sleep_problems_or_oversleep_frequency",
            )
        else:
            sleep_problems_or_oversleep_frequency = st.session_state["inp_sleep_problems_or_oversleep_frequency"]
    else:
        sleep_workday_hours = st.session_state["inp_sleep_workday_hours"]
        sleep_problems_or_oversleep_frequency = st.session_state["inp_sleep_problems_or_oversleep_frequency"]

    if "self_rated_diet_quality" in needed_cols or "frozen_meals_pizza_30d" in needed_cols:
        dt1, dt2 = st.columns(2)
        if "self_rated_diet_quality" in needed_cols:
            self_rated_diet_quality = dt1.selectbox(
                "Self-rated diet quality", [1, 2, 3, 4, 5], format_func=lambda x: diet_map[x], key="inp_self_rated_diet_quality"
            )
        else:
            self_rated_diet_quality = st.session_state["inp_self_rated_diet_quality"]

        if "frozen_meals_pizza_30d" in needed_cols:
            frozen_meals_pizza_30d = dt2.slider(
                "Frozen meals / pizza (past 30 days)", 0, 30, key="inp_frozen_meals_pizza_30d"
            )
        else:
            frozen_meals_pizza_30d = st.session_state["inp_frozen_meals_pizza_30d"]
    else:
        self_rated_diet_quality = st.session_state["inp_self_rated_diet_quality"]
        frozen_meals_pizza_30d = st.session_state["inp_frozen_meals_pizza_30d"]

    if "self_suspected_gum_disease" in needed_cols:
        self_suspected_gum_disease = st.selectbox(
            "Think you might have gum disease?",
            [1, 2],
            format_func=lambda x: yes_no_map[x],
            key="inp_self_suspected_gum_disease",
        )
    else:
        self_suspected_gum_disease = st.session_state["inp_self_suspected_gum_disease"]

    if any(c in needed_cols for c in ["self_rated_teeth_and_gums", "nightly_urination_count_5plus", "urge_urinary_leakage"]):
        sy1, sy2, sy3 = st.columns(3)
        self_rated_teeth_and_gums = sy1.selectbox(
            "Teeth & gums health", [1, 2, 3, 4, 5], format_func=lambda x: diet_map[x], key="inp_self_rated_teeth_and_gums"
        )
        nightly_urination_count_5plus = sy2.slider(
            "Nightly urination (0-5+)", 0, 5, key="inp_nightly_urination_count_5plus"
        )
        urge_urinary_leakage = sy3.selectbox(
            "Urge urinary leakage?", [1, 2], format_func=lambda x: yes_no_map[x], key="inp_urge_urinary_leakage"
        )
    else:
        self_rated_teeth_and_gums = st.session_state["inp_self_rated_teeth_and_gums"]
        nightly_urination_count_5plus = st.session_state["inp_nightly_urination_count_5plus"]
        urge_urinary_leakage = st.session_state["inp_urge_urinary_leakage"]

    st.markdown("</div>", unsafe_allow_html=True)

# assemble single-row input dataframe matching exact raw feature list
row_values = {
    "age": float(age),
    "sex": float(sex),
    "education": float(education),
    "height_cm": float(height_cm),
    "weight_kg": float(weight_kg),
    "bmi": float(bmi),
    "waist_cm": float(waist_cm),
    "waist_height_ratio": float(waist_height_ratio),
    "systolic_mean": float(systolic_mean),
    "highest_ever_weight_kg": float(highest_ever_weight_kg),
    "weight_1year_ago_kg": float(weight_1year_ago_kg),
    "reported_weight_change_10y_kg": float(reported_weight_change_10y_kg),
    "family_diabetes": float(family_diabetes),
    "alcohol_frequency": float(alcohol_frequency),
    "drinks_per_drinking_day": float(drinks_per_drinking_day),
    "smoking_status": float(smoking_status),
    "cigarettes_per_smoking_day": cigarettes_per_smoking_day,
    "sleep_workday_hours": float(sleep_workday_hours),
    "sleep_problems_or_oversleep_frequency": float(sleep_problems_or_oversleep_frequency),
    "self_rated_diet_quality": float(self_rated_diet_quality),
    "frozen_meals_pizza_30d": float(frozen_meals_pizza_30d),
    "self_suspected_gum_disease": float(self_suspected_gum_disease),
    "self_rated_teeth_and_gums": float(self_rated_teeth_and_gums),
    "nightly_urination_count_5plus": float(nightly_urination_count_5plus),
    "urge_urinary_leakage": float(urge_urinary_leakage),
    "leisure_activity_min_week": float(leisure_activity_min_week),
}

raw_cols_ordered = raw_input_cols(FEATURE_SETS[selected_tier])
X_user = pd.DataFrame([{c: row_values[c] for c in raw_cols_ordered}])

# run 50/50 blend prediction
p_lr = float(bundle["lr"].predict_proba(X_user)[0, 1])
X_user_cb = bundle["cb_prep"].transform(X_user)
p_cb = float(bundle["cb"].predict_proba(X_user_cb)[0, 1])
p_blend = 0.5 * p_lr + 0.5 * p_cb
thr = bundle["threshold"]
is_high = p_blend >= thr

# compute per-person CatBoost TreeSHAP explanation
cat_cols = bundle["cb_prep"].named_steps["prep"].cat_cols
cb_pool = Pool(X_user_cb, cat_features=cat_cols)
shap_vals = bundle["cb"].get_feature_importance(cb_pool, type="ShapValues")[0, :-1]
cb_feat_names = list(X_user_cb.columns)
shap_df = pd.DataFrame({
    "feature": [FRIENDLY_NAMES.get(f, f) for f in cb_feat_names],
    "shap": shap_vals,
    "abs_shap": np.abs(shap_vals),
}).sort_values("abs_shap", ascending=False).head(6)

with right_col:
    card_cls = "result-card-high" if is_high else "result-card-low"
    pill_cls = "pill-high" if is_high else "pill-low"
    pill_txt = "ELEVATED RISK - HbA1c TEST RECOMMENDED" if is_high else "LOWER SCREENING RISK"
    bar_color = "#EA580C" if is_high else "#0D9488"
    pct_fill = min(max(p_blend * 100.0, 2.0), 100.0)
    thr_left = min(max(thr * 100.0, 2.0), 98.0)
    advice = (
        "Risk score is at or above the locked screening threshold. Consider scheduling a confirmatory HbA1c blood test."
        if is_high
        else "Risk score is below the locked screening threshold. Maintain routine preventive checkups."
    )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <span class="{pill_cls}">{pill_txt}</span>
            <div class="big-prob">{p_blend * 100:.1f}%</div>
            <div style="font-size:0.88rem; color:#475569;">
                Estimated probability of HbA1c &ge; 5.7% &nbsp;|&nbsp; Screening threshold: <b>{thr * 100:.1f}%</b>
            </div>
            <div class="risk-bar-wrap">
                <div class="risk-bar-fill" style="width:{pct_fill:.1f}%; background:{bar_color};"></div>
                <div class="thr-marker" style="left:{thr_left:.1f}%;" title="Locked threshold"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#64748B;">
                <span>0%</span>
                <span>Threshold ({thr * 100:.1f}%)</span>
                <span>100%</span>
            </div>
            <p style="font-size:0.9rem; color:#1E293B; margin:0.85rem 0 0 0;">{advice}</p>
            <div class="mini-grid">
                <div class="mini-stat">
                    <div class="mini-stat-label">LogReg (50%)</div>
                    <div class="mini-stat-val">{p_lr * 100:.1f}%</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">CatBoost (50%)</div>
                    <div class="mini-stat-val">{p_cb * 100:.1f}%</div>
                </div>
                <div class="mini-stat">
                    <div class="mini-stat-label">Final Blend</div>
                    <div class="mini-stat-val">{p_blend * 100:.1f}%</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # SHAP explanation card
    st.markdown('<div class="card"><div class="section-label">Top Personal Risk Drivers (CatBoost TreeSHAP)</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    plot_df = shap_df.iloc[::-1]
    bar_colors = ["#EA580C" if v > 0 else "#0D9488" for v in plot_df["shap"]]
    ax.barh(plot_df["feature"], plot_df["shap"], color=bar_colors, height=0.6)
    ax.axvline(0, color="#64748B", linewidth=1)
    ax.set_xlabel("Log-odds contribution  (teal = lowers risk, orange = raises risk)", fontsize=8.5, color="#475569")
    ax.tick_params(axis="both", labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown(
        """
        <div style="font-size:0.79rem; color:#475569; margin-top:0.45rem; line-height:1.45;">
            <b>Note on SHAP directions (correlation &ne; causation):</b> Survey features such as alcohol frequency
            or frozen meals reflect statistical patterns and confounding in NHANES (e.g., sick-quitter / healthy-user bias),
            not medical advice. Increasing alcohol or processed food does not protect against diabetes; future clinical
            versions can exclude confounded survey items or apply monotonic constraints.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="disclaimer">
            <b>Medical Disclaimer:</b> This application is an educational screening prototype trained on NHANES 2011-2018 adults.
            It is not a clinical diagnosis and does not replace a laboratory HbA1c test or medical advice.
        </div>
        """,
        unsafe_allow_html=True,
    )
