import os
import base64
import heapq
import io
import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# ==============================================================================
# PAGE CONFIG & MUNICIPAL CONTROL TOWER THEME (CRISP WHITE & GOLD)
# ==============================================================================
st.set_page_config(
    page_title="Malkajgiri Municipal Corporation | Smart Circular Recovery & HazMat Control Tower",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Crisp White & Warm Gold Municipal Theme */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        background-image:
            radial-gradient(rgba(217, 119, 6, 0.14) 1.5px, transparent 1.5px),
            radial-gradient(rgba(245, 158, 11, 0.12) 1.2px, #FFFFFF 1.2px);
        background-size: 36px 36px;
        background-position: 0 0, 18px 18px;
        color: #0F172A !important;
    }
    [data-testid="stHeader"] {
        background-image: none !important;
        background-color: rgba(255, 253, 247, 0.95) !important;
        border-bottom: 1px solid #FDE68A !important;
    }
    p, span, label, div, li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: #1E293B !important;
    }
    h1, h2, h3, h4 {
        color: #0F172A !important;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: #78350F !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
        color: #B45309 !important;
        font-weight: 800 !important;
    }
    /* Metric Delta Pills */
    [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div {
        background-color: #FFFBEB !important;
        color: #92400E !important;
        border: 1px solid #F59E0B !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
    }
    [data-testid="stMetricDelta"] svg {
        fill: #B45309 !important;
    }
    /* Buttons (White & Gold) */
    .stButton > button, button[kind="secondary"], button[kind="primary"] {
        background-color: #FFFBEB !important;
        color: #78350F !important;
        border: 1.5px solid #D97706 !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        box-shadow: 0 3px 10px rgba(217, 119, 6, 0.12) !important;
    }
    .stButton > button p, button[kind="primary"] p, button[kind="secondary"] p {
        color: #78350F !important;
    }
    .stButton > button:hover {
        background-color: #F59E0B !important;
        border-color: #92400E !important;
        color: #FFFFFF !important;
    }
    .stButton > button:hover p {
        color: #FFFFFF !important;
    }
    /* Selectbox, Dropdown Popover Menu & Time/Text Inputs */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    input {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #FCD34D !important;
    }
    [data-baseweb="select"] svg {
        fill: #B45309 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    ul[role="listbox"],
    ul[role="listbox"] li {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    ul[role="listbox"] li:hover,
    ul[role="listbox"] li[aria-selected="true"] {
        background-color: #FEF3C7 !important;
        color: #78350F !important;
    }
    button[data-baseweb="tab"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #B45309 !important;
        font-weight: 800 !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFDF7 !important;
        border-right: 1.5px solid #FDE68A !important;
    }

    /* Clean White & Gold Welcome Portal */
    .welcome-portal {
        background: linear-gradient(180deg, #FFFFFF 0%, #FFFBEB 100%);
        border: 2px solid #D97706;
        border-radius: 22px;
        padding: 42px 32px 34px 32px;
        margin: 16px auto 18px auto;
        max-width: 980px;
        text-align: center;
        box-shadow: 0 18px 42px rgba(180, 83, 9, 0.10);
    }
    .welcome-kicker {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        background: #FEF3C7;
        border: 1px solid #F59E0B;
        color: #92400E !important;
        margin-bottom: 14px;
    }
    .welcome-headline {
        font-size: 2.75rem;
        font-weight: 900;
        letter-spacing: 0.4px;
        color: #0F172A !important;
        margin: 0 0 10px 0;
        line-height: 1.15;
    }
    .welcome-emerald {
        color: #B45309 !important;
    }
    .welcome-gold {
        color: #D97706 !important;
    }
    .welcome-sub {
        font-size: 1.04rem;
        color: #475569 !important;
        max-width: 780px;
        margin: 0 auto 22px auto;
        line-height: 1.55;
    }
    .welcome-pills {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 8px;
    }
    .welcome-pill {
        background: #FFFFFF;
        border: 1px solid #FCD34D;
        border-radius: 10px;
        padding: 8px 14px;
        font-size: 0.84rem;
        color: #1E293B !important;
    }

    /* Active Municipal Control Tower Cards */
    .hero-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #FFFBEB 75%, #FEF3C7 100%);
        border: 1.5px solid #F59E0B;
        border-left: 6px solid #D97706;
        border-radius: 14px;
        padding: 15px 22px;
        margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(180, 83, 9, 0.08);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A !important;
        letter-spacing: 0.3px;
        margin: 0;
    }
    .hero-sub {
        color: #475569 !important;
        font-size: 0.90rem;
        margin-top: 4px;
    }
    .eta-card {
        background: linear-gradient(135deg, #FFFBEB 0%, #FFFFFF 100%);
        border: 1.5px solid #F59E0B;
        border-left: 5px solid #D97706;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .emergency-card {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFFBEB 100%);
        border: 1.5px solid #DC2626;
        border-left: 6px solid #D97706;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(220, 38, 38, 0.12);
    }
    .cockpit-card {
        background: #FFFDF7;
        border: 1px solid #FCD34D;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 4px 12px rgba(180, 83, 9, 0.05);
    }
    .hud-box {
        background: linear-gradient(180deg, #FFFBEB 0%, #FFFFFF 100%);
        border: 1.5px solid #F59E0B;
        border-left: 5px solid #B45309;
        border-radius: 12px;
        padding: 14px 18px;
    }
    .badge-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        background: #FEF3C7;
        color: #92400E !important;
        border: 1px solid #F59E0B;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .author-footer {
        margin-top: 28px;
        padding: 14px 20px;
        background: #FFFDF7;
        border-top: 2px solid #D97706;
        border-radius: 10px;
        text-align: center;
        color: #475569 !important;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. SYNTHETIC SANITATION, CIRCULAR RECOVERY & HAZMAT TELEMETRY (100K RECORDS)
# ==============================================================================
@st.cache_data(show_spinner=False)
def generate_municipal_telemetry(n_rows: int = 100000, seed: int = 108) -> pd.DataFrame:
    """
    Generates 100,000 hybrid smart-bin & corridor telemetry records across
    Malkajgiri Municipal Corporation's 5 core zones + recovery hubs.
    """
    rng = np.random.default_rng(seed)
    zone_type = rng.choice(
        ["Market Zone", "Industry Zone", "IT Zone", "Tech Zone", "Hospital Area"],
        size=n_rows,
        p=[0.24, 0.22, 0.20, 0.17, 0.17],
    )
    weather = rng.choice(["Clear", "Summer Heatwave", "Monsoon Rain", "Heavy Storm"], size=n_rows, p=[0.44, 0.26, 0.18, 0.12])
    shift_window = rng.choice(["Morning Shift", "Afternoon Peak", "Night Dispatch"], size=n_rows, p=[0.40, 0.38, 0.22])

    fill_pct = np.clip(rng.beta(2.4, 2.0, size=n_rows) * 100.0, 5.0, 99.5)
    fill_rate_pct_hr = np.where(
        zone_type == "Market Zone",
        rng.uniform(6.5, 16.0, n_rows),
        np.where(
            zone_type == "Hospital Area",
            rng.uniform(5.0, 12.5, n_rows),
            np.where(zone_type == "Industry Zone", rng.uniform(4.5, 11.5, n_rows), rng.uniform(3.0, 9.0, n_rows)),
        ),
    )

    organic_share = np.where(
        zone_type == "Market Zone",
        rng.uniform(0.58, 0.88, n_rows),
        np.where(zone_type == "Hospital Area", rng.uniform(0.28, 0.50, n_rows), rng.uniform(0.10, 0.35, n_rows)),
    )
    ewaste_share = np.where(
        zone_type == "IT Zone",
        rng.uniform(0.32, 0.65, n_rows),
        np.where(zone_type == "Tech Zone", rng.uniform(0.22, 0.48, n_rows), rng.uniform(0.02, 0.14, n_rows)),
    )
    toxic_bio_index = np.where(
        zone_type == "Industry Zone",
        rng.uniform(0.35, 0.92, n_rows),
        np.where(zone_type == "Hospital Area", rng.uniform(0.30, 0.85, n_rows), rng.uniform(0.02, 0.24, n_rows)),
    )

    ambient_temp_c = np.where(
        weather == "Summer Heatwave",
        rng.normal(41.5, 2.2, n_rows),
        np.where(weather == "Clear", rng.normal(33.0, 3.0, n_rows), rng.normal(26.5, 2.5, n_rows)),
    )
    methane_voc_ppm = np.clip(
        18.0 + 185.0 * organic_share * (ambient_temp_c / 35.0) + 1.1 * fill_pct + rng.normal(0, 14, n_rows),
        10.0,
        450.0,
    )
    contamination_ratio = np.clip(
        rng.beta(1.8, 5.0, n_rows) + np.where(zone_type == "Market Zone", 0.12, 0.04),
        0.01,
        0.85,
    )

    z_eff = np.select(
        [zone_type == "Market Zone", zone_type == "Industry Zone", zone_type == "Hospital Area", zone_type == "IT Zone"],
        [0.65, 0.70, 0.60, 0.20],
        default=0.10,
    )
    w_eff = np.select(
        [weather == "Heavy Storm", weather == "Summer Heatwave", weather == "Monsoon Rain"],
        [0.95, 0.85, 0.45],
        default=-0.30,
    )
    s_eff = np.select([shift_window == "Afternoon Peak", shift_window == "Night Dispatch"], [0.35, 0.20], default=-0.15)

    logit = (
        -3.10
        + 0.032 * (fill_pct - 55.0)
        + 0.11 * (fill_rate_pct_hr - 7.0)
        + 0.0085 * (methane_voc_ppm - 110.0)
        + 1.95 * toxic_bio_index
        + 1.65 * contamination_ratio
        + z_eff
        + w_eff
        + s_eff
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    critical_dispatch = rng.binomial(1, prob)

    return pd.DataFrame({
        "zone_type": zone_type,
        "weather": weather,
        "shift_window": shift_window,
        "fill_pct": np.round(fill_pct, 1),
        "fill_rate_pct_hr": np.round(fill_rate_pct_hr, 2),
        "organic_share": np.round(organic_share, 3),
        "ewaste_share": np.round(ewaste_share, 3),
        "toxic_bio_index": np.round(toxic_bio_index, 3),
        "methane_voc_ppm": np.round(methane_voc_ppm, 1),
        "contamination_ratio": np.round(contamination_ratio, 3),
        "critical_dispatch": critical_dispatch,
    })


@st.cache_resource(show_spinner=False)
def train_municipal_ml_suite():
    """Trains unified multi-zone ML hazard & critical-dispatch models across 100k records."""
    df = generate_municipal_telemetry(n_rows=100000, seed=108)
    cat_cols = ["zone_type", "weather", "shift_window"]
    num_cols = [
        "fill_pct",
        "fill_rate_pct_hr",
        "organic_share",
        "ewaste_share",
        "toxic_bio_index",
        "methane_voc_ppm",
        "contamination_ratio",
    ]

    X = df[cat_cols + num_cols]
    y = df["critical_dispatch"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=108, stratify=y)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Random Forest (120 Trees)": RandomForestClassifier(n_estimators=120, max_depth=10, random_state=108, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=108),
        "Logistic Regression (XAI)": LogisticRegression(max_iter=500, random_state=108),
        "Decision Tree (CART)": DecisionTreeClassifier(max_depth=7, random_state=108),
        "Support Vector Machine (Calibrated Linear)": CalibratedClassifierCV(LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=108), cv=3),
    }

    trained = {}
    metrics_rows = []

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        trained[name] = pipe
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "Recall (Hazard)": round(recall_score(y_test, preds), 4),
            "F1-Score": round(f1_score(y_test, preds), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        })

    return df, trained, pd.DataFrame(metrics_rows), num_cols, cat_cols


def explain_bin_xai(pipe: Pipeline, row_df: pd.DataFrame):
    """Computes exact log-odds feature contributions for hybrid bin dispatch risk."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    x_trans = prep.transform(row_df)
    if hasattr(x_trans, "toarray"):
        x_trans = x_trans.toarray()
    x_vec = x_trans[0]
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    feature_names = prep.get_feature_names_out()

    contribs = []
    for fname, val, w in zip(feature_names, x_vec, coefs):
        clean_name = fname.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        contrib = float(val * w)
        if abs(contrib) > 0.01:
            contribs.append({"Feature": clean_name, "LogOdds_Impact": round(contrib, 3)})

    contrib_df = pd.DataFrame(contribs).sort_values("LogOdds_Impact", key=abs, ascending=False)
    prob = float(pipe.predict_proba(row_df)[0, 1])
    return prob, intercept, contrib_df


# ==============================================================================
# 2. MEDCHAL–MALKAJGIRI DISTRICT SPATIAL GRAPH (36 KM x 28 KM = 1,008 SQ KM)
# ==============================================================================
MALKAJGIRI_NODES = {
    # 1. MARKET ZONE (Malkajgiri Revenue Division HQ & Alwal)
    "MKG": {
        "name": "Malkajgiri Central Market Hub",
        "mandal": "Malkajgiri",
        "zone": "Market Zone",
        "x": 16.5, "y": 8.6,
        "signal_s": 32,
        "bin_capacity_t": 14.0,
        "fill_pct": 84.0,
        "fill_rate": 13.5,
        "organic": 0.78, "ewaste": 0.05, "toxic_bio": 0.08,
        "contamination": 0.24,
        "desc": "Primary wholesale produce & retail market cluster; high wet-organic load & rapid odor buildup.",
    },
    "ALW": {
        "name": "Alwal Cantonment & Bazaar Cluster",
        "mandal": "Alwal",
        "zone": "Market Zone",
        "x": 14.2, "y": 13.4,
        "signal_s": 24,
        "bin_capacity_t": 11.0,
        "fill_pct": 76.0,
        "fill_rate": 11.0,
        "organic": 0.72, "ewaste": 0.08, "toxic_bio": 0.07,
        "contamination": 0.19,
        "desc": "NH-44 / rail-adjacent residential & food market hybrid bins.",
    },

    # 2. INDUSTRY ZONE (Balanagar, Qutballapur, Dundigal, Medchal)
    "BAL": {
        "name": "Balanagar Industrial Estate (IDA)",
        "mandal": "Balanagar",
        "zone": "Industry Zone",
        "x": 10.6, "y": 9.8,
        "signal_s": 36,
        "bin_capacity_t": 22.0,
        "fill_pct": 81.0,
        "fill_rate": 9.8,
        "organic": 0.14, "ewaste": 0.18, "toxic_bio": 0.76,
        "contamination": 0.28,
        "desc": "Heavy chemical, solvent & engineering estate; high toxic/hazardous containment priority.",
    },
    "QTB": {
        "name": "Qutballapur Manufacturing & Jeedimetla Belt",
        "mandal": "Qutballapur",
        "zone": "Industry Zone",
        "x": 11.2, "y": 14.2,
        "signal_s": 30,
        "bin_capacity_t": 20.0,
        "fill_pct": 74.0,
        "fill_rate": 8.9,
        "organic": 0.16, "ewaste": 0.15, "toxic_bio": 0.68,
        "contamination": 0.22,
        "desc": "Industrial packaging, polymers & chemical drums requiring certified HazMat transfer.",
    },
    "DND": {
        "name": "Dundigal–Gandimaisamma Aero-Industrial Park",
        "mandal": "Dundigal Gandimaisamma",
        "zone": "Industry Zone",
        "x": 8.4, "y": 20.5,
        "signal_s": 18,
        "bin_capacity_t": 16.0,
        "fill_pct": 62.0,
        "fill_rate": 6.8,
        "organic": 0.18, "ewaste": 0.22, "toxic_bio": 0.48,
        "contamination": 0.14,
        "desc": "North-western industrial logistics & precision fabrication corridor.",
    },
    "MED": {
        "name": "Medchal District HQ & NH-44 Freight Hub",
        "mandal": "Medchal",
        "zone": "Industry Zone",
        "x": 13.6, "y": 23.8,
        "signal_s": 22,
        "bin_capacity_t": 18.0,
        "fill_pct": 69.0,
        "fill_rate": 7.5,
        "organic": 0.25, "ewaste": 0.14, "toxic_bio": 0.52,
        "contamination": 0.18,
        "desc": "District headquarters & northern highway industrial interchange.",
    },

    # 3. IT ZONE (Kukatpally & Bachupally)
    "KKP": {
        "name": "Kukatpally IT & Cyber-Hardware Hub",
        "mandal": "Kukatpally",
        "zone": "IT Zone",
        "x": 7.6, "y": 10.6,
        "signal_s": 38,
        "bin_capacity_t": 15.0,
        "fill_pct": 79.0,
        "fill_rate": 10.2,
        "organic": 0.22, "ewaste": 0.54, "toxic_bio": 0.12,
        "contamination": 0.16,
        "desc": "High-density IT campuses & commercial towers; lithium batteries, servers & e-waste bins.",
    },
    "BCH": {
        "name": "Bachupally Tech-Campus & E-Waste Cluster",
        "mandal": "Bachupally",
        "zone": "IT Zone",
        "x": 5.6, "y": 15.4,
        "signal_s": 24,
        "bin_capacity_t": 13.0,
        "fill_pct": 71.0,
        "fill_rate": 8.4,
        "organic": 0.24, "ewaste": 0.49, "toxic_bio": 0.10,
        "contamination": 0.13,
        "desc": "Western IT corridor & institutional campuses with segregated e-waste drop points.",
    },

    # 4. TECH ZONE (Kapra & Shamirpet)
    "KPR": {
        "name": "Kapra ECIL Electronics & R&D Tech Zone",
        "mandal": "Kapra",
        "zone": "Tech Zone",
        "x": 19.6, "y": 11.8,
        "signal_s": 26,
        "bin_capacity_t": 14.5,
        "fill_pct": 73.0,
        "fill_rate": 8.6,
        "organic": 0.26, "ewaste": 0.42, "toxic_bio": 0.18,
        "contamination": 0.15,
        "desc": "Electronics manufacturing, R&D labs & high-calorific dry recyclable stream.",
    },
    "SHM": {
        "name": "Shamirpet Genome Valley & Biotech Tech Zone",
        "mandal": "Shamirpet",
        "zone": "Tech Zone",
        "x": 20.4, "y": 20.6,
        "signal_s": 16,
        "bin_capacity_t": 15.0,
        "fill_pct": 64.0,
        "fill_rate": 6.5,
        "organic": 0.28, "ewaste": 0.34, "toxic_bio": 0.26,
        "contamination": 0.12,
        "desc": "Biotech R&D campuses & northern orbital bypass corridor.",
    },

    # 5. HOSPITAL AREA (Uppal & Medipally)
    "UPL": {
        "name": "Uppal Multi-Specialty Medical & Transit Hub",
        "mandal": "Uppal",
        "zone": "Hospital Area",
        "x": 17.8, "y": 4.4,
        "signal_s": 35,
        "bin_capacity_t": 12.5,
        "fill_pct": 82.0,
        "fill_rate": 11.4,
        "organic": 0.36, "ewaste": 0.08, "toxic_bio": 0.74,
        "contamination": 0.21,
        "desc": "Major hospital cluster; strict biomedical/pharma segregation & rapid odor/bio-containment.",
    },
    "MDP": {
        "name": "Medipally Clinical & Pharma Care Belt",
        "mandal": "Medipally",
        "zone": "Hospital Area",
        "x": 20.8, "y": 6.2,
        "signal_s": 26,
        "bin_capacity_t": 11.5,
        "fill_pct": 75.0,
        "fill_rate": 9.5,
        "organic": 0.38, "ewaste": 0.09, "toxic_bio": 0.66,
        "contamination": 0.17,
        "desc": "Eastern healthcare & diagnostic corridor along the Uppal–Ghatkesar highway.",
    },

    # 6. CIRCULAR RECOVERY & TREATMENT HUBS (Ghatkesar & Keesara)
    "GHK": {
        "name": "Ghatkesar Bio-WtE & Biogas Power Plant",
        "mandal": "Ghatkesar",
        "zone": "Recovery Hub (Bio-WtE)",
        "x": 28.4, "y": 8.4,
        "signal_s": 14,
        "bin_capacity_t": 60.0,
        "fill_pct": 38.0,
        "fill_rate": 2.0,
        "organic": 0.85, "ewaste": 0.02, "toxic_bio": 0.05,
        "contamination": 0.05,
        "desc": "Centralized Anaerobic Digestion & Waste-to-Energy power generation plant.",
    },
    "KSR": {
        "name": "Keesara E-Waste MRF & HazMat Containment Facility",
        "mandal": "Keesara",
        "zone": "Recovery Hub (E-Waste & HazMat)",
        "x": 26.8, "y": 14.8,
        "signal_s": 15,
        "bin_capacity_t": 55.0,
        "fill_pct": 42.0,
        "fill_rate": 2.2,
        "organic": 0.08, "ewaste": 0.65, "toxic_bio": 0.55,
        "contamination": 0.06,
        "desc": "Material Recovery Facility (MRF) for e-waste dismantling & sealed toxic/bio-hazard neutralization.",
    },
}

ZONE_COLORS = {
    "Market Zone": "#F59E0B",
    "Industry Zone": "#EF4444",
    "IT Zone": "#0284C7",
    "Tech Zone": "#9333EA",
    "Hospital Area": "#DB2777",
    "Recovery Hub (Bio-WtE)": "#059669",
    "Recovery Hub (E-Waste & HazMat)": "#0D9488",
}

MALKAJGIRI_EDGES = [
    # NH-44 (NH-7) North-South Spine
    ("MED", "DND", "NH-44 North Medchal–Dundigal Expressway", "National Highway", 12.0, 70, 2400, 0.26),
    ("MED", "ALW", "NH-44 Central Medchal–Alwal Corridor", "National Highway", 11.5, 65, 2200, 0.34),
    ("DND", "QTB", "Dundigal–Qutballapur Industrial Link", "Industrial Arterial", 10.5, 60, 1900, 0.36),
    ("QTB", "ALW", "Qutballapur–Alwal Cross Arterial", "Industrial Arterial", 9.5, 50, 1650, 0.44),
    ("QTB", "BAL", "Jeedimetla–Balanagar IDA Spine", "Industrial Arterial", 10.0, 55, 1800, 0.54),
    ("ALW", "BAL", "Alwal–Balanagar Rail-Overbridge Road", "Urban Arterial", 8.5, 45, 1450, 0.58),

    # NH-65 (NH-9) & Western IT-Industry Arc
    ("BCH", "DND", "Bachupally–Dundigal ORR Link", "Outer Ring Arterial", 12.0, 70, 2300, 0.24),
    ("BCH", "KKP", "Bachupally–Kukatpally IT Expressway", "Urban Arterial", 10.0, 55, 1850, 0.48),
    ("KKP", "QTB", "Kukatpally–Qutballapur Tech-Industry Link", "Urban Arterial", 9.0, 50, 1600, 0.52),
    ("KKP", "BAL", "NH-65 Kukatpally–Balanagar Highway", "National Highway", 11.0, 60, 2100, 0.62),

    # Central Malkajgiri Market & Kapra Connectors
    ("BAL", "MKG", "Balanagar–Malkajgiri Rail Corridor Road", "Market Collector", 7.4, 40, 1250, 0.66),
    ("ALW", "MKG", "Alwal–Malkajgiri Cantonment Road", "Market Collector", 7.2, 40, 1200, 0.60),
    ("ALW", "KPR", "Alwal–Kapra Tech Link", "Urban Arterial", 8.8, 48, 1500, 0.42),
    ("MKG", "KPR", "Malkajgiri–Kapra ECIL Road", "Market Collector", 7.6, 42, 1300, 0.56),

    # Southern Hospital Belt & Eastern Highway to Ghatkesar
    ("MKG", "UPL", "Malkajgiri–Uppal Medical Corridor", "Urban Arterial", 8.6, 45, 1500, 0.62),
    ("UPL", "MDP", "Uppal–Medipally Hospital Highway", "National Highway", 11.0, 60, 2100, 0.54),
    ("KPR", "MDP", "Kapra–Medipally Bypass", "Urban Arterial", 8.8, 50, 1550, 0.44),
    ("MDP", "GHK", "NH-163 Medipally–Ghatkesar WtE Highway", "National Highway", 11.5, 65, 2200, 0.34),

    # Northern & Eastern Orbital Recovery Bypass (Medchal -> Shamirpet -> Keesara -> Ghatkesar)
    ("MED", "SHM", "Medchal–Shamirpet Biotech Orbital", "Outer Ring Arterial", 11.5, 65, 2100, 0.22),
    ("SHM", "KPR", "Shamirpet–Kapra R&D Link", "Urban Arterial", 9.2, 52, 1600, 0.32),
    ("SHM", "KSR", "Shamirpet–Keesara MRF Bypass", "Outer Ring Arterial", 11.0, 65, 2000, 0.24),
    ("KPR", "KSR", "Kapra–Keesara Recovery Corridor", "Urban Arterial", 9.5, 55, 1650, 0.35),
    ("KSR", "GHK", "Keesara–Ghatkesar Circular Hub Link", "Outer Ring Arterial", 11.0, 65, 2050, 0.26),
]

FLEET_PROFILES = {
    "Bio-Waste-to-Energy Compactor (Heavy)": {
        "icon": "🚛",
        "min_width_m": 8.0,
        "w_time": 1.4,
        "w_hazard": 2.4,
        "w_plume": 10.0,
        "speed_mult": 0.90,
        "signal_mult": 1.10,
        "color": "#059669",
        "target_hub": "GHK",
        "desc": "Hauls high-organic Market & general municipal feedstock to Ghatkesar Bio-WtE Plant for biogas & power generation.",
    },
    "E-Waste & Tech Recycling Van": {
        "icon": "🚐",
        "min_width_m": 6.0,
        "w_time": 1.5,
        "w_hazard": 2.1,
        "w_plume": 10.0,
        "speed_mult": 1.0,
        "signal_mult": 0.95,
        "color": "#0284C7",
        "target_hub": "KSR",
        "desc": "Collects high-value PCBs, batteries & IT hardware from Kukatpally, Bachupally & Kapra for Keesara MRF recycling.",
    },
    "Bio-Hazard & Odor Response Unit": {
        "icon": "☣️",
        "min_width_m": 5.5,
        "w_time": 2.6,
        "w_hazard": 3.2,
        "w_plume": 6.0,
        "speed_mult": 1.15,
        "signal_mult": 0.50,
        "color": "#DB2777",
        "target_hub": "KSR",
        "desc": "Rapid-response sealed containment unit neutralizing hospital biomedical risks & high-methane market odor hotspots.",
    },
    "Industrial Toxic & HazMat Containment Rig": {
        "icon": "🚒",
        "min_width_m": 8.5,
        "w_time": 2.8,
        "w_hazard": 3.5,
        "w_plume": 1.5,
        "speed_mult": 1.10,
        "signal_mult": 0.35,
        "color": "#DC2626",
        "target_hub": "KSR",
        "desc": "Heavy HazMat rig authorized for Balanagar/Medchal toxic containment & Bhopal-style chemical leak perimeter control.",
    },
}


@st.cache_data(show_spinner=False)
def load_district_map_base64(path: str = "input_file_4.png"):
    """Loads the Medchal-Malkajgiri map PNG and encodes it for Plotly background overlay."""
    candidates = [path, "Screenshot 2026-12-12 105513.png", "input_file_3.png"]
    for p in candidates:
        try:
            img = Image.open(p).convert("RGBA")
            w, h = img.size
            cropped = img.crop((int(w * 0.03), int(h * 0.02), int(w * 0.97), int(h * 0.96)))
            buf = io.BytesIO()
            cropped.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{b64}"
        except Exception:
            continue
    return None


def compute_node_predictions(
    ml_pipe: Pipeline,
    weather: str,
    shift_window: str,
    market_surge: bool,
    summer_heat_spike: bool,
    emergency_active: bool,
    leak_origin_id: str,
    wind_dir: str,
    sim_tick: int = 0,
):
    """
    Computes live hybrid-bin telemetry and advanced predictions per node:
    - Time to Overflow (hours)
    - Methane & Odor Rising Risk (%)
    - Recoverable Energy Yield (kWh)
    - Sorting Contamination & Compliance Penalty (₹)
    - Bhopal-style Toxic Plume Exposure (0..1)
    """
    wind_vectors = {
        "South-East (Toward Alwal & Malkajgiri)": (0.78, -0.62),
        "South (Toward Kukatpally & Balanagar)": (0.0, -1.0),
        "East (Toward Shamirpet & Kapra)": (1.0, 0.0),
        "North-East (Toward Medchal & Shamirpet)": (0.70, 0.70),
    }
    wx, wy = wind_vectors.get(wind_dir, (0.78, -0.62))
    leak_node = MALKAJGIRI_NODES.get(leak_origin_id, MALKAJGIRI_NODES["BAL"])

    rows_ml = []
    node_ids = list(MALKAJGIRI_NODES.keys())
    enriched = {}

    for nid in node_ids:
        nd = MALKAJGIRI_NODES[nid]
        ztype = nd["zone"] if nd["zone"] in ("Market Zone", "Industry Zone", "IT Zone", "Tech Zone", "Hospital Area") else "Tech Zone"

        tick_fill_delta = (sim_tick * 2.4) % 18.0
        eff_fill = min(99.0, nd["fill_pct"] + tick_fill_delta + (9.0 if (market_surge and nd["zone"] == "Market Zone") else 0.0))
        eff_rate = nd["fill_rate"] * (1.35 if (market_surge and nd["zone"] == "Market Zone") else 1.0)

        remaining_pct = max(0.0, 100.0 - eff_fill)
        time_to_overflow_hr = round(remaining_pct / max(1.0, eff_rate), 2)

        base_temp = 42.0 if (weather == "Summer Heatwave" or summer_heat_spike) else (33.5 if weather == "Clear" else 26.5)
        methane_ppm = round(
            18.0 + 190.0 * nd["organic"] * (base_temp / 35.0) + 1.15 * eff_fill + (35.0 if summer_heat_spike else 0.0),
            1,
        )
        odor_risk_pct = round(min(99.0, (methane_ppm / 310.0) * 100.0), 1)

        plume_exposure = 0.0
        if emergency_active:
            dx = nd["x"] - leak_node["x"]
            dy = nd["y"] - leak_node["y"]
            dist = math.hypot(dx, dy)
            if dist < 0.1:
                plume_exposure = 1.0
            else:
                align = (dx * wx + dy * wy) / dist
                downwind_reach = 13.5 if align > 0.35 else 5.2
                if dist <= downwind_reach:
                    plume_exposure = round(max(0.15, 1.0 - (dist / downwind_reach) * 0.78), 2)

        eff_toxic_bio = min(0.99, nd["toxic_bio"] + 0.55 * plume_exposure)
        eff_contam = min(0.90, nd["contamination"] + (0.08 if market_surge else 0.0))

        current_tons = round(nd["bin_capacity_t"] * (eff_fill / 100.0), 2)
        dry_rdf_share = max(0.0, 1.0 - nd["organic"] - nd["ewaste"] - 0.10)
        energy_yield_kwh = round(current_tons * (nd["organic"] * 480.0 + dry_rdf_share * 360.0) * (1.0 - 0.35 * eff_contam), 0)
        ewaste_kg = round(current_tons * nd["ewaste"] * 1000.0, 0)
        sorting_penalty_inr = int(round(current_tons * eff_contam * 1850.0 + (2500.0 if eff_toxic_bio > 0.65 else 0.0)))

        rows_ml.append({
            "zone_type": ztype,
            "weather": weather,
            "shift_window": shift_window,
            "fill_pct": eff_fill,
            "fill_rate_pct_hr": eff_rate,
            "organic_share": nd["organic"],
            "ewaste_share": nd["ewaste"],
            "toxic_bio_index": eff_toxic_bio,
            "methane_voc_ppm": methane_ppm,
            "contamination_ratio": eff_contam,
        })
        enriched[nid] = {
            **nd,
            "id": nid,
            "eff_fill": round(eff_fill, 1),
            "eff_rate": round(eff_rate, 1),
            "time_to_overflow_hr": time_to_overflow_hr,
            "methane_ppm": methane_ppm,
            "odor_risk_pct": odor_risk_pct,
            "plume_exposure": plume_exposure,
            "eff_toxic_bio": round(eff_toxic_bio, 2),
            "eff_contam": round(eff_contam, 2),
            "current_tons": current_tons,
            "energy_yield_kwh": int(energy_yield_kwh),
            "ewaste_kg": int(ewaste_kg),
            "sorting_penalty_inr": sorting_penalty_inr,
        }

    probs = ml_pipe.predict_proba(pd.DataFrame(rows_ml))[:, 1]
    for nid, p_val in zip(node_ids, probs):
        enriched[nid]["ml_dispatch_risk"] = round(float(min(0.99, max(p_val, enriched[nid]["plume_exposure"]))), 3)

    return enriched


def build_malkajgiri_graph(
    enriched_nodes: dict,
    monsoon_waterlog: bool,
    emergency_active: bool,
    sim_tick: int = 0,
):
    """Builds bidirectional highway & inter-mandal corridors across Medchal-Malkajgiri."""
    adj = {nid: [] for nid in MALKAJGIRI_NODES}
    edge_records = []

    for u, v, cname, rclass, width_m, speed_lim, cap_vph, base_traf in MALKAJGIRI_EDGES:
        n1, n2 = enriched_nodes[u], enriched_nodes[v]
        dist_km = math.hypot(n2["x"] - n1["x"], n2["y"] - n1["y"])

        eff_traf = base_traf
        if sim_tick > 0:
            seed_val = sum(ord(c) for c in cname)
            wave = 0.18 * math.sin(sim_tick * 0.8 + seed_val * 0.31)
            eff_traf = float(np.clip(eff_traf + wave, 0.08, 0.95))

        edge_plume = max(n1["plume_exposure"], n2["plume_exposure"])
        plume_lockdown = bool(emergency_active and edge_plume >= 0.45)
        flooded = bool(monsoon_waterlog and rclass == "Market Collector")

        flow_vph = int(round(eff_traf * cap_vph))
        edge_risk = min(0.99, 0.45 * max(n1["ml_dispatch_risk"], n2["ml_dispatch_risk"]) + 0.55 * edge_plume + (0.25 if flooded else 0.0))

        rec = {
            "u": u,
            "v": v,
            "road_name": cname,
            "road_class": rclass,
            "dist_km": dist_km,
            "width_m": width_m,
            "speed_lim": speed_lim,
            "cap_vph": cap_vph,
            "flow_vph": flow_vph,
            "traffic": eff_traf,
            "edge_plume": edge_plume,
            "plume_lockdown": plume_lockdown,
            "flooded": flooded,
            "edge_risk": edge_risk,
        }
        edge_records.append(rec)

        for a, b in [(u, v), (v, u)]:
            e_dir = dict(rec)
            e_dir["from"] = a
            e_dir["to"] = b
            adj[a].append(e_dir)

    return adj, edge_records


def compute_corridor_speed(speed_lim: float, traffic: float, speed_mult: float) -> float:
    v_free = speed_lim * speed_mult
    v_eff = v_free * (1.0 - 0.58 * (traffic ** 1.3))
    return max(10.0, min(v_free, v_eff))


def solve_municipal_route(
    adj: dict,
    enriched_nodes: dict,
    start: str,
    goal: str,
    profile: dict,
    is_hazmat_rig: bool = False,
    naive_distance_only: bool = False,
    banned_edges: set = None,
):
    """Finds optimal municipal recovery / HazMat response path with XAI rejection logs."""
    if banned_edges is None:
        banned_edges = set()

    pq = [(0.0, start, [start], [])]
    best_cost = {start: 0.0}
    rejected_notes = {}

    while pq:
        cost, curr, path, edges_used = heapq.heappop(pq)
        if curr == goal:
            return path, edges_used, list(rejected_notes.values())

        if cost > best_cost.get(curr, float("inf")):
            continue

        for e in adj[curr]:
            nxt = e["to"]
            if nxt in path:
                continue
            if (curr, nxt) in banned_edges or (nxt, curr) in banned_edges:
                continue

            if naive_distance_only:
                step_cost = e["dist_km"]
            else:
                if e["flooded"]:
                    rejected_notes[e["road_name"]] = f"Blocked **{e['road_name']}**: Monsoon drain waterlogging."
                    continue
                if e["width_m"] < profile["min_width_m"]:
                    rejected_notes[e["road_name"]] = (
                        f"Excluded **{e['road_name']}** ({e['width_m']}m width < {profile['min_width_m']}m clearance)."
                    )
                    continue
                if e["plume_lockdown"] and not is_hazmat_rig:
                    rejected_notes[e["road_name"]] = (
                        f"🚨 **Bhopal-Protocol Lockdown** on **{e['road_name']}** (Toxic plume exposure {int(e['edge_plume']*100)}%)."
                    )
                    continue

                eff_speed = compute_corridor_speed(e["speed_lim"], e["traffic"], profile["speed_mult"])
                sig_min = (enriched_nodes[nxt]["signal_s"] * profile["signal_mult"]) / 60.0
                eta_min = (e["dist_km"] / eff_speed) * 60.0 + sig_min

                hazard_pen = e["edge_risk"] * 6.0
                plume_pen = e["edge_plume"] * profile["w_plume"] * 8.0

                step_cost = profile["w_time"] * eta_min + profile["w_hazard"] * hazard_pen + plume_pen

            new_cost = cost + step_cost
            if new_cost < best_cost.get(nxt, float("inf")):
                best_cost[nxt] = new_cost
                heapq.heappush(pq, (new_cost, nxt, path + [nxt], edges_used + [e]))

    return [], [], list(rejected_notes.values())


def get_top_municipal_routes(adj: dict, enriched_nodes: dict, start: str, goal: str, profile: dict, is_hazmat_rig: bool, k: int = 3):
    candidates = []
    seen = set()
    p1, e1, rej1 = solve_municipal_route(adj, enriched_nodes, start, goal, profile, is_hazmat_rig=is_hazmat_rig)
    if not p1:
        return [], rej1
    candidates.append((p1, e1))
    seen.add(tuple(p1))

    for i in range(len(p1) - 1):
        ban = {(p1[i], p1[i + 1])}
        pk, ek, _ = solve_municipal_route(adj, enriched_nodes, start, goal, profile, is_hazmat_rig=is_hazmat_rig, banned_edges=ban)
        if pk and tuple(pk) not in seen:
            seen.add(tuple(pk))
            candidates.append((pk, ek))

    def rank_fn(item):
        _, eds = item
        s = summarize_municipal_route(eds, enriched_nodes, [p1[0]] + [e["to"] for e in eds], profile)
        return s["eta_min"] + 0.08 * s["avg_risk"]

    others = sorted(candidates[1:], key=rank_fn)
    return [candidates[0]] + others[: max(0, k - 1)], rej1


def summarize_municipal_route(edges_used: list, enriched_nodes: dict, path_nodes: list, profile: dict):
    if not edges_used:
        return {
            "dist_km": 0.0, "eta_min": 0.0, "avg_speed": 0.0, "avg_risk": 0.0,
            "energy_kwh": 0, "ewaste_kg": 0, "tons_collected": 0.0, "penalties_saved_inr": 0,
        }
    dist_km = sum(e["dist_km"] for e in edges_used)
    eta_min = 0.0
    speeds = []
    for e in edges_used:
        spd = compute_corridor_speed(e["speed_lim"], e["traffic"], profile["speed_mult"])
        speeds.append(spd)
        sig_min = (enriched_nodes[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
        eta_min += (e["dist_km"] / spd) * 60.0 + sig_min

    service_nodes = [
        enriched_nodes[n] for n in dict.fromkeys(path_nodes)
        if n in enriched_nodes and not enriched_nodes[n]["zone"].startswith("Recovery Hub")
    ]
    energy_kwh = sum(n["energy_yield_kwh"] for n in service_nodes)
    ewaste_kg = sum(n["ewaste_kg"] for n in service_nodes)
    tons_col = round(sum(n["current_tons"] for n in service_nodes), 2)
    pen_saved = sum(n["sorting_penalty_inr"] for n in service_nodes)
    avg_risk = round(float(np.mean([e["edge_risk"] for e in edges_used])) * 100, 1)

    return {
        "dist_km": round(dist_km, 2),
        "eta_min": round(eta_min, 1),
        "avg_speed": round(float(np.mean(speeds)), 1),
        "avg_risk": avg_risk,
        "energy_kwh": int(energy_kwh),
        "ewaste_kg": int(ewaste_kg),
        "tons_collected": tons_col,
        "penalties_saved_inr": int(pen_saved),
    }


def compute_turn_instruction(path: list, step_idx: int):
    if len(path) < 2 or step_idx >= len(path) - 1:
        return "🏁 ARRIVED AT FACILITY", "Unloading & Processing Initiated", 0.0, 0.0

    c_id, n_id = path[step_idx], path[step_idx + 1]
    nc, nn = MALKAJGIRI_NODES[c_id], MALKAJGIRI_NODES[n_id]
    seg_km = round(math.hypot(nn["x"] - nc["x"], nn["y"] - nc["y"]), 2)
    heading_deg = math.degrees(math.atan2(nn["x"] - nc["x"], nn["y"] - nc["y"]))

    if step_idx + 2 >= len(path):
        return "⬆️ APPROACH DESTINATION", f"Final corridor into {nn['name']}", seg_km, heading_deg

    a_id = path[step_idx + 2]
    na = MALKAJGIRI_NODES[a_id]
    ang1 = math.atan2(nn["y"] - nc["y"], nn["x"] - nc["x"])
    ang2 = math.atan2(na["y"] - nn["y"], na["x"] - nn["x"])
    diff = math.degrees(ang2 - ang1)
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360

    if diff > 22:
        cmd = "⬅️ BEAR LEFT"
    elif diff < -22:
        cmd = "➡️ BEAR RIGHT"
    else:
        cmd = "⬆️ CONTINUE CORRIDOR"

    return cmd, f"At {nn['mandal']} ({nn['zone']}) toward {na['mandal']}", seg_km, heading_deg


# ==============================================================================
# 3. PLOTLY VISUALIZATIONS (MEDCHAL-MALKAJGIRI DISTRICT MAP + RADAR MINI-MAP)
# ==============================================================================
def render_malkajgiri_district_map(
    enriched_nodes: dict,
    edge_records: list,
    opt_path: list,
    naive_path: list,
    alt_paths: list,
    profile: dict,
    step_idx: int,
    emergency_active: bool,
    leak_origin_id: str,
    show_base_map: bool = True,
):
    fig = go.Figure()

    map_uri = load_district_map_base64() if show_base_map else None
    has_map = bool(map_uri)
    if has_map:
        fig.add_layout_image(
            dict(
                source=map_uri,
                xref="x",
                yref="y",
                x=0.0,
                y=28.0,
                sizex=36.0,
                sizey=28.0,
                sizing="stretch",
                opacity=0.90,
                layer="below",
            )
        )

    # Transparent boundary only (no opaque box covering the district map)
    fig.add_shape(
        type="rect", x0=0, y0=0, x1=36.0, y1=28.0,
        line=dict(color="#B45309", width=1.8, dash="dot"),
        fillcolor="rgba(0, 0, 0, 0.0)",
        layer="below",
    )

    if emergency_active and leak_origin_id in enriched_nodes:
        ln = enriched_nodes[leak_origin_id]
        fig.add_shape(
            type="circle",
            x0=ln["x"] - 8.5, y0=ln["y"] - 8.5,
            x1=ln["x"] + 8.5, y1=ln["y"] + 8.5,
            line=dict(color="#DC2626", width=2.5, dash="dash"),
            fillcolor="rgba(239, 68, 68, 0.20)",
        )
        fig.add_annotation(
            x=ln["x"], y=ln["y"] + 9.1,
            text=f"☣️ TOXIC PLUME EXCLUSION ({ln['mandal'].upper()})",
            showarrow=False,
            bgcolor="#FEF2F2",
            bordercolor="#DC2626",
            borderwidth=1.2,
            font=dict(size=10, color="#991B1B"),
        )

    for e in edge_records:
        n1, n2 = enriched_nodes[e["u"]], enriched_nodes[e["v"]]
        if e["plume_lockdown"]:
            col = "#DC2626"
            w = 4.5
            dash_style = "dot"
        elif e["flooded"]:
            col = "#1D4ED8"
            w = 4.2
            dash_style = "dash"
        elif e["edge_risk"] >= 0.65:
            col = "#D97706"
            w = 3.2
            dash_style = "solid"
        else:
            col = "rgba(30, 41, 59, 0.65)"
            w = 2.6
            dash_style = "solid"

        fig.add_trace(go.Scatter(
            x=[n1["x"], n2["x"]],
            y=[n1["y"], n2["y"]],
            mode="lines",
            line=dict(color=col, width=w, dash=dash_style),
            hoverinfo="text",
            text=(
                f"<b>{e['road_name']}</b> ({e['road_class']})<br>"
                f"Distance: {e['dist_km']:.1f} km | Width: {e['width_m']} m<br>"
                f"Flow: {e['flow_vph']} / {e['cap_vph']} veh/hr ({int(e['traffic']*100)}%)<br>"
                f"Plume Exposure: {int(e['edge_plume']*100)}% | Corridor Risk: {int(e['edge_risk']*100)}%"
            ),
            showlegend=False,
        ))

    if len(alt_paths) >= 2 and len(alt_paths[1][0]) >= 2:
        ap = alt_paths[1][0]
        fig.add_trace(go.Scatter(
            x=[enriched_nodes[n]["x"] for n in ap],
            y=[enriched_nodes[n]["y"] for n in ap],
            mode="lines",
            name="Alt Bypass #2",
            line=dict(color="#0284C7", width=3.8, dash="dot"),
        ))

    if len(naive_path) >= 2:
        fig.add_trace(go.Scatter(
            x=[enriched_nodes[n]["x"] for n in naive_path],
            y=[enriched_nodes[n]["y"] for n in naive_path],
            mode="lines",
            name="Unprotected Shortest Path",
            line=dict(color="#64748B", width=3.0, dash="dash"),
        ))

    if len(opt_path) >= 2:
        fig.add_trace(go.Scatter(
            x=[enriched_nodes[n]["x"] for n in opt_path],
            y=[enriched_nodes[n]["y"] for n in opt_path],
            mode="lines+markers",
            name=f"Active Dispatch ({profile['icon']})",
            line=dict(color=profile["color"], width=6.5),
            marker=dict(size=9, color=profile["color"], line=dict(color="#0F172A", width=1.5)),
        ))

    for zname, zcol in ZONE_COLORS.items():
        z_nodes = [nd for nd in enriched_nodes.values() if nd["zone"] == zname]
        if not z_nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[nd["x"] for nd in z_nodes],
            y=[nd["y"] for nd in z_nodes],
            mode="markers+text",
            text=[f"{nd['id']} ({nd['mandal']})" for nd in z_nodes],
            textposition="top center",
            textfont=dict(color="#0F172A", size=9.8),
            marker=dict(
                size=[16 if nd["zone"].startswith("Recovery Hub") else 12.5 for nd in z_nodes],
                color=zcol,
                symbol=["diamond" if nd["zone"].startswith("Recovery Hub") else "circle" for nd in z_nodes],
                line=dict(color="#0F172A", width=1.8),
            ),
            hoverinfo="text",
            hovertext=[
                f"<b>{nd['name']}</b> [{nd['zone']}]<br>"
                f"Fill: {nd['eff_fill']}% (Overflow in {nd['time_to_overflow_hr']} hrs)<br>"
                f"Methane/Odor: {nd['methane_ppm']} ppm ({nd['odor_risk_pct']}%)<br>"
                f"Energy Yield: {nd['energy_yield_kwh']} kWh | E-Waste: {nd['ewaste_kg']} kg<br>"
                f"Toxic/Bio Index: {nd['eff_toxic_bio']} | Plume Exposure: {int(nd['plume_exposure']*100)}%"
                for nd in z_nodes
            ],
            name=zname,
        ))

    if opt_path:
        curr_nid = opt_path[min(step_idx, len(opt_path) - 1)]
        vx, vy = enriched_nodes[curr_nid]["x"], enriched_nodes[curr_nid]["y"]
        fig.add_trace(go.Scatter(
            x=[vx], y=[vy],
            mode="markers+text",
            text=[profile["icon"]],
            textfont=dict(size=22),
            marker=dict(size=28, color="rgba(245, 158, 11, 0.35)", line=dict(color="#B45309", width=2)),
            name="Active Fleet Unit",
        ))

    fig.update_layout(
        title=dict(
            text="Malkajgiri Municipal Corporation — District Circular Recovery & HazMat Grid (~1,008 km² • 14 Mandals)",
            font=dict(color="#0F172A", size=13.5),
            x=0.01,
            y=0.98,
        ),
        paper_bgcolor="#FFFDF7",
        plot_bgcolor="#FFFFFF",
        height=560,
        margin=dict(l=42, r=18, t=88, b=38),
        xaxis=dict(
            range=[0, 36],
            title="West–East District Span (km)",
            gridcolor="rgba(217, 119, 6, 0.14)",
            zeroline=False,
            color="#334155",
        ),
        yaxis=dict(
            range=[0, 28],
            title="South–North District Span (km)",
            gridcolor="rgba(217, 119, 6, 0.14)",
            zeroline=False,
            color="#334155",
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255, 253, 247, 0.95)",
            bordercolor="#F59E0B",
            borderwidth=1,
            font=dict(color="#0F172A", size=9.8),
        ),
    )
    return fig


def render_heading_up_minimap(enriched_nodes: dict, edge_records: list, opt_path: list, profile: dict, step_idx: int, heading_deg: float):
    """Zoomed vehicle-centered tactical mini-map rotated so forward heading points UP."""
    fig = go.Figure()
    if not opt_path:
        return fig

    curr_nid = opt_path[min(step_idx, len(opt_path) - 1)]
    cx, cy = enriched_nodes[curr_nid]["x"], enriched_nodes[curr_nid]["y"]
    theta = math.radians(heading_deg)

    def to_local(px, py):
        dx, dy = px - cx, py - cy
        rx = dx * math.cos(theta) - dy * math.sin(theta)
        ry = dx * math.sin(theta) + dy * math.cos(theta)
        return rx, ry

    for r in [4.0, 8.0]:
        ang = np.linspace(0, 2 * math.pi, 60)
        fig.add_trace(go.Scatter(
            x=r * np.cos(ang), y=r * np.sin(ang),
            mode="lines",
            line=dict(color="rgba(217, 119, 6, 0.35)", width=1, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    for e in edge_records:
        n1, n2 = enriched_nodes[e["u"]], enriched_nodes[e["v"]]
        x1, y1 = to_local(n1["x"], n1["y"])
        x2, y2 = to_local(n2["x"], n2["y"])
        fig.add_trace(go.Scatter(
            x=[x1, x2], y=[y1, y2],
            mode="lines",
            line=dict(color="#DC2626" if e["plume_lockdown"] else "rgba(100, 116, 139, 0.45)", width=3),
            hoverinfo="skip", showlegend=False,
        ))

    rem_nodes = opt_path[min(step_idx, len(opt_path) - 1):]
    if len(rem_nodes) >= 2:
        pts = [to_local(enriched_nodes[n]["x"], enriched_nodes[n]["y"]) for n in rem_nodes]
        fig.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts],
            mode="lines+markers",
            line=dict(color=profile["color"], width=6),
            marker=dict(size=7, color="#D97706"),
            hoverinfo="skip", showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[0], y=[0],
        mode="markers+text",
        text=["▲"],
        textfont=dict(size=18, color="#B45309"),
        marker=dict(size=16, color="rgba(245, 158, 11, 0.25)", line=dict(color="#B45309", width=2)),
        hoverinfo="skip", showlegend=False,
    ))

    fig.update_layout(
        title=dict(text="Heading-Up Fleet Radar (10 km Radius)", font=dict(color="#92400E", size=12)),
        paper_bgcolor="#FFFDF7",
        plot_bgcolor="#FFFFFF",
        height=235,
        margin=dict(l=8, r=8, t=30, b=8),
        xaxis=dict(range=[-10.5, 10.5], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-8.5, 12.5], visible=False),
    )
    return fig


# ==============================================================================
# 4. MUNICIPAL ENTRY PORTAL ("WELCOME TO MALKAJGIRI MUNICIPAL CORPORATION")
# ==============================================================================
if "mmc_entered" not in st.session_state:
    st.session_state["mmc_entered"] = False

df_telemetry, trained_models, metrics_df, num_cols, cat_cols = train_municipal_ml_suite()
xai_pipeline = trained_models["Logistic Regression (XAI)"]

if not st.session_state["mmc_entered"]:
    st.markdown(
        """
        <div class="welcome-portal">
            <div class="welcome-kicker">♻️ Smart Sanitation, Circular Recovery &amp; HazMat Command</div>
            <div class="welcome-headline">
                <span class="welcome-emerald">Malkajgiri</span> <span class="welcome-gold">Municipal Corporation</span>
            </div>
            <div class="welcome-sub">
                District-Scale (~1,008 km²) Hybrid Smart-Bin Telemetry, Biowaste-to-Energy &amp; E-Waste Recovery Routing,
                Predictive Methane/Overflow Analytics, and Bhopal-Protocol Industrial Emergency Response.
            </div>
            <div class="welcome-pills">
                <div class="welcome-pill">🏙️ <b>5 Core Zones:</b> Market • Industry • IT • Tech • Hospital</div>
                <div class="welcome-pill">⚡ <b>Circular Hubs:</b> Ghatkesar Bio-WtE &amp; Keesara E-Waste MRF</div>
                <div class="welcome-pill">🧪 <b>Predictions:</b> Time-to-Overflow, Methane/Odor, kWh Yield &amp; Penalties</div>
                <div class="welcome-pill">☣️ <b>Contingency Plan:</b> Industrial Toxic Plume Lockdown &amp; HazMat Rerouting</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, btn_col, _ = st.columns([1.15, 1.4, 1.15])
    with btn_col:
        if st.button("♻️ Enter Malkajgiri Municipal Command Center →", use_container_width=True, type="primary"):
            st.session_state["mmc_entered"] = True
            st.rerun()

    st.markdown(
        """
        <div class="author-footer">
            ♻️ <b>Malkajgiri Municipal Corporation — Circular Recovery &amp; HazMat Control Tower</b> •
            Designed by <span style="color:#B45309; font-weight:700;">Karanam Akhil</span> (Roll No.: <b>25LS4005</b>) &amp;
            <span style="color:#B45309; font-weight:700;">Kumar Shikar</span> (Roll No.: <b>25LS4006</b>) •
            MBA (Logistics &amp; Supply Chain Management), Gati Shakti Vishwavidyalaya
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ==============================================================================
# 5. MAIN MUNICIPAL CONTROL TOWER LAYOUT
# ==============================================================================
hdr1, hdr2 = st.columns([4.6, 1.0])
with hdr1:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">♻️ <span class="welcome-emerald">Malkajgiri Municipal Corporation</span> — Circular Recovery &amp; HazMat Control Tower</div>
            <div class="hero-sub">
                Medchal–Malkajgiri District Grid (~1,008 km²) • Hybrid Smart Bins • Bio-WtE &amp; E-Waste Dispatch • Bhopal-Style Emergency Contingency
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr2:
    st.write("")
    if st.button("🏠 Welcome Portal", use_container_width=True):
        st.session_state["mmc_entered"] = False
        st.rerun()

with st.sidebar:
    st.markdown("### 🚛 Municipal Fleet & ML Engine")
    fleet_choice = st.selectbox("Response / Collection Unit", list(FLEET_PROFILES.keys()), index=0)
    profile = dict(FLEET_PROFILES[fleet_choice])
    is_hazmat_unit = "HazMat" in fleet_choice or "Bio-Hazard" in fleet_choice
    st.caption(f"{profile['icon']} {profile['desc']}")

    active_scorer_name = st.selectbox("Active ML Hazard Scoring Model", list(trained_models.keys()), index=1)
    active_scorer_pipe = trained_models[active_scorer_name]
    routing_strategy = st.selectbox(
        "Routing Optimisation Strategy",
        ["Model C: Multi-Constraint (Time + Risk + Plume)", "Model B: Traffic-Aware (Min ETA + Constraints)", "Model A: Shortest-Distance Benchmark"],
        index=0,
    )

    node_options = {f"{nid} — {d['name']} [{d['zone']}]": nid for nid, d in MALKAJGIRI_NODES.items()}
    origin_label = st.selectbox("Dispatch Origin Cluster", list(node_options.keys()), index=0)
    default_dest_id = profile["target_hub"]
    dest_keys = list(node_options.keys())
    default_dest_idx = next((i for i, k in enumerate(dest_keys) if k.startswith(default_dest_id + " ")), 12)
    dest_label = st.selectbox("Target Recovery / Response Hub", dest_keys, index=default_dest_idx)

    origin_id = node_options[origin_label]
    dest_id = node_options[dest_label]

    dep_time_val = st.time_input("Dispatch Clock (ETA)", value=datetime.now().time().replace(second=0, microsecond=0))

    st.markdown("---")
    st.markdown("### 🌦️ Environment & Dynamic Telemetry")
    env_weather = st.selectbox("Weather Regime", ["Clear", "Summer Heatwave", "Monsoon Rain", "Heavy Storm"], index=1)
    env_shift = st.selectbox("Operational Shift", ["Morning Shift", "Afternoon Peak", "Night Dispatch"], index=1)

    show_map_underlay = st.checkbox("🗺️ Show Medchal–Malkajgiri District Map", value=True)
    dynamic_pulse_enabled = st.checkbox("📡 Dynamic Fill & Traffic Updates", value=True)
    market_surge = st.checkbox("🥬 Market Zone Festival / Produce Surge", value=True)
    summer_heat_spike = st.checkbox("🌡️ Methane / Smell Rising Heat Alert", value=True)
    monsoon_waterlog = st.checkbox("🌊 Monsoon Drain Waterlogging (Narrow Lanes)", value=False)

    st.markdown("---")
    st.markdown("### ☣️ Emergency Contingency Plan")
    emergency_active = st.checkbox("🚨 ACTIVATE BHOPAL-STYLE TOXIC LEAK PROTOCOL", value=False)
    leak_origin_id = st.selectbox(
        "Industrial Leak Epicenter",
        ["BAL", "QTB", "MED", "DND"],
        format_func=lambda x: f"{x} — {MALKAJGIRI_NODES[x]['name']}",
        index=0,
    )
    wind_dir = st.selectbox(
        "Toxic Plume Drift Direction",
        [
            "South-East (Toward Alwal & Malkajgiri)",
            "South (Toward Kukatpally & Balanagar)",
            "East (Toward Shamirpet & Kapra)",
            "North-East (Toward Medchal & Shamirpet)",
        ],
        index=0,
    )

tab_ops, tab_bins, tab_xai, tab_ml, tab_gtp = st.tabs([
    "🧭 District Dispatch, Circular Yield & Emergency HUD",
    "🗑️ Hybrid Smart Bins & Predictive Telemetry",
    "🔍 XAI Bin Hazard & Penalty Inspector",
    "📈 ML Benchmarking (100k Records)",
    "🎓 GTP CASE Experiments, Finance & FMEA",
])

if "mmc_tick" not in st.session_state:
    st.session_state["mmc_tick"] = 0
if "mmc_reroutes" not in st.session_state:
    st.session_state["mmc_reroutes"] = []

enriched_nodes = compute_node_predictions(
    active_scorer_pipe,
    env_weather,
    env_shift,
    market_surge,
    summer_heat_spike,
    emergency_active,
    leak_origin_id,
    wind_dir,
    sim_tick=st.session_state["mmc_tick"],
)

# ==============================================================================
# TAB 1: DISTRICT DISPATCH, CIRCULAR YIELD & EMERGENCY CONTINGENCY HUD
# ==============================================================================
with tab_ops:
    if emergency_active:
        leak_nd = enriched_nodes[leak_origin_id]
        exposed_mandals = [
            nd["mandal"] for nd in enriched_nodes.values()
            if nd["plume_exposure"] >= 0.45 and nd["id"] != leak_origin_id
        ]
        st.markdown(
            f"""
            <div class="emergency-card">
                <div style="font-size:0.82rem; color:#B91C1C; text-transform:uppercase; letter-spacing:1.2px; font-weight:800;">
                    ☣️ LEVEL-3 MUNICIPAL DISASTER CONTINGENCY ACTIVE (BHOPAL-STYLE CHEMICAL/TOXIC RELEASE PROTOCOL)
                </div>
                <div style="font-size:1.30rem; font-weight:900; color:#7F1D1D; margin:4px 0;">
                    Epicenter: {leak_nd['name']} ({leak_nd['mandal']}) • Wind Drift: {wind_dir}
                </div>
                <div style="font-size:0.90rem; color:#991B1B;">
                    <b>Automated Actions:</b> Plume-exposed corridors sealed for standard waste trucks •
                    Downwind buffer alerts issued for <b>{', '.join(exposed_mandals) if exposed_mandals else 'immediate perimeter'}</b> •
                    Hospital Area (Uppal/Medipally) &amp; Market Zone shielded via northern/eastern orbital bypasses •
                    HazMat &amp; Bio-Hazard units prioritized for containment.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    mission_sig = f"{origin_id}->{dest_id}:{fleet_choice}"
    if st.session_state.get("mmc_mission_sig") != mission_sig:
        st.session_state["mmc_mission_sig"] = mission_sig
        st.session_state["mmc_curr_node"] = origin_id
        st.session_state["mmc_completed"] = [origin_id]
        st.session_state["mmc_reroutes"] = []
        st.session_state["mmc_last_rem"] = None

    b_top1, b_top2, b_top3 = st.columns([1.25, 1.25, 2.2])
    if b_top1.button("🔄 Pulse Hybrid Bin & Traffic Telemetry", use_container_width=True):
        st.session_state["mmc_tick"] += 1
        st.rerun()
    if b_top2.button("🏁 Reset Unit to Origin Cluster", use_container_width=True):
        st.session_state["mmc_curr_node"] = origin_id
        st.session_state["mmc_completed"] = [origin_id]
        st.session_state["mmc_reroutes"] = []
        st.session_state["mmc_last_rem"] = None
        st.rerun()
    b_top3.caption(
        f"📡 District Telemetry Pulse #{st.session_state['mmc_tick']} • "
        f"{'Bhopal-Protocol Contingency ENGAGED' if emergency_active else 'Normal Circular Recovery Operations'}"
    )

    adj, edge_records = build_malkajgiri_graph(
        enriched_nodes,
        monsoon_waterlog,
        emergency_active,
        sim_tick=st.session_state["mmc_tick"],
    )

    if origin_id == dest_id:
        st.warning("Origin and Target Hub are identical. Select two different nodes in the sidebar.")
    else:
        curr_node = st.session_state.get("mmc_curr_node", origin_id)
        if curr_node not in enriched_nodes:
            curr_node = origin_id
            st.session_state["mmc_curr_node"] = origin_id

        if "Model B" in routing_strategy:
            profile["w_hazard"] = 0.0
            profile["w_plume"] = 0.0
        elif "Model A" in routing_strategy:
            p_a, e_a, _ = solve_municipal_route(adj, enriched_nodes, curr_node, dest_id, profile, naive_distance_only=True)
            top_routes = [(p_a, e_a)] if p_a else []
            rejected_reasons = ["Model A (Shortest-Distance Benchmark): Hard road-width, flood & plume locks disabled."]
        if "Model A" not in routing_strategy:
            top_routes, rejected_reasons = get_top_municipal_routes(
                adj, enriched_nodes, curr_node, dest_id, profile, is_hazmat_rig=is_hazmat_unit, k=3
            )
        naive_path, naive_edges, _ = solve_municipal_route(
            adj, enriched_nodes, origin_id, dest_id, profile, naive_distance_only=True
        )

        if not top_routes:
            st.error("No safe corridor available under current toxic plume lockdown / lane width constraints. Switch to an Industrial HazMat Rig or adjust containment parameters.")
        else:
            rem_path, rem_edges = top_routes[0]

            prev_rem = st.session_state.get("mmc_last_rem")
            if prev_rem is not None and len(prev_rem) > 1 and prev_rem[0] == curr_node and prev_rem != rem_path:
                old_str = " → ".join([enriched_nodes[n]["mandal"] for n in prev_rem])
                new_str = " → ".join([enriched_nodes[n]["mandal"] for n in rem_path])
                st.session_state["mmc_reroutes"].insert(
                    0,
                    f"Pulse #{st.session_state['mmc_tick']} at **{enriched_nodes[curr_node]['mandal']}**: "
                    f"Rerouted via `{new_str}` (replaced `{old_str}`).",
                )
            st.session_state["mmc_last_rem"] = list(rem_path)

            if st.session_state["mmc_reroutes"]:
                st.warning("⚡ **Autonomous Contingency Reroute:** " + st.session_state["mmc_reroutes"][0])

            comp_prefix = st.session_state.get("mmc_completed", [origin_id])
            opt_path = (comp_prefix[:-1] + rem_path) if comp_prefix[-1] == curr_node else rem_path

            opt_edges = []
            for a, b in zip(opt_path[:-1], opt_path[1:]):
                me = next((e for e in adj[a] if e["to"] == b), None)
                if me:
                    opt_edges.append(me)

            st.session_state["mmc_step_idx"] = max(0, len(opt_path) - len(rem_path))

            opt_sum = summarize_municipal_route(opt_edges, enriched_nodes, opt_path, profile)
            naive_sum = summarize_municipal_route(naive_edges, enriched_nodes, naive_path, profile)

            dep_dt = datetime.combine(datetime.today(), dep_time_val)
            arr_dt = dep_dt + timedelta(minutes=opt_sum["eta_min"])
            arr_str = arr_dt.strftime("%I:%M %p")

            st.markdown(
                f"""
                <div class="eta-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                        <div>
                            <div style="font-size:0.78rem; color:#92400E; text-transform:uppercase; letter-spacing:1.1px; font-weight:700;">
                                ⏱️ Malkajgiri Municipal Dispatch ETA &amp; Circular Recovery Yield
                            </div>
                            <div style="font-size:1.80rem; font-weight:900; color:#B45309;">
                                {opt_sum['eta_min']} min total &nbsp;•&nbsp; Arrival <span style="color:#0F172A;">{arr_str}</span>
                            </div>
                        </div>
                        <div style="text-align:right; font-size:0.88rem; color:#334155;">
                            <div><b>Bio-WtE Energy Yield:</b> {opt_sum['energy_kwh']:,} kWh &nbsp;|&nbsp; <b>E-Waste Recovered:</b> {opt_sum['ewaste_kg']:,} kg</div>
                            <div><b>Payload:</b> {opt_sum['tons_collected']} tons &nbsp;|&nbsp; <b>Sorting Penalties Prevented:</b> ₹{opt_sum['penalties_saved_inr']:,}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Dispatch ETA", arr_str, f"{opt_sum['eta_min']} min ({opt_sum['dist_km']} km)")
            k2.metric("Bio-WtE Energy Yield", f"{opt_sum['energy_kwh']:,} kWh", f"{opt_sum['tons_collected']} tons feedstock")
            k3.metric("E-Waste Recycled", f"{opt_sum['ewaste_kg']:,} kg", "Keesara MRF stream")
            k4.metric("Penalties Averted", f"₹{opt_sum['penalties_saved_inr']:,}", "Segregation & compliance")
            k5.metric("Corridor Risk", f"{opt_sum['avg_risk']}%", f"{round(opt_sum['avg_risk'] - naive_sum['avg_risk'], 1):+.1f}% vs naive")

            map_col, log_col = st.columns([2.25, 1.0])
            with map_col:
                st.plotly_chart(
                    render_malkajgiri_district_map(
                        enriched_nodes,
                        edge_records,
                        opt_path,
                        naive_path,
                        top_routes,
                        profile,
                        st.session_state["mmc_step_idx"],
                        emergency_active,
                        leak_origin_id,
                        show_map_underlay,
                    ),
                    use_container_width=True,
                )

            with log_col:
                st.markdown("#### 🧠 Municipal XAI & Contingency Log")
                st.markdown(
                    f"""
                    <div class="cockpit-card">
                        <span class="badge-pill">{profile['icon']} {fleet_choice.split('(')[0].strip()}</span>
                        <span class="badge-pill">🤖 {active_scorer_name.split('(')[0].strip()}</span>
                        <p style="margin-top:8px; font-size:0.87rem; color:#334155;">
                            <b>Active Mandal Corridor:</b><br>{' → '.join([enriched_nodes[n]['mandal'] for n in opt_path])}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.session_state.get("mmc_reroutes"):
                    st.markdown("**⚡ Live Contingency Reroutes:**")
                    for ev in st.session_state["mmc_reroutes"][:3]:
                        st.markdown(f"- {ev}")
                if rejected_reasons:
                    st.markdown("**Corridors Blocked / Avoided:**")
                    for r in rejected_reasons[:6]:
                        st.markdown(f"- {r}")
                elif not st.session_state.get("mmc_reroutes"):
                    st.success("All assigned corridors clear; optimal circular-recovery route active.")

            if len(top_routes) > 1:
                with st.expander("🛣️ Top Candidate Municipal Corridors (ETA, Energy Yield & Risk)", expanded=True):
                    c_rows = []
                    for i_r, (rp, re) in enumerate(top_routes):
                        rs = summarize_municipal_route(re, enriched_nodes, rp, profile)
                        r_arr = (dep_dt + timedelta(minutes=rs["eta_min"])).strftime("%I:%M %p")
                        c_rows.append({
                            "Option": f"Route #{i_r + 1}" + (" (Recommended)" if i_r == 0 else ""),
                            "Mandal Sequence": " → ".join([enriched_nodes[n]["mandal"] for n in rp]),
                            "ETA (min)": rs["eta_min"],
                            "Arrival": r_arr,
                            "Dist (km)": rs["dist_km"],
                            "Energy Yield (kWh)": rs["energy_kwh"],
                            "E-Waste (kg)": rs["ewaste_kg"],
                            "Risk (%)": rs["avg_risk"],
                        })
                    st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

            st.markdown("---")
            cmd_txt, sub_txt, seg_km, h_deg = compute_turn_instruction(opt_path, st.session_state["mmc_step_idx"])
            curr_edge = opt_edges[min(st.session_state["mmc_step_idx"], len(opt_edges) - 1)]

            hud_c, mini_c = st.columns([1.65, 1.0])
            with hud_c:
                st.markdown(
                    f"""
                    <div class="hud-box">
                        <div style="font-size:0.80rem; color:#92400E; text-transform:uppercase; letter-spacing:1px; font-weight:700;">
                            Malkajgiri Municipal Fleet HUD • Target Arrival {arr_str}
                        </div>
                        <div style="font-size:1.70rem; font-weight:800; color:#B45309; margin:4px 0;">
                            {cmd_txt} &nbsp; <span style="font-size:1.10rem; color:#0F172A;">({seg_km} km)</span>
                        </div>
                        <div style="font-size:0.95rem; color:#0F172A; margin-bottom:10px;">
                            {sub_txt}
                        </div>
                        <div style="display:flex; gap:16px; flex-wrap:wrap; font-size:0.85rem; color:#475569;">
                            <span>🛣️ <b>Highway/Road:</b> {curr_edge['road_name']}</span>
                            <span>🚗 <b>Flow:</b> {curr_edge['flow_vph']} veh/hr</span>
                            <span>☣️ <b>Plume Exposure:</b> {int(curr_edge['edge_plume']*100)}%</span>
                            <span>🛡️ <b>Segment Risk:</b> {int(curr_edge['edge_risk']*100)}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                hb1, hb2, hb3 = st.columns([1.3, 1.05, 1.3])
                if hb1.button("▶️ Advance to Next Mandal (+Telemetry)", use_container_width=True):
                    if len(rem_path) > 1:
                        nxt_n = rem_path[1]
                        st.session_state["mmc_curr_node"] = nxt_n
                        st.session_state["mmc_completed"].append(nxt_n)
                        if dynamic_pulse_enabled:
                            st.session_state["mmc_tick"] += 1
                        st.rerun()
                if hb2.button("🔄 Reset to Origin", use_container_width=True):
                    st.session_state["mmc_curr_node"] = origin_id
                    st.session_state["mmc_completed"] = [origin_id]
                    st.session_state["mmc_reroutes"] = []
                    st.session_state["mmc_last_rem"] = None
                    st.rerun()
                hb3.caption(f"Unit at {enriched_nodes[curr_node]['mandal']} • Heading {int(h_deg % 360)}°")

            with mini_c:
                st.plotly_chart(
                    render_heading_up_minimap(enriched_nodes, edge_records, opt_path, profile, st.session_state["mmc_step_idx"], h_deg),
                    use_container_width=True,
                )

# ==============================================================================
# TAB 2: HYBRID SMART BINS & ADVANCED PREDICTIONS TABLE
# ==============================================================================
with tab_bins:
    st.subheader("🗑️ Malkajgiri Hybrid Smart Bins — Live Telemetry & Predictive Analytics")
    st.caption(
        "Tracks real-time compartment fill %, Time-to-Overflow (hrs), Methane & Smell Rising Risk, "
        "Biowaste-to-Energy Yield (kWh), E-Waste Mass (kg), Sorting Contamination Penalties (₹), and Bhopal-Plume Exposure."
    )

    bin_rows = []
    for nd in enriched_nodes.values():
        bin_rows.append({
            "Code": nd["id"],
            "Mandal": nd["mandal"],
            "Functional Zone": nd["zone"],
            "Fill (%)": nd["eff_fill"],
            "Time to Overflow (hrs)": nd["time_to_overflow_hr"],
            "Methane/Odor (ppm)": nd["methane_ppm"],
            "Smell Rising Risk (%)": nd["odor_risk_pct"],
            "Energy Yield (kWh)": nd["energy_yield_kwh"],
            "E-Waste (kg)": nd["ewaste_kg"],
            "Toxic/Bio Index": nd["eff_toxic_bio"],
            "Sorting Penalty (₹)": nd["sorting_penalty_inr"],
            "Plume Exposure (%)": int(nd["plume_exposure"] * 100),
            "ML Dispatch Risk (%)": round(nd["ml_dispatch_risk"] * 100, 1),
        })

    bin_df = pd.DataFrame(bin_rows).sort_values("ML Dispatch Risk (%)", ascending=False)
    st.dataframe(bin_df, use_container_width=True, hide_index=True)

    c_ch1, c_ch2 = st.columns(2)
    with c_ch1:
        fig_e = go.Figure(go.Bar(
            x=bin_df["Mandal"],
            y=bin_df["Energy Yield (kWh)"],
            marker_color="#D97706",
        ))
        fig_e.update_layout(
            title="Predicted Biowaste-to-Energy Yield by Mandal (kWh)",
            paper_bgcolor="#FFFDF7",
            plot_bgcolor="#FFFFFF",
            height=310,
            margin=dict(l=40, r=15, t=42, b=40),
            xaxis=dict(color="#0F172A"),
            yaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_e, use_container_width=True)

    with c_ch2:
        fig_m = go.Figure(go.Bar(
            x=bin_df["Mandal"],
            y=bin_df["Smell Rising Risk (%)"],
            marker_color="#F59E0B",
        ))
        fig_m.update_layout(
            title="Methane & Smell/Odor Rising Risk by Mandal (%)",
            paper_bgcolor="#FFFDF7",
            plot_bgcolor="#FFFFFF",
            height=310,
            margin=dict(l=40, r=15, t=42, b=40),
            xaxis=dict(color="#0F172A"),
            yaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_m, use_container_width=True)

# ==============================================================================
# TAB 3: XAI HYBRID BIN HAZARD & PENALTY INSPECTOR
# ==============================================================================
with tab_xai:
    st.subheader("🔍 Hybrid Smart-Bin Hazard, Odor & Sorting Penalty XAI Inspector")

    xai_presets = {
        "Market Zone Summer Odor Surge": ("Market Zone", "Summer Heatwave", "Afternoon Peak", 88.0, 14.5, 0.82, 0.04, 0.08, 295.0, 0.28),
        "Industry Zone Toxic Drum Anomaly": ("Industry Zone", "Clear", "Afternoon Peak", 82.0, 10.2, 0.12, 0.15, 0.86, 130.0, 0.32),
        "IT Zone E-Waste Server Refresh": ("IT Zone", "Clear", "Morning Shift", 76.0, 9.0, 0.18, 0.58, 0.10, 85.0, 0.11),
        "Hospital Area Bio-Containment Alert": ("Hospital Area", "Monsoon Rain", "Night Dispatch", 84.0, 11.8, 0.36, 0.06, 0.81, 165.0, 0.22),
    }

    def apply_mmc_preset():
        ch = st.session_state.get("mmc_xai_preset", "Market Zone Summer Odor Surge")
        zt, wt, sh, fl, fr, og, ew, tx, mt, ct = xai_presets[ch]
        st.session_state["mmc_x_zone"] = zt
        st.session_state["mmc_x_weather"] = wt
        st.session_state["mmc_x_shift"] = sh
        st.session_state["mmc_x_fill"] = float(fl)
        st.session_state["mmc_x_rate"] = float(fr)
        st.session_state["mmc_x_org"] = float(og)
        st.session_state["mmc_x_ewaste"] = float(ew)
        st.session_state["mmc_x_toxic"] = float(tx)
        st.session_state["mmc_x_meth"] = float(mt)
        st.session_state["mmc_x_contam"] = float(ct)

    if "mmc_x_zone" not in st.session_state:
        st.session_state["mmc_xai_preset"] = "Market Zone Summer Odor Surge"
        apply_mmc_preset()

    st.radio(
        "Municipal Scenario Presets:",
        list(xai_presets.keys()),
        horizontal=True,
        key="mmc_xai_preset",
        on_change=apply_mmc_preset,
    )

    xc1, xc2, xc3 = st.columns(3)
    with xc1:
        x_zone = st.selectbox("Municipal Zone", ["Market Zone", "Industry Zone", "IT Zone", "Tech Zone", "Hospital Area"], key="mmc_x_zone")
        x_weather = st.selectbox("Weather", ["Clear", "Summer Heatwave", "Monsoon Rain", "Heavy Storm"], key="mmc_x_weather")
        x_shift = st.selectbox("Shift Window", ["Morning Shift", "Afternoon Peak", "Night Dispatch"], key="mmc_x_shift")
    with xc2:
        x_fill = st.slider("Bin Fill Level (%)", 5.0, 99.5, step=0.5, key="mmc_x_fill")
        x_rate = st.slider("Fill Velocity (%/hr)", 1.0, 20.0, step=0.5, key="mmc_x_rate")
        x_meth = st.slider("Methane / VOC Sensor (ppm)", 10.0, 450.0, step=5.0, key="mmc_x_meth")
    with xc3:
        x_org = st.slider("Organic Wet Share", 0.0, 1.0, step=0.02, key="mmc_x_org")
        x_ewaste = st.slider("E-Waste Fraction", 0.0, 1.0, step=0.02, key="mmc_x_ewaste")
        x_toxic = st.slider("Toxic / Bio-Hazard Index", 0.0, 1.0, step=0.02, key="mmc_x_toxic")
        x_contam = st.slider("Sorting Contamination Ratio", 0.0, 0.85, step=0.02, key="mmc_x_contam")

    x_sample = pd.DataFrame([{
        "zone_type": x_zone,
        "weather": x_weather,
        "shift_window": x_shift,
        "fill_pct": float(x_fill),
        "fill_rate_pct_hr": float(x_rate),
        "organic_share": float(x_org),
        "ewaste_share": float(x_ewaste),
        "toxic_bio_index": float(x_toxic),
        "methane_voc_ppm": float(x_meth),
        "contamination_ratio": float(x_contam),
    }])

    rf_p = float(trained_models["Random Forest (120 Trees)"].predict_proba(x_sample)[0, 1])
    lr_p, base_l, c_df = explain_bin_xai(xai_pipeline, x_sample)
    tto_est = round(max(0.0, 100.0 - x_fill) / max(0.5, x_rate), 2)
    est_kwh = int(round(14.0 * (x_fill / 100.0) * (x_org * 480.0 + max(0.0, 1.0 - x_org - x_ewaste - 0.1) * 360.0) * (1.0 - 0.35 * x_contam)))
    est_pen = int(round(14.0 * (x_fill / 100.0) * x_contam * 1850.0 + (2500.0 if x_toxic > 0.65 else 0.0)))

    xr1, xr2 = st.columns([1.05, 1.65])
    with xr1:
        st_col = "#DC2626" if rf_p >= 0.50 else "#B45309"
        st_lbl = "IMMEDIATE PRIORITY DISPATCH" if rf_p >= 0.50 else "SCHEDULED COLLECTION WINDOW"
        st.markdown(
            f"""
            <div class="cockpit-card" style="border-left: 5px solid {st_col};">
                <div style="font-size:0.84rem; color:#475569;">Critical Dispatch / Hazard Probability</div>
                <div style="font-size:2.2rem; font-weight:800; color:{st_col};">{rf_p*100:.1f}%</div>
                <div style="font-weight:700; color:#0F172A; margin-bottom:8px;">{st_lbl}</div>
                <div style="font-size:0.84rem; color:#334155; line-height:1.5;">
                    • <b>Est. Time to Overflow:</b> {tto_est} hrs<br>
                    • <b>Predicted Bio-WtE Yield:</b> {est_kwh:,} kWh<br>
                    • <b>Sorting / Compliance Penalty:</b> ₹{est_pen:,}<br>
                    • <b>XAI Log-Odds Prob:</b> {lr_p*100:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with xr2:
        fig_bx = go.Figure(go.Bar(
            x=c_df["LogOdds_Impact"],
            y=c_df["Feature"],
            orientation="h",
            marker_color=["#DC2626" if v > 0 else "#D97706" for v in c_df["LogOdds_Impact"]],
        ))
        fig_bx.update_layout(
            title=dict(text="XAI Log-Odds Drivers (+ Increases Dispatch Urgency, − Reduces Urgency)", font=dict(color="#0F172A", size=13)),
            paper_bgcolor="#FFFDF7",
            plot_bgcolor="#FFFFFF",
            height=310,
            margin=dict(l=175, r=20, t=44, b=32),
            xaxis=dict(color="#334155", gridcolor="rgba(217, 119, 6, 0.14)", zeroline=True, zerolinecolor="rgba(180, 83, 9, 0.40)"),
            yaxis=dict(color="#0F172A", autorange="reversed", tickfont=dict(color="#0F172A", size=11)),
        )
        st.plotly_chart(fig_bx, use_container_width=True)

# ==============================================================================
# TAB 4: ML BENCHMARKING (100K MUNICIPAL RECORDS)
# ==============================================================================
with tab_ml:
    st.subheader("📊 Malkajgiri Municipal ML Benchmarking (100,000 Hybrid Bin Records)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    mi1, mi2 = st.columns(2)
    with mi1:
        z_grp = df_telemetry.groupby("zone_type", as_index=False)["critical_dispatch"].mean()
        z_grp["Pct"] = z_grp["critical_dispatch"] * 100
        fig_z = go.Figure(go.Bar(x=z_grp["zone_type"], y=z_grp["Pct"], marker_color="#D97706"))
        fig_z.update_layout(
            title="Critical Dispatch Rate by Malkajgiri Zone (%)",
            paper_bgcolor="#FFFDF7",
            plot_bgcolor="#FFFFFF",
            height=300,
            margin=dict(l=45, r=20, t=42, b=35),
            xaxis=dict(color="#0F172A"),
            yaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_z, use_container_width=True)

    with mi2:
        w_grp = df_telemetry.groupby("weather", as_index=False)["critical_dispatch"].mean()
        w_grp["Pct"] = w_grp["critical_dispatch"] * 100
        fig_w = go.Figure(go.Bar(x=w_grp["weather"], y=w_grp["Pct"], marker_color="#B45309"))
        fig_w.update_layout(
            title="Critical Dispatch Rate by Weather Regime (%)",
            paper_bgcolor="#FFFDF7",
            plot_bgcolor="#FFFFFF",
            height=300,
            margin=dict(l=45, r=20, t=42, b=35),
            xaxis=dict(color="#0F172A"),
            yaxis=dict(color="#475569"),
        )
        st.plotly_chart(fig_w, use_container_width=True)


# ==============================================================================
# TAB 5: GTP CASE RESEARCH EXPERIMENTS, FINANCIAL FEASIBILITY & FMEA
# ==============================================================================
with tab_gtp:
    st.subheader("🎓 MBA GTP CASE Study — Verified Computational Experiments & Financial Appraisal")
    st.caption(
        "Simulation-Supported Single-Case Embedded Study of Medchal–Malkajgiri (~1,008 km²) • "
        "Anchored in Solid Waste Management Rules, 2026 (in force 1 April 2026) & E-Waste Management Rules, 2022"
    )

    gtp_sub1, gtp_sub2, gtp_sub3 = st.tabs([
        "🧪 Exp 1–4: ML, Saabas XAI, Routing & Scenarios",
        "💰 5-Year Financial Feasibility & Sensitivity",
        "🛡️ FMEA Risk Register & Stakeholder Matrix",
    ])

    def resolve_asset(folder: str, fname: str):
        p1 = os.path.join(folder, fname)
        if os.path.exists(p1):
            return p1
        if os.path.exists(fname):
            return fname
        return None

    with gtp_sub1:
        st.markdown("#### Experiment 1 & 2: Fair 80k/20k ML Benchmark & Saabas Tree-Path Attribution")
        f_e1 = resolve_asset("results", "exp1_ml_benchmark_comparison.csv")
        if f_e1:
            st.dataframe(pd.read_csv(f_e1), use_container_width=True, hide_index=True)
        c_g1, c_g2 = st.columns(2)
        img_roc = resolve_asset("charts", "exp1_roc_curves.png")
        if img_roc:
            c_g1.image(img_roc, caption="Experiment 1: ROC Curves (Untouched 20k Test Split)", use_container_width=True)
        img_attr = resolve_asset("charts", "exp2_global_feature_attribution.png")
        if img_attr:
            c_g2.image(img_attr, caption="Experiment 2: Global Saabas Tree-Path Attribution (Gradient Boosting)", use_container_width=True)

        st.markdown("---")
        st.markdown("#### Experiment 3 & 4: Feasibility-First Routing & 4 Controlled Operational Scenarios")
        f_e3 = resolve_asset("results", "exp3_routing_feasible_summary.csv")
        if f_e3:
            st.dataframe(pd.read_csv(f_e3), use_container_width=True, hide_index=True)
        f_e4 = resolve_asset("results", "exp4_operational_scenarios_comparison.csv")
        if f_e4:
            st.dataframe(pd.read_csv(f_e4), use_container_width=True, hide_index=True)
        c_g3, c_g4 = st.columns(2)
        img_r3 = resolve_asset("charts", "exp3_routing_comparison.png")
        if img_r3:
            c_g3.image(img_r3, caption="Experiment 3: Strictly Feasible Routes & Mean ETA", use_container_width=True)
        img_r4 = resolve_asset("charts", "exp4_feasible_service_coverage.png")
        if img_r4:
            c_g4.image(img_r4, caption="Experiment 4: Feasible Service Coverage Across Scenarios", use_container_width=True)

    with gtp_sub2:
        st.markdown("#### Five-Year Scenario-Based Financial Feasibility Model (120 TPD Baseline, 10% Discount Rate)")
        col_f1, col_f2 = st.columns([1.15, 1.55])
        with col_f1:
            seg_slider = st.select_slider(
                "Simulated Four-Stream Source-Segregation Effectiveness (SWM Rules, 2026):",
                options=[40, 52, 60, 75, 80],
                value=60,
                format_func=lambda x: f"{x}%",
            )
            inc_carbon = st.checkbox("Include Optional Verified Carbon Credit Upside (₹850/tCO2e)", value=False)

            capex_a = 878.80
            opex_y1_a = 214.58
            eff = seg_slider / 100.0
            org_t = 120.0 * 0.52 * eff
            dry_t = 120.0 * 0.28 * eff
            rej_t = 120.0 - (org_t + dry_t)
            rev_y1 = (org_t * 38.0 * 54.0 * 365 + dry_t * 4800.0 * 365 + 2.5 * 14000.0 * 365) / 100000.0
            rej_y1 = (rej_t * 1150.0 * 365) / 100000.0
            carb_y1 = ((org_t * 0.42 + dry_t * 0.65) * 850.0 * 365) / 100000.0 if inc_carbon else 0.0
            ncf_y1 = rev_y1 - opex_y1_a - rej_y1 + carb_y1
            cfs = [-capex_a] + [ncf_y1 * (1.05 ** t) for t in range(5)]
            npv_val = sum(cf / (1.10 ** t) for t, cf in enumerate(cfs))

            m1, m2, m3 = st.columns(3)
            m1.metric("Initial CAPEX", f"₹{capex_a:.2f}L", "Bio-CNG + MRF")
            m2.metric("Yr-1 Net Cash Flow", f"₹{ncf_y1:.2f}L", f"Rev ₹{rev_y1:.1f}L")
            m3.metric("5-Yr NPV @ 10%", f"₹{npv_val:,.2f}L", "Viable" if npv_val > 0 else "Below Break-Even")

            comp_table = pd.DataFrame([
                {"Scenario": "Pathway A: Bio-CNG (40% Worst Case)", "CAPEX (₹L)": 878.80, "Yr-1 Net CF (₹L)": -6.93, "5-Yr NPV @10% (₹L)": -907.57, "IRR": "Negative", "Payback": "> 5.00 yrs"},
                {"Scenario": "Pathway A: Bio-CNG (60% Base Case)", "CAPEX (₹L)": 878.80, "Yr-1 Net CF (₹L)": 284.87, "5-Yr NPV @10% (₹L)": 303.57, "IRR": "22.3%", "Payback": "2.94 yrs"},
                {"Scenario": "Pathway A: Bio-CNG (60% + Carbon)", "CAPEX (₹L)": 878.80, "Yr-1 Net CF (₹L)": 374.31, "5-Yr NPV @10% (₹L)": 674.80, "IRR": "35.8%", "Payback": "2.27 yrs"},
                {"Scenario": "Pathway A: Bio-CNG (75% Target)", "CAPEX (₹L)": 878.80, "Yr-1 Net CF (₹L)": 503.72, "5-Yr NPV @10% (₹L)": 1211.92, "IRR": "53.8%", "Payback": "1.71 yrs"},
                {"Scenario": "Pathway A: Bio-CNG (80% Best Case)", "CAPEX (₹L)": 878.80, "Yr-1 Net CF (₹L)": 576.67, "5-Yr NPV @10% (₹L)": 1514.71, "IRR": "63.4%", "Payback": "1.50 yrs"},
                {"Scenario": "Pathway B: Composting Only (60% Base)", "CAPEX (₹L)": 598.80, "Yr-1 Net CF (₹L)": 140.81, "5-Yr NPV @10% (₹L)": -14.38, "IRR": "9.1%", "Payback": "3.95 yrs"},
            ])
            st.dataframe(comp_table, use_container_width=True, hide_index=True)
        with col_f2:
            img_fin = resolve_asset("charts", "fin_pathway_sensitivity.png")
            if img_fin:
                st.image(img_fin, caption="Five-Year NPV Sensitivity & Mutually Exclusive Organic Pathways", use_container_width=True)

    with gtp_sub3:
        st.markdown("#### Failure Mode & Effects Analysis (FMEA) Risk Register (Ordinal 1–10 Scale)")
        fmea_df = pd.DataFrame([
            {"ID": "R-01", "Failure Mode": "Industrial Toxic Plume Leak", "Init (S×O×D)": "10×4×4", "Init RPN": 160, "Control Mechanism": "Directional plume geofencing, HazMat override & XAI log", "Res (S×O×D)": "8×4×2", "Res RPN": 64},
            {"ID": "R-02", "Failure Mode": "Poor Source Segregation (<45%)", "Init (S×O×D)": "8×7×4", "Init RPN": 224, "Control Mechanism": "BWG rebates, informal sorter co-ops & reject penalties", "Res (S×O×D)": "8×4×3", "Res RPN": 96},
            {"ID": "R-03", "Failure Mode": "Monsoon Collector Waterlogging", "Init (S×O×D)": "7×6×4", "Init RPN": 168, "Control Mechanism": "Model C multi-constraint rerouting via arterials", "Res (S×O×D)": "7×4×2", "Res RPN": 56},
            {"ID": "R-04", "Failure Mode": "Recovery Hub Capacity Breach", "Init (S×O×D)": "7×6×3", "Init RPN": 126, "Control Mechanism": "Stream-segregated remaining capacity caps & triage", "Res (S×O×D)": "7×3×2", "Res RPN": 42},
            {"ID": "R-05", "Failure Mode": "Smart-Bin Sensor Dropout", "Init (S×O×D)": "6×5×5", "Init RPN": 150, "Control Mechanism": "Sensor health flags, median imputation & fallback sweep", "Res (S×O×D)": "6×5×2", "Res RPN": 60},
            {"ID": "R-06", "Failure Mode": "Informal Worker Displacement", "Init (S×O×D)": "8×5×6", "Init RPN": 240, "Control Mechanism": "ULB registration, digital weighing, PPE & MRF contracts", "Res (S×O×D)": "8×3×3", "Res RPN": 72},
            {"ID": "R-07", "Failure Mode": "Compactor Fleet Breakdown", "Init (S×O×D)": "8×4×4", "Init RPN": 128, "Control Mechanism": "Reserve fleet buffer & ML risk-ranked dispatch", "Res (S×O×D)": "8×2×4", "Res RPN": 64},
        ])
        st.dataframe(fmea_df, use_container_width=True, hide_index=True)

        st.markdown("#### Stakeholder Governance & Informal-Sector Integration Matrix")
        stake_df = pd.DataFrame([
            {"Stakeholder": "Municipal Administration (ULB)", "Mandate": "SWM Rules 2026 compliance & budget oversight", "Governance Mechanism": "Control Tower KPI dashboard + XAI decision audit trail", "Target KPI": "100% traceable dispatch logs"},
            {"Stakeholder": "Sanitation Workers & Drivers", "Mandate": "Daily collection & route safety", "Governance Mechanism": "Turn-by-turn HUD guidance + automated plume/flood lockouts", "Target KPI": "0 corridor safety violations"},
            {"Stakeholder": "Informal Waste Pickers & Co-ops", "Mandate": "Livelihood security & dry/e-waste sorting", "Governance Mechanism": "ULB registration, MRF sorting contracts, UPI payouts & PPE", "Target KPI": ">=80% sorter onboarding"},
            {"Stakeholder": "Citizens & Bulk Generators", "Mandate": "Four-stream source segregation", "Governance Mechanism": "Tiered property/tipping rebates & bin fill transparency", "Target KPI": ">=60–75% source segregation"},
            {"Stakeholder": "Authorised PROs & Bio-CNG Buyers", "Mandate": "Clean feedstock & chain-of-custody", "Governance Mechanism": "Stream-segregated hub routing (Ghatkesar & Keesara) + SLAs", "Target KPI": ">=85% plant utilisation"},
        ])
        st.dataframe(stake_df, use_container_width=True, hide_index=True)

# ==============================================================================
# PERSISTENT MUNICIPAL FOOTER
# ==============================================================================
st.markdown(
    """
    <div class="author-footer">
        ♻️ <b>Malkajgiri Municipal Corporation — Smart Circular Recovery &amp; HazMat Control Tower</b> •
        Designed by <span style="color:#B45309; font-weight:700;">Karanam Akhil</span> (Roll No.: <b>25LS4005</b>) &amp;
        <span style="color:#B45309; font-weight:700;">Kumar Shikar</span> (Roll No.: <b>25LS4006</b>) •
        MBA (Logistics &amp; Supply Chain Management), Gati Shakti Vishwavidyalaya •
        District Spatial Twin (~1,008 km²) • Bio-WtE, E-Waste MRF &amp; Bhopal-Style Contingency Engine
    </div>
    """,
    unsafe_allow_html=True,
)
