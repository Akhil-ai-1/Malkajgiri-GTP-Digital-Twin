"""
gtp_research_experiments.py (Version 1.1 - Fully Verified)
Reproducible computational experiments for the Medchal-Malkajgiri GTP Case Study.
Key V1.1 enhancements:
- Enforces feasible == True on both outbound and return legs before counting a trip
  or its tonnage as operationally collected; separately reports theoretical shortest-path
  distance/violations vs. operationally feasible collections for Model A.
- Enforces remaining stream-segregated facility capacity (GHK Bio-WtE 60t, KSR E-Waste
  MRF 35t, KSR HazMat/Bio-Hazard Bay 40t) before accepting deliveries.
- Separates infeasible paths (violations = NaN) from feasible routes in Exp 3 summaries.
- Explicitly logs 2,549 affected records = 5,098 total NaN cells (2,549 fill_pct +
  2,549 methane_voc_ppm) and documents Exact Tree-Path Attribution terminology.
"""

import heapq
import math
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

from malkajgiri_network_config import (
    FACILITY_STREAM_CAPS_T,
    FLEET_PROFILES,
    MALKAJGIRI_EDGES,
    MALKAJGIRI_NODES,
    compute_corridor_speed,
    get_assumptions_register,
)

warnings.filterwarnings("ignore")
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

for d in ["data", "results", "charts"]:
    os.makedirs(d, exist_ok=True)


def generate_enhanced_telemetry(n_rows: int = 100000, seed: int = 108) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    zone_type = rng.choice(
        ["Market Zone", "Industry Zone", "IT Zone", "Tech Zone", "Hospital Area"],
        size=n_rows, p=[0.24, 0.22, 0.20, 0.17, 0.17],
    )
    weather = rng.choice(
        ["Clear", "Summer Heatwave", "Monsoon Rain", "Heavy Storm"],
        size=n_rows, p=[0.44, 0.26, 0.18, 0.12],
    )
    shift_window = rng.choice(
        ["Morning Shift", "Afternoon Peak", "Night Dispatch"],
        size=n_rows, p=[0.40, 0.38, 0.22],
    )
    day_type = rng.choice(["Weekday", "Weekend"], size=n_rows, p=[0.71, 0.29])
    demand_regime = rng.choice(
        ["Normal", "Seasonal Peak", "Festival Surge"],
        size=n_rows, p=[0.72, 0.18, 0.10],
    )

    base_fill = rng.beta(2.4, 2.0, size=n_rows) * 100.0
    weekend_shift = np.where(
        (day_type == "Weekend") & (zone_type == "Market Zone"), 7.5,
        np.where((day_type == "Weekend") & (zone_type == "IT Zone"), -8.0, 0.0),
    )
    regime_shift = np.where(
        demand_regime == "Festival Surge", 11.0, np.where(demand_regime == "Seasonal Peak", 5.0, 0.0)
    )
    true_fill_pct = np.clip(base_fill + weekend_shift + regime_shift, 5.0, 99.5)

    fill_rate_pct_hr = np.where(
        zone_type == "Market Zone", rng.uniform(6.5, 16.0, n_rows),
        np.where(
            zone_type == "Hospital Area", rng.uniform(5.0, 12.5, n_rows),
            np.where(zone_type == "Industry Zone", rng.uniform(4.5, 11.5, n_rows), rng.uniform(3.0, 9.0, n_rows)),
        ),
    ) * np.where(demand_regime == "Festival Surge", 1.25, 1.0)

    organic_share = np.where(
        zone_type == "Market Zone", rng.uniform(0.58, 0.88, n_rows),
        np.where(zone_type == "Hospital Area", rng.uniform(0.28, 0.50, n_rows), rng.uniform(0.10, 0.35, n_rows)),
    )
    ewaste_share = np.where(
        zone_type == "IT Zone", rng.uniform(0.32, 0.65, n_rows),
        np.where(zone_type == "Tech Zone", rng.uniform(0.22, 0.48, n_rows), rng.uniform(0.02, 0.14, n_rows)),
    )
    toxic_bio_index = np.where(
        zone_type == "Industry Zone", rng.uniform(0.35, 0.92, n_rows),
        np.where(zone_type == "Hospital Area", rng.uniform(0.30, 0.85, n_rows), rng.uniform(0.02, 0.24, n_rows)),
    )

    ambient_temp_c = np.where(
        weather == "Summer Heatwave", rng.normal(41.5, 2.2, n_rows),
        np.where(weather == "Clear", rng.normal(33.0, 3.0, n_rows), rng.normal(26.5, 2.5, n_rows)),
    )
    true_methane_ppm = np.clip(
        18.0 + 185.0 * organic_share * (ambient_temp_c / 35.0) + 1.1 * true_fill_pct + rng.normal(0, 14, n_rows),
        10.0, 450.0,
    )
    contamination_ratio = np.clip(
        rng.beta(1.8, 5.0, n_rows)
        + np.where(zone_type == "Market Zone", 0.12, 0.04)
        + np.where(demand_regime == "Festival Surge", 0.06, 0.0),
        0.01, 0.85,
    )

    z_eff = np.select(
        [zone_type == "Market Zone", zone_type == "Industry Zone", zone_type == "Hospital Area", zone_type == "IT Zone"],
        [0.65, 0.70, 0.60, 0.20], default=0.10,
    )
    w_eff = np.select(
        [weather == "Heavy Storm", weather == "Summer Heatwave", weather == "Monsoon Rain"],
        [0.95, 0.85, 0.45], default=-0.30,
    )
    s_eff = np.select([shift_window == "Afternoon Peak", shift_window == "Night Dispatch"], [0.35, 0.20], default=-0.15)
    d_eff = np.where(demand_regime == "Festival Surge", 0.45, np.where(demand_regime == "Seasonal Peak", 0.20, 0.0))

    logit = (
        -3.15
        + 0.032 * (true_fill_pct - 55.0)
        + 0.11 * (fill_rate_pct_hr - 7.0)
        + 0.0085 * (true_methane_ppm - 110.0)
        + 1.95 * toxic_bio_index
        + 1.65 * contamination_ratio
        + z_eff + w_eff + s_eff + d_eff
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    critical_dispatch = rng.binomial(1, prob)

    # Inject sensor dropouts: 2,549 affected records -> 5,098 total NaN cells (2,549 fill_pct + 2,549 methane_voc_ppm)
    sensor_dropout_flag = rng.binomial(1, 0.025, size=n_rows)
    obs_fill = np.where(sensor_dropout_flag == 1, np.nan, np.round(true_fill_pct, 1))
    obs_methane = np.where(sensor_dropout_flag == 1, np.nan, np.round(true_methane_ppm, 1))

    df = pd.DataFrame({
        "zone_type": zone_type,
        "weather": weather,
        "shift_window": shift_window,
        "day_type": day_type,
        "demand_regime": demand_regime,
        "fill_pct": obs_fill,
        "fill_rate_pct_hr": np.round(fill_rate_pct_hr, 2),
        "organic_share": np.round(organic_share, 3),
        "ewaste_share": np.round(ewaste_share, 3),
        "toxic_bio_index": np.round(toxic_bio_index, 3),
        "methane_voc_ppm": obs_methane,
        "contamination_ratio": np.round(contamination_ratio, 3),
        "sensor_dropout_flag": sensor_dropout_flag,
        "critical_dispatch": critical_dispatch,
    })
    df.to_csv("data/malkajgiri_synthetic_telemetry_100k.csv", index=False)
    return df


def run_ml_and_explainability_experiments(df: pd.DataFrame, seed: int = 108):
    cat_cols = ["zone_type", "weather", "shift_window", "day_type", "demand_regime"]
    num_cols = [
        "fill_pct", "fill_rate_pct_hr", "organic_share", "ewaste_share",
        "toxic_bio_index", "methane_voc_ppm", "contamination_ratio", "sensor_dropout_flag",
    ]

    X = df[cat_cols + num_cols]
    y = df["critical_dispatch"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Random Forest (120 Trees)": RandomForestClassifier(n_estimators=120, max_depth=10, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=seed),
        "Logistic Regression (XAI)": LogisticRegression(max_iter=500, random_state=seed),
        "Decision Tree (CART)": DecisionTreeClassifier(max_depth=7, random_state=seed),
        "Support Vector Machine (Calibrated Linear)": CalibratedClassifierCV(
            LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=seed), cv=3
        ),
    }
    if HAS_XGB:
        models["XGBoost Classifier"] = XGBClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=1,
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    metrics_rows, cm_records, roc_records, fitted_pipes = [], {}, {}, {}

    for name, clf in models.items():
        t0 = time.time()
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc", "recall"], n_jobs=2)
        pipe.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 2)
        fitted_pipes[name] = pipe

        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, preds)
        cm_records[name] = cm
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        roc_records[name] = (fpr, tpr, auc_val)

        metrics_rows.append({
            "Model": name,
            "Train_Rows": len(X_train),
            "Test_Rows": len(X_test),
            "CV5_Recall_Mean": round(float(np.mean(cv_res["test_recall"])), 4),
            "CV5_F1_Mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "CV5_F1_Std": round(float(np.std(cv_res["test_f1"])), 4),
            "CV5_AUC_Mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Test_Precision": round(float(precision_score(y_test, preds)), 4),
            "Test_Recall_Hazard": round(float(recall_score(y_test, preds)), 4),
            "Test_F1": round(float(f1_score(y_test, preds)), 4),
            "Test_ROC_AUC": round(float(auc_val), 4),
            "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
            "Runtime_Sec": elapsed,
        })

    # Pre-declared selection rule: highest 5-Fold Training CV Hazard Recall, tie-broken by CV F1
    # (Reserves the untouched 20,000-row test set strictly for final out-of-sample evaluation)
    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by=["CV5_Recall_Mean", "CV5_F1_Mean"], ascending=[False, False]
    ).reset_index(drop=True)
    metrics_df.to_csv("results/exp1_ml_benchmark_comparison.csv", index=False)

    # Chart 1A: ROC Curves
    palette = ["#0066CC", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#06B6D4"]
    plt.figure(figsize=(8.5, 5.8), facecolor="white")
    for idx, (name, (fpr, tpr, auc_val)) in enumerate(roc_records.items()):
        plt.plot(fpr, tpr, lw=2.2, color=palette[idx % len(palette)], label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Random Baseline (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (Unnecessary Dispatch Alarms)", fontsize=10)
    plt.ylabel("True Positive Rate (Critical Hazard Recall)", fontsize=10)
    plt.title("Experiment 1: ROC Curves Across Classifiers (Untouched 20,000-Record Test Split)", fontsize=11.5, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig("charts/exp1_roc_curves.png", dpi=300, facecolor="white")
    plt.close()

    # Chart 1B: Confusion Matrices
    n_m = len(cm_records)
    cols_g = 3
    rows_g = math.ceil(n_m / cols_g)
    fig, axes = plt.subplots(rows_g, cols_g, figsize=(13, 4.2 * rows_g), facecolor="white")
    axes = np.array(axes).flatten()
    for idx, name in enumerate(metrics_df["Model"]):
        cm = cm_records[name]
        ax = axes[idx]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=9.5, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Normal", "Pred: Critical"], fontsize=8.5)
        ax.set_yticklabels(["Actual: Normal", "Actual: Critical"], fontsize=8.5)
        for r in range(2):
            for c in range(2):
                txt_col = "white" if cm[r, c] > cm.max() * 0.55 else "#0F172A"
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=txt_col, fontsize=10, fontweight="bold")
    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")
    plt.suptitle("Experiment 1: Confusion Matrices (Ordered by Hazard Recall & F1)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/exp1_confusion_matrices.png", dpi=300, facecolor="white")
    plt.close()

    # Experiment 2: Exact Tree-Path Feature Attribution (or SHAP if installed)
    tree_models = [
        m for m in metrics_df["Model"]
        if any(k in m for k in ["Gradient Boosting", "Random Forest", "XGBoost", "Decision Tree"])
    ]
    best_tree_name = tree_models[0]
    best_tree_pipe = fitted_pipes[best_tree_name]
    prep = best_tree_pipe.named_steps["prep"]
    clf_tree = best_tree_pipe.named_steps["clf"]
    feature_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]

    X_exp_raw = X_test.iloc[:1500].copy()
    X_exp_trans = prep.transform(X_exp_raw)
    if hasattr(X_exp_trans, "toarray"):
        X_exp_trans = X_exp_trans.toarray()

    def compute_tree_path_contributions(tree_model, X_mat):
        n_samples, n_feats = X_mat.shape
        contribs = np.zeros((n_samples, n_feats), dtype=float)
        # Support both single DecisionTreeClassifier (.tree_) and GradientBoostingClassifier (.estimators_)
        if hasattr(tree_model, "estimators_"):
            lr = getattr(tree_model, "learning_rate", 0.1)
            for stage in tree_model.estimators_:
                est = stage[0]
                t_ = est.tree_
                n_vals = t_.value[:, 0, 0]
                n_ind = est.decision_path(X_mat)
                for i in range(n_samples):
                    n_idx = n_ind.indices[n_ind.indptr[i]:n_ind.indptr[i + 1]]
                    for step in range(len(n_idx) - 1):
                        cn, nn = n_idx[step], n_idx[step + 1]
                        fi = t_.feature[cn]
                        if fi >= 0:
                            contribs[i, fi] += lr * (n_vals[nn] - n_vals[cn])
        else:
            t_ = tree_model.tree_
            n_vals = t_.value[:, 0, 1] / np.maximum(1.0, t_.value[:, 0, :].sum(axis=1))
            n_ind = tree_model.decision_path(X_mat)
            for i in range(n_samples):
                n_idx = n_ind.indices[n_ind.indptr[i]:n_ind.indptr[i + 1]]
                for step in range(len(n_idx) - 1):
                    cn, nn = n_idx[step], n_idx[step + 1]
                    fi = t_.feature[cn]
                    if fi >= 0:
                        contribs[i, fi] += (n_vals[nn] - n_vals[cn])
        return contribs

    if HAS_SHAP:
        explainer = shap.TreeExplainer(clf_tree)
        attr_vals = explainer.shap_values(X_exp_trans)
        if isinstance(attr_vals, list):
            attr_vals = attr_vals[1]
        elif attr_vals.ndim == 3:
            attr_vals = attr_vals[:, :, 1]
        method_label = "TreeSHAP Attribution"
        attr_unit = "Log-Odds Margin" if any(k in best_tree_name for k in ["Gradient Boosting", "XGBoost"]) else "Class-1 Probability Shift (TreeSHAP)"
    else:
        attr_vals = compute_tree_path_contributions(clf_tree, X_exp_trans)
        method_label = "Exact Tree-Path Feature Attribution (Saabas Decomposition)"
        attr_unit = "Log-Odds Margin Shift (Exact Ensemble Tree-Path Attribution)" if hasattr(clf_tree, "estimators_") else "Class-1 Probability Shift (Exact Tree-Path Attribution)"

    mean_abs_attr = np.abs(attr_vals).mean(axis=0)
    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Abs_Attribution": np.round(mean_abs_attr, 4),
        "Explainability_Method": method_label,
        "Attribution_Scale": attr_unit,
        "Selected_Model": best_tree_name,
    }).sort_values("Mean_Abs_Attribution", ascending=False)
    imp_df.to_csv("results/exp2_tree_path_feature_importance.csv", index=False)

    plt.figure(figsize=(9.2, 5.4), facecolor="white")
    top_imp = imp_df.head(12).iloc[::-1]
    plt.barh(top_imp["Feature"], top_imp["Mean_Abs_Attribution"], color="#0066CC")
    plt.xlabel(f"Mean |Attribution| ({attr_unit})", fontsize=9.5)
    plt.title(f"Experiment 2: Global Feature Attribution ({best_tree_name} — {method_label})", fontsize=10.5, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("charts/exp2_global_feature_attribution.png", dpi=300, facecolor="white")
    plt.close()

    probs_exp = best_tree_pipe.predict_proba(X_exp_raw)[:, 1]
    idx_low = int(np.argmin(probs_exp))
    idx_high = int(np.argmax(probs_exp))
    local_rows = []
    for label, ix in [("Normal_Low_Risk_Instance", idx_low), ("Adverse_High_Risk_Instance", idx_high)]:
        s_vec = attr_vals[ix]
        for f_i in np.argsort(np.abs(s_vec))[::-1][:8]:
            local_rows.append({
                "Instance_Type": label,
                "Selected_Model": best_tree_name,
                "Explainability_Method": method_label,
                "Attribution_Scale": attr_unit,
                "Predicted_Prob": round(float(probs_exp[ix]), 4),
                "Feature": feature_names[f_i],
                "Transformed_Value": round(float(X_exp_trans[ix, f_i]), 3),
                "Feature_Contribution": round(float(s_vec[f_i]), 4),
            })
    local_df = pd.DataFrame(local_rows)
    local_df.to_csv("results/exp2_tree_path_local_explanations.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="white")
    for ax_i, (label, title_str) in enumerate([
        ("Normal_Low_Risk_Instance", f"Normal Low-Risk Bin (Prob = {probs_exp[idx_low]:.3f})"),
        ("Adverse_High_Risk_Instance", f"Adverse High-Risk Bin (Prob = {probs_exp[idx_high]:.3f})"),
    ]):
        sub = local_df[local_df["Instance_Type"] == label].iloc[:6].iloc[::-1]
        cols_bar = ["#EF4444" if v > 0 else "#10B981" for v in sub["Feature_Contribution"]]
        axes[ax_i].barh(sub["Feature"], sub["Feature_Contribution"], color=cols_bar)
        axes[ax_i].axvline(0, color="#64748B", lw=1)
        axes[ax_i].set_title(title_str, fontsize=9.8, fontweight="bold")
        axes[ax_i].set_xlabel(attr_unit, fontsize=8.2)
        axes[ax_i].grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.suptitle(f"Experiment 2: Local Instance Explanations ({method_label})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/exp2_local_instance_explanations.png", dpi=300, facecolor="white")
    plt.close()

    return best_tree_pipe, best_tree_name, metrics_df


def build_scenario_network(
    ml_pipe: Pipeline,
    weather: str,
    shift_window: str,
    day_type: str,
    demand_regime: str,
    summer_heat_spike: bool,
    monsoon_waterlog: bool,
    emergency_active: bool,
    leak_origin_id: str = "BAL",
    wind_dir: str = "South-East (Toward Alwal & Malkajgiri)",
):
    wind_vectors = {
        "South-East (Toward Alwal & Malkajgiri)": (0.78, -0.62),
        "South (Toward Kukatpally & Balanagar)": (0.0, -1.0),
        "East (Toward Shamirpet & Kapra)": (1.0, 0.0),
        "North-East (Toward Medchal & Shamirpet)": (0.70, 0.70),
    }
    wx, wy = wind_vectors.get(wind_dir, (0.78, -0.62))
    leak_node = MALKAJGIRI_NODES[leak_origin_id]
    is_festival = demand_regime == "Festival Surge"

    enriched, ml_rows = {}, []
    nids = list(MALKAJGIRI_NODES.keys())

    for nid in nids:
        nd = MALKAJGIRI_NODES[nid]
        ztype = nd["zone"] if nd["zone"] in ("Market Zone", "Industry Zone", "IT Zone", "Tech Zone", "Hospital Area") else "Tech Zone"

        eff_fill = min(99.0, nd["fill_pct"] + (11.0 if (is_festival and nd["zone"] == "Market Zone") else 0.0))
        eff_rate = nd["fill_rate"] * (1.25 if (is_festival and nd["zone"] == "Market Zone") else 1.0)
        base_temp = 42.0 if (weather == "Summer Heatwave" or summer_heat_spike) else (33.5 if weather == "Clear" else 26.5)
        methane_ppm = round(18.0 + 190.0 * nd["organic"] * (base_temp / 35.0) + 1.15 * eff_fill, 1)

        plume_exposure = 0.0
        if emergency_active:
            dx = nd["x"] - leak_node["x"]
            dy = nd["y"] - leak_node["y"]
            dist = math.hypot(dx, dy)
            if dist < 0.1:
                plume_exposure = 1.0
            else:
                align = (dx * wx + dy * wy) / dist
                reach = 13.5 if align > 0.35 else 5.2
                if dist <= reach:
                    plume_exposure = round(max(0.15, 1.0 - (dist / reach) * 0.78), 2)

        eff_toxic = min(0.99, nd["toxic_bio"] + 0.55 * plume_exposure)
        eff_contam = min(0.90, nd["contamination"] + (0.06 if is_festival else 0.0))
        tons = round(nd["bin_capacity_t"] * (eff_fill / 100.0), 2)

        ml_rows.append({
            "zone_type": ztype, "weather": weather, "shift_window": shift_window,
            "day_type": day_type, "demand_regime": demand_regime,
            "fill_pct": eff_fill, "fill_rate_pct_hr": eff_rate,
            "organic_share": nd["organic"], "ewaste_share": nd["ewaste"],
            "toxic_bio_index": eff_toxic, "methane_voc_ppm": methane_ppm,
            "contamination_ratio": eff_contam, "sensor_dropout_flag": 0,
        })
        enriched[nid] = {
            **nd, "id": nid, "eff_fill": eff_fill, "eff_rate": eff_rate,
            "methane_ppm": methane_ppm, "plume_exposure": plume_exposure,
            "eff_toxic_bio": eff_toxic, "eff_contam": eff_contam, "current_tons": tons,
        }

    probs = ml_pipe.predict_proba(pd.DataFrame(ml_rows))[:, 1]
    for nid, p in zip(nids, probs):
        enriched[nid]["ml_risk"] = round(float(min(0.99, max(p, enriched[nid]["plume_exposure"]))), 3)

    adj = {nid: [] for nid in nids}
    for u, v, cname, rclass, width_m, speed_lim, cap_vph, base_traf in MALKAJGIRI_EDGES:
        n1, n2 = enriched[u], enriched[v]
        dist_km = math.hypot(n2["x"] - n1["x"], n2["y"] - n1["y"])
        edge_plume = max(n1["plume_exposure"], n2["plume_exposure"])
        plume_lockdown = bool(emergency_active and edge_plume >= 0.45)
        flooded = bool(monsoon_waterlog and rclass == "Market Collector")
        traf_mult = 1.25 if monsoon_waterlog else (1.18 if is_festival else 1.0)
        eff_traf = float(np.clip(base_traf * traf_mult, 0.08, 0.95))
        edge_risk = min(0.99, 0.45 * max(n1["ml_risk"], n2["ml_risk"]) + 0.55 * edge_plume + (0.25 if flooded else 0.0))

        rec = {
            "u": u, "v": v, "road_name": cname, "road_class": rclass,
            "dist_km": dist_km, "width_m": width_m, "speed_lim": speed_lim,
            "traffic": eff_traf, "edge_plume": edge_plume,
            "plume_lockdown": plume_lockdown, "flooded": flooded, "edge_risk": edge_risk,
        }
        for a, b in [(u, v), (v, u)]:
            e_dir = dict(rec)
            e_dir["from"], e_dir["to"] = a, b
            adj[a].append(e_dir)

    return enriched, adj


def solve_routing_model(adj: dict, enriched: dict, start: str, goal: str, profile: dict, model_mode: str, is_hazmat_rig: bool = False):
    pq = [(0.0, start, [start], [])]
    best_cost = {start: 0.0}

    while pq:
        cost, curr, path, edges_used = heapq.heappop(pq)
        if curr == goal:
            dist_km = sum(e["dist_km"] for e in edges_used)
            eta_min = 0.0
            violations = 0
            for e in edges_used:
                spd = compute_corridor_speed(e["speed_lim"], e["traffic"], profile["speed_mult"])
                sig_min = (enriched[e["to"]]["signal_s"] * profile["signal_mult"]) / 60.0
                eta_min += (e["dist_km"] / spd) * 60.0 + sig_min
                if e["flooded"] or e["width_m"] < profile["min_width_m"] or (e["plume_lockdown"] and not is_hazmat_rig):
                    violations += 1

            avg_risk = float(np.mean([e["edge_risk"] for e in edges_used])) * 100.0 if edges_used else 0.0
            max_plume = max([e["edge_plume"] for e in edges_used], default=0.0) * 100.0
            return {
                "path_found": True,
                "feasible": violations == 0,
                "violations": violations,
                "path": " -> ".join(path),
                "dist_km": round(dist_km, 2),
                "eta_min": round(eta_min, 1),
                "avg_risk_pct": round(avg_risk, 1),
                "max_plume_pct": round(max_plume, 1),
            }

        if cost > best_cost.get(curr, float("inf")):
            continue

        for e in adj[curr]:
            nxt = e["to"]
            if nxt in path:
                continue

            if model_mode == "Model_A_Shortest_Distance":
                step_cost = e["dist_km"]
            else:
                if e["flooded"] or e["width_m"] < profile["min_width_m"] or (e["plume_lockdown"] and not is_hazmat_rig):
                    continue
                spd = compute_corridor_speed(e["speed_lim"], e["traffic"], profile["speed_mult"])
                sig_min = (enriched[nxt]["signal_s"] * profile["signal_mult"]) / 60.0
                eta_min = (e["dist_km"] / spd) * 60.0 + sig_min

                if model_mode == "Model_B_Traffic_Aware":
                    step_cost = eta_min
                else:
                    hazard_pen = e["edge_risk"] * 6.0
                    plume_pen = e["edge_plume"] * profile["w_plume"] * 8.0
                    step_cost = profile["w_time"] * eta_min + profile["w_hazard"] * hazard_pen + plume_pen

            new_cost = cost + step_cost
            if new_cost < best_cost.get(nxt, float("inf")):
                best_cost[nxt] = new_cost
                heapq.heappush(pq, (new_cost, nxt, path + [nxt], edges_used + [e]))

    # Use np.nan for violations when NO_FEASIBLE_PATH so averages never mix -1 sentinels
    return {
        "path_found": False, "feasible": False, "violations": np.nan, "path": "NO_FEASIBLE_PATH",
        "dist_km": np.nan, "eta_min": np.nan, "avg_risk_pct": np.nan, "max_plume_pct": np.nan,
    }


def run_routing_and_scenario_experiments(ml_pipe: Pipeline):
    # Experiment 3: 3-Model Routing Comparison
    od_pairs = [
        ("MKG", "GHK", "Bio-Waste-to-Energy Compactor (Heavy)", False),
        ("BAL", "KSR", "Industrial Toxic & HazMat Containment Rig", True),
        ("KKP", "KSR", "E-Waste & Tech Recycling Van", False),
        ("UPL", "KSR", "Bio-Hazard & Odor Response Unit", True),
        ("MED", "GHK", "Bio-Waste-to-Energy Compactor (Heavy)", False),
    ]
    enriched_stress, adj_stress = build_scenario_network(
        ml_pipe, weather="Monsoon Rain", shift_window="Afternoon Peak",
        day_type="Weekday", demand_regime="Normal", summer_heat_spike=False,
        monsoon_waterlog=True, emergency_active=True, leak_origin_id="BAL",
    )

    route_rows = []
    for orig, dest, fleet_name, is_haz in od_pairs:
        prof = FLEET_PROFILES[fleet_name]
        for m_name in ["Model_A_Shortest_Distance", "Model_B_Traffic_Aware", "Model_C_Multi_Constraint"]:
            res = solve_routing_model(adj_stress, enriched_stress, orig, dest, prof, m_name, is_hazmat_rig=is_haz)
            route_rows.append({"Origin": orig, "Destination": dest, "Fleet_Class": fleet_name, "Routing_Model": m_name, **res})

    route_df = pd.DataFrame(route_rows)
    route_df.to_csv("results/exp3_routing_model_comparison.csv", index=False)

    # Separate summary table reporting path_found_count, strictly feasible_count, and feasible-only means
    exp3_summary_rows = []
    for m_name, grp in route_df.groupby("Routing_Model"):
        feas_sub = grp[grp["feasible"] == True]
        found_sub = grp[grp["path_found"] == True]
        exp3_summary_rows.append({
            "Routing_Model": m_name,
            "Total_OD_Pairs": len(grp),
            "Paths_Returned_Count": int(grp["path_found"].sum()),
            "Strictly_Feasible_Count": int(grp["feasible"].sum()),
            "Infeasible_or_Blocked_Count": int((~grp["feasible"]).sum()),
            "Total_Violations_Across_Returned_Paths": int(found_sub["violations"].fillna(0).sum()),
            "Feasible_Routes_Mean_Dist_km": round(float(feas_sub["dist_km"].mean()), 2) if len(feas_sub) else np.nan,
            "Feasible_Routes_Mean_ETA_min": round(float(feas_sub["eta_min"].mean()), 1) if len(feas_sub) else np.nan,
            "Feasible_Routes_Mean_Risk_Pct": round(float(feas_sub["avg_risk_pct"].mean()), 1) if len(feas_sub) else np.nan,
        })
    exp3_sum_df = pd.DataFrame(exp3_summary_rows)
    exp3_sum_df.to_csv("results/exp3_routing_feasible_summary.csv", index=False)

    # Chart 3: Strictly Feasible Count & Feasible-Only Mean Risk/ETA
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2), facecolor="white")
    labels_x = ["Model A\n(Shortest)", "Model B\n(Traffic)", "Model C\n(Multi-Const)"]
    ax[0].bar(labels_x, exp3_sum_df["Strictly_Feasible_Count"], color="#0066CC", width=0.52)
    ax[0].set_ylim(0, 5.5)
    ax[0].set_title("Strictly Feasible Routes (out of 5 OD)", fontsize=9.8, fontweight="bold")
    ax[0].grid(True, axis="y", linestyle=":", alpha=0.6)

    ax[1].bar(labels_x, exp3_sum_df["Feasible_Routes_Mean_ETA_min"], color="#10B981", width=0.52)
    ax[1].set_title("Feasible Routes: Mean ETA (min)", fontsize=9.8, fontweight="bold")
    ax[1].grid(True, axis="y", linestyle=":", alpha=0.6)

    ax[2].bar(labels_x, exp3_sum_df["Feasible_Routes_Mean_Risk_Pct"], color="#EF4444", width=0.52)
    ax[2].set_title("Feasible Routes: Mean Risk (%)", fontsize=9.8, fontweight="bold")
    ax[2].grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("Experiment 3: Strictly Feasible Routing Performance (Monsoon + Plume Stress)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("charts/exp3_routing_comparison.png", dpi=300, facecolor="white")
    plt.close()

    # Experiment 4: Four Controlled Scenarios with:
    # (a) Strict feasible == True enforcement on BOTH outbound & return trips before counting collected tonnage
    # (b) Separate reporting of theoretical constraint-violating baseline trips/distance
    # (c) Strict enforcement of remaining stream-segregated facility capacity (no over-capacity deliveries, no stream mixing)
    scenarios = [
        ("Scenario 1: Normal Weekday", "Clear", "Morning Shift", "Weekday", "Normal", False, False, False),
        ("Scenario 2: Monsoon Disruption", "Monsoon Rain", "Afternoon Peak", "Weekday", "Normal", False, True, False),
        ("Scenario 3: Festival Demand Surge", "Clear", "Afternoon Peak", "Weekday", "Festival Surge", False, False, False),
        ("Scenario 4: Industrial Toxic Leak", "Clear", "Afternoon Peak", "Weekday", "Normal", False, False, True),
    ]

    KM_PER_LITER = 3.5
    KG_CO2_PER_LITER = 2.68
    FLEET_AVAILABLE_T = 135.0

    scen_rows = []
    for s_name, wth, shf, dtype, dreg, h_spike, m_log, em_act in scenarios:
        enr, adj_s = build_scenario_network(ml_pipe, wth, shf, dtype, dreg, h_spike, m_log, em_act, leak_origin_id="BAL")
        service_nodes = [nd for nd in enr.values() if not nd["zone"].startswith("Recovery Hub")]
        total_demand_t = sum(nd["current_tons"] for nd in service_nodes)

        strategies = [
            ("1_Conventional_Baseline (All Nodes, Model A)", service_nodes, "Model_A_Shortest_Distance"),
            ("2_Digital_Twin_Equal_Service (All Nodes, Model C)", service_nodes, "Model_C_Multi_Constraint"),
            ("3_Digital_Twin_Predictive_Triage (Risk>=0.45, Model C)", [nd for nd in service_nodes if nd["ml_risk"] >= 0.45], "Model_C_Multi_Constraint"),
        ]

        for strat_name, target_nodes, mode in strategies:
            # Track remaining segregated capacity per stream independently
            rem_cap = dict(FACILITY_STREAM_CAPS_T)
            collected_t = 0.0
            feasible_rt_dist_km = 0.0
            feasible_rt_eta_min = 0.0
            theoretical_violating_dist_km = 0.0
            theoretical_violating_trips = 0
            violations_on_violating_trips = 0
            blocked_route_trips = 0
            blocked_capacity_trips = 0
            completed_feasible_trips = 0
            risk_vals = []

            if "Conventional_Baseline" in strat_name:
                ordered_nodes = sorted(target_nodes, key=lambda x: x["id"])  # Fixed static route/mandal schedule
            else:
                ordered_nodes = sorted(target_nodes, key=lambda x: x["ml_risk"], reverse=True)  # Predictive risk priority

            for nd in ordered_nodes:
                if collected_t + nd["current_tons"] > FLEET_AVAILABLE_T:
                    blocked_capacity_trips += 1
                    continue

                # Strict stream-to-facility segregation (never mix wet organic, e-waste, and hazardous/biomedical)
                if nd["zone"] == "Market Zone":
                    hub, stream_key, is_haz = "GHK", "GHK_BIO_WTE", False
                    fleet_key = "Bio-Waste-to-Energy Compactor (Heavy)"
                elif nd["zone"] in ("IT Zone", "Tech Zone"):
                    hub, stream_key, is_haz = "KSR", "KSR_EWASTE_MRF", False
                    fleet_key = "E-Waste & Tech Recycling Van"
                else:
                    # Industry Zone or Hospital Area -> Regulated HazMat / Bio-Hazard Containment Bay
                    hub, stream_key, is_haz = "KSR", "KSR_HAZMAT_BAY", True
                    fleet_key = "Industrial Toxic & HazMat Containment Rig" if nd["zone"] == "Industry Zone" else "Bio-Hazard & Odor Response Unit"

                # Enforce remaining destination stream capacity BEFORE dispatching/accepting delivery
                if nd["current_tons"] > rem_cap[stream_key]:
                    blocked_capacity_trips += 1
                    continue

                r_fwd = solve_routing_model(adj_s, enr, nd["id"], hub, FLEET_PROFILES[fleet_key], mode, is_hazmat_rig=is_haz)
                r_ret = solve_routing_model(adj_s, enr, hub, nd["id"], FLEET_PROFILES[fleet_key], mode, is_hazmat_rig=is_haz)

                # Case 1: No path exists at all (blocked by Model B/C hard constraints)
                if not r_fwd["path_found"] or not r_ret["path_found"]:
                    blocked_route_trips += 1
                    continue

                # Case 2: Model A returned a theoretical shortest path that violates road/flood/plume constraints
                if not (r_fwd["feasible"] and r_ret["feasible"]):
                    theoretical_violating_trips += 1
                    theoretical_violating_dist_km += (r_fwd["dist_km"] + r_ret["dist_km"])
                    violations_on_violating_trips += int(r_fwd["violations"] + r_ret["violations"])
                    continue

                # Case 3: Both outbound & return routes are strictly feasible AND destination stream has capacity
                completed_feasible_trips += 1
                collected_t += nd["current_tons"]
                rem_cap[stream_key] -= nd["current_tons"]
                feasible_rt_dist_km += (r_fwd["dist_km"] + r_ret["dist_km"])
                feasible_rt_eta_min += (r_fwd["eta_min"] + r_ret["eta_min"])
                risk_vals.append(r_fwd["avg_risk_pct"])

            fuel_l = feasible_rt_dist_km / KM_PER_LITER
            co2_kg = fuel_l * KG_CO2_PER_LITER
            unserved_t = max(0.0, total_demand_t - collected_t)
            service_cov_pct = (collected_t / total_demand_t) * 100.0 if total_demand_t > 0 else 0.0

            scen_rows.append({
                "Scenario": s_name,
                "Strategy": strat_name,
                "Targeted_Clusters": len(target_nodes),
                "Completed_Feasible_Trips": completed_feasible_trips,
                "Theoretical_Violating_Trips_Excluded": theoretical_violating_trips,
                "Blocked_By_Hard_Route_Constraints": blocked_route_trips,
                "Blocked_By_Facility_or_Fleet_Cap": blocked_capacity_trips,
                "Total_Demand_Tonnes": round(total_demand_t, 2),
                "Feasible_Collected_Tonnes": round(collected_t, 2),
                "Unserved_or_Deferred_Tonnes": round(unserved_t, 2),
                "Feasible_Service_Coverage_Pct": round(service_cov_pct, 1),
                "Fleet_Utilisation_Pct": round((collected_t / FLEET_AVAILABLE_T) * 100.0, 1),
                "Feasible_RoundTrip_Dist_km": round(feasible_rt_dist_km, 2),
                "Feasible_RoundTrip_ETA_min": round(feasible_rt_eta_min, 1),
                "Theoretical_Violating_Dist_km": round(theoretical_violating_dist_km, 2),
                "Constraint_Violations_On_Theoretical_Paths": violations_on_violating_trips,
                "Dist_per_Feasible_Tonne_km": round(feasible_rt_dist_km / max(1.0, collected_t), 2) if collected_t > 0 else np.nan,
                "Est_Feasible_Fuel_Litres": round(fuel_l, 1),
                "Est_Feasible_CO2_kg": round(co2_kg, 1),
                "Mean_Feasible_Corridor_Risk_Pct": round(float(np.mean(risk_vals)) if risk_vals else 0.0, 1),
                "GHK_BioWtE_Remaining_Cap_t": round(rem_cap["GHK_BIO_WTE"], 2),
                "KSR_EWaste_Remaining_Cap_t": round(rem_cap["KSR_EWASTE_MRF"], 2),
                "KSR_HazMat_Remaining_Cap_t": round(rem_cap["KSR_HAZMAT_BAY"], 2),
            })

    scen_df = pd.DataFrame(scen_rows)
    scen_df.to_csv("results/exp4_operational_scenarios_comparison.csv", index=False)

    # Circular Economy Sensitivity (SWM Rules 2026 four-stream segregation effectiveness)
    daily_msw_t = 120.0
    organic_frac, dry_recyclable_frac = 0.52, 0.28
    sens_rows = []
    for seg_eff in [0.40, 0.60, 0.75, 0.80]:
        clean_org_t = daily_msw_t * organic_frac * seg_eff
        clean_dry_t = daily_msw_t * dry_recyclable_frac * seg_eff
        reject_landfill_t = daily_msw_t - (clean_org_t + clean_dry_t)
        diversion_pct = ((clean_org_t + clean_dry_t) / daily_msw_t) * 100.0
        energy_kwh = clean_org_t * 480.0
        co2_avoided_kg = clean_org_t * 420.0 + clean_dry_t * 650.0
        reject_cost_inr = reject_landfill_t * 950.0
        sens_rows.append({
            "Simulated_Segregation_Effectiveness_Pct": int(seg_eff * 100),
            "Clean_Organic_Recovered_Tonnes_Day": round(clean_org_t, 2),
            "Clean_Dry_Recyclables_Tonnes_Day": round(clean_dry_t, 2),
            "Residual_Landfill_Rejects_Tonnes_Day": round(reject_landfill_t, 2),
            "Landfill_Diversion_Rate_Pct": round(diversion_pct, 1),
            "Bio_WtE_Electricity_Yield_kWh_Day": round(energy_kwh, 0),
            "Est_Avoided_Emissions_kg_CO2e_Day": round(co2_avoided_kg, 0),
            "Contamination_Reject_Cost_INR_Day": round(reject_cost_inr, 0),
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv("results/exp4_circular_segregation_sensitivity.csv", index=False)

    assump_df = get_assumptions_register()
    assump_df.to_csv("results/assumptions_register.csv", index=False)

    # Chart 4: Feasible Service Coverage (%) across Strategies & Scenarios
    piv_cov = scen_df.pivot(index="Scenario", columns="Strategy", values="Feasible_Service_Coverage_Pct")
    piv_cov.plot(kind="bar", figsize=(10.2, 4.8), color=["#94A3B8", "#0066CC", "#10B981"])
    plt.ylabel("Operationally Feasible Service Coverage (%)")
    plt.title("Experiment 4: Feasible Service Coverage After Route & Stream-Capacity Enforcement")
    plt.xticks(rotation=14, ha="right")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.legend(fontsize=8, frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig("charts/exp4_feasible_service_coverage.png", dpi=300, facecolor="white")
    plt.close()

    return route_df, exp3_sum_df, scen_df, sens_df


if __name__ == "__main__":
    df_tel = generate_enhanced_telemetry(n_rows=100000, seed=108)
    n_nan_rows = int(df_tel["sensor_dropout_flag"].sum())
    n_nan_cells = int(df_tel.isna().sum().sum())
    print(f"TELEMETRY_NAN_CHECK: affected_records={n_nan_rows}, total_nan_cells={n_nan_cells}")

    best_tree, best_name, m_df = run_ml_and_explainability_experiments(df_tel, seed=108)
    r_df, r_sum_df, s_df, c_df = run_routing_and_scenario_experiments(best_tree)
    print("EXP3_FEASIBLE_SUMMARY:")
    print(r_sum_df.to_string(index=False))
    print("EXP4_SCENARIO_SUMMARY:")
    print(s_df[["Scenario", "Strategy", "Completed_Feasible_Trips", "Theoretical_Violating_Trips_Excluded", "Blocked_By_Hard_Route_Constraints", "Blocked_By_Facility_or_Fleet_Cap", "Feasible_Collected_Tonnes", "Feasible_Service_Coverage_Pct", "Feasible_RoundTrip_Dist_km", "Feasible_RoundTrip_ETA_min", "Mean_Feasible_Corridor_Risk_Pct", "GHK_BioWtE_Remaining_Cap_t", "KSR_EWaste_Remaining_Cap_t", "KSR_HazMat_Remaining_Cap_t"]].to_string(index=False))
