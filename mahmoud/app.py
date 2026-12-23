import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Loan Approval Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
            padding: 1.6rem 2rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .main-header p {
            margin: 0.4rem 0 0;
            color: #dbeafe;
            font-size: 0.98rem;
        }
        .decision-card-approved {
            background: #ecfdf5;
            border: 1px solid #10b981;
            border-left: 6px solid #059669;
            padding: 1.2rem 1.4rem;
            border-radius: 12px;
            color: #064e3b;
        }
        .decision-card-rejected {
            background: #fef2f2;
            border: 1px solid #ef4444;
            border-left: 6px solid #dc2626;
            padding: 1.2rem 1.4rem;
            border-radius: 12px;
            color: #7f1d1d;
        }
        .section-note {
            color: #64748b;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "loan_approval_dataset.csv"
MODEL_PATH = "loan_model_artifact.pkl"

FEATURE_COLS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

FEATURE_LABELS = {
    "no_of_dependents": "Dependents",
    "education": "Education",
    "self_employed": "Self Employed",
    "income_annum": "Annual Income",
    "loan_amount": "Loan Amount",
    "loan_term": "Loan Term (Yrs)",
    "cibil_score": "CIBIL Score",
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "luxury_assets_value": "Luxury Assets",
    "bank_asset_value": "Bank Assets",
}


def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].str.strip()

    if "residential_assets_value" in df.columns:
        df["residential_assets_value"] = df["residential_assets_value"].clip(lower=0)

    df["education"] = df["education"].map({"Graduate": 1, "Not Graduate": 0})
    df["self_employed"] = df["self_employed"].map({"Yes": 1, "No": 0})
    df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
    return df


@st.cache_resource
def build_or_load_artifact():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found: `{DATA_PATH}`")
        st.stop()

    df = load_and_clean_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    artifact = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
        },
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "importances": model.feature_importances_.tolist(),
        "dataset_summary": {
            "rows": int(len(df)),
            "approval_rate": float(y.mean()),
            "test_rows": int(len(X_test)),
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    return artifact


def plot_feature_importance(feature_cols, importances):
    order = np.argsort(importances)
    labels = [FEATURE_LABELS[feature_cols[i]] for i in order]
    values = np.array(importances)[order]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.barh(labels, values, color="#1d4ed8", edgecolor="none", height=0.65)
    ax.set_xlabel("Importance Score", fontsize=10)
    ax.set_title("Feature Importance (Random Forest)", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm):
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Rejected", "Approved"])
    ax.set_yticklabels(["Rejected", "Approved"])
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_title("Confusion Matrix", fontsize=12, fontweight="bold", pad=10)

    thresh = cm_arr.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm_arr[i, j] > thresh else "#0f172a"
            ax.text(j, i, f"{cm_arr[i, j]}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_roc_curve(fpr, tpr, auc_score):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(fpr, tpr, color="#0284c7", linewidth=2.4, label=f"ROC Curve (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.set_title("ROC-AUC Performance", fontsize=12, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_assets_breakdown(row_dict):
    categories = [
        "Residential",
        "Commercial",
        "Luxury",
        "Bank",
    ]
    values = [
        row_dict["residential_assets_value"],
        row_dict["commercial_assets_value"],
        row_dict["luxury_assets_value"],
        row_dict["bank_asset_value"],
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    colors = ["#0f172a", "#1d4ed8", "#0ea5e9", "#10b981"]
    bars = ax.bar(categories, values, color=colors, width=0.55)
    ax.set_ylabel("Value (USD)", fontsize=10)
    ax.set_title("Applicant Asset Portfolio Breakdown", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


artifact = build_or_load_artifact()
model = artifact["model"]
metrics = artifact["metrics"]
summary = artifact["dataset_summary"]

with st.sidebar:
    st.markdown("### Model Controls")
    decision_threshold = st.slider("Approval Probability Threshold", 0.10, 0.90, 0.50, 0.05)
    retrain_clicked = st.button("Retrain Model Artifact", use_container_width=True)
    if retrain_clicked:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.markdown("### Dataset Snapshot")
    st.write(f"**Records:** {summary['rows']:,}")
    st.write(f"**Holdout Size:** {summary['test_rows']:,}")
    st.write(f"**Base Approval Rate:** {summary['approval_rate']*100:.1f}%")

    if os.path.exists("eda_overview.png"):
        st.divider()
        st.markdown("### Saved EDA Visual")
        st.image("eda_overview.png", use_container_width=True)

st.markdown(
    """
    <div class="main-header">
        <h1>Loan Approval Intelligence</h1>
        <p>Automated credit underwriting simulator with explainable feature visuals and model diagnostics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
m2.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
m3.metric("Precision", f"{metrics['precision']:.3f}")
m4.metric("Recall", f"{metrics['recall']:.3f}")
m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

tab_predict, tab_diagnostics, tab_gallery = st.tabs(
    ["Applicant Scoring", "Model Diagnostics", "Visual Gallery"]
)

with tab_predict:
    with st.form("loan_application_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Profile & Credit")
            no_of_dependents = st.number_input("Dependents", min_value=0, max_value=10, value=2)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=720)

        with c2:
            st.subheader("Income & Loan Terms")
            income_annum = st.number_input("Annual Income", min_value=0, value=6500000, step=100000)
            loan_amount = st.number_input("Loan Amount", min_value=0, value=14000000, step=500000)
            loan_term = st.number_input("Loan Term (Years)", min_value=1, max_value=30, value=12)

        with c3:
            st.subheader("Asset Portfolio")
            residential_assets_value = st.number_input("Residential Assets", min_value=0, value=3500000, step=100000)
            commercial_assets_value = st.number_input("Commercial Assets", min_value=0, value=1500000, step=100000)
            luxury_assets_value = st.number_input("Luxury Assets", min_value=0, value=4500000, step=100000)
            bank_asset_value = st.number_input("Bank Assets", min_value=0, value=2800000, step=100000)

        submitted = st.form_submit_button("Evaluate Loan Application", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "no_of_dependents": no_of_dependents,
            "education": 1 if education == "Graduate" else 0,
            "self_employed": 1 if self_employed == "Yes" else 0,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets_value,
            "commercial_assets_value": commercial_assets_value,
            "luxury_assets_value": luxury_assets_value,
            "bank_asset_value": bank_asset_value,
        }
        input_df = pd.DataFrame([payload])[FEATURE_COLS]
        prob_approved = float(model.predict_proba(input_df)[0, 1])
        is_approved = prob_approved >= decision_threshold

        total_assets = (
            residential_assets_value
            + commercial_assets_value
            + luxury_assets_value
            + bank_asset_value
        )
        loan_to_income = (loan_amount / income_annum) if income_annum > 0 else 0.0

        st.divider()
        left_res, right_res = st.columns([1.25, 1])

        with left_res:
            if is_approved:
                st.markdown(
                    f"""
                    <div class="decision-card-approved">
                        <h3 style="margin:0;">APPROVED</h3>
                        <p style="margin:0.35rem 0 0;">
                            Approval Probability: <strong>{prob_approved*100:.2f}%</strong>
                            (Threshold: {decision_threshold*100:.0f}%)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="decision-card-rejected">
                        <h3 style="margin:0;">REJECTED</h3>
                        <p style="margin:0.35rem 0 0;">
                            Approval Probability: <strong>{prob_approved*100:.2f}%</strong>
                            (Threshold: {decision_threshold*100:.0f}%)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(prob_approved, text=f"Approval Confidence: {prob_approved*100:.2f}%")

            k1, k2 = st.columns(2)
            k1.metric("Total Assets", f"${total_assets:,.0f}")
            k2.metric("Loan-to-Income Ratio", f"{loan_to_income:.2f}x")

        with right_res:
            st.pyplot(plot_assets_breakdown(payload), use_container_width=True)

with tab_diagnostics:
    diag_top_l, diag_top_r = st.columns([1.2, 1])
    with diag_top_l:
        st.pyplot(
            plot_feature_importance(artifact["feature_cols"], artifact["importances"]),
            use_container_width=True,
        )
    with diag_top_r:
        st.pyplot(plot_confusion_matrix(artifact["confusion_matrix"]), use_container_width=True)

    diag_bot_l, diag_bot_r = st.columns([1, 1.2])
    with diag_bot_l:
        st.pyplot(
            plot_roc_curve(
                artifact["roc_curve"]["fpr"],
                artifact["roc_curve"]["tpr"],
                metrics["roc_auc"],
            ),
            use_container_width=True,
        )
    with diag_bot_r:
        st.subheader("Feature Importance Table")
        imp_df = pd.DataFrame(
            {
                "Feature": [FEATURE_LABELS[c] for c in artifact["feature_cols"]],
                "Importance": artifact["importances"],
            }
        ).sort_values("Importance", ascending=False)
        st.dataframe(imp_df, use_container_width=True, hide_index=True)

with tab_gallery:
    st.markdown("Render saved project images from your working directory (such as EDA charts or SHAP plots).")
    candidate_images = [
        "eda_overview.png",
        "shap_summary.png",
        "asset_distributions.png",
        "model_comparison.png",
    ]
    found_images = [img for img in candidate_images if os.path.exists(img)]

    uploaded_imgs = st.file_uploader(
        "Upload additional PNG/JPG charts to display",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    gallery_items = [(img, img) for img in found_images]
    if uploaded_imgs:
        for up in uploaded_imgs:
            gallery_items.append((up.name, up))

    if not gallery_items:
        st.info("No local chart images found yet. Upload PNG/JPG files above or save charts in the project folder.")
    else:
        cols = st.columns(2)
        for idx, (caption, source) in enumerate(gallery_items):
            with cols[idx % 2]:
                st.image(source, caption=caption, use_container_width=True)