"""
AI-Powered Loan Default Prediction System - Streamlit App
Run with:  streamlit run app.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier

DATA_URL = (
    "https://raw.githubusercontent.com/shrikant-temburwar/"
    "Loan-Prediction-Dataset/master/train.csv"
)
LOCAL_DATA = "train.csv"  # optional: put the dataset next to app.py to work offline

# Same encoding the notebook's LabelEncoder produced (alphabetical order)
GENDER = {"Female": 0, "Male": 1}
MARRIED = {"No": 0, "Yes": 1}
DEPENDENTS = {"0": 0, "1": 1, "2": 2, "3+": 3}
EDUCATION = {"Graduate": 0, "Not Graduate": 1}
SELF_EMPLOYED = {"No": 0, "Yes": 1}
PROPERTY_AREA = {"Rural": 0, "Semiurban": 1, "Urban": 2}

st.set_page_config(page_title="Loan Default Prediction", page_icon="🏦", layout="wide")


# ----------------------------------------------------------------------
# 1. Data + model (runs once, then cached)
# ----------------------------------------------------------------------
def add_engineered_features(df):
    """Same feature engineering as the notebook."""
    df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["Income_to_Loan_Ratio"] = df["Total_Income"] / df["LoanAmount"]
    df["Log_LoanAmount"] = np.log1p(df["LoanAmount"])
    df["Log_Total_Income"] = np.log1p(df["Total_Income"])
    return df


@st.cache_data(show_spinner=False)
def load_data():
    source = LOCAL_DATA if os.path.exists(LOCAL_DATA) else DATA_URL
    return pd.read_csv(source)


@st.cache_resource(show_spinner=False)
def train_model():
    df = load_data().copy()
    df = df.drop(columns="Loan_ID")

    # Fill missing values (same as notebook)
    for col in ["Gender", "Married", "Dependents", "Self_Employed",
                "Loan_Amount_Term", "Credit_History"]:
        df[col] = df[col].fillna(df[col].mode()[0])
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

    df = add_engineered_features(df)

    # Encode categoricals (explicit maps so the app and the model always agree)
    df["Gender"] = df["Gender"].map(GENDER)
    df["Married"] = df["Married"].map(MARRIED)
    df["Dependents"] = df["Dependents"].map(DEPENDENTS)
    df["Education"] = df["Education"].map(EDUCATION)
    df["Self_Employed"] = df["Self_Employed"].map(SELF_EMPLOYED)
    df["Property_Area"] = df["Property_Area"].map(PROPERTY_AREA)
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    X = df.drop(columns="Loan_Status")
    y = df["Loan_Status"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
    }
    grid = GridSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
        param_grid, cv=5, scoring="roc_auc", n_jobs=1,  # n_jobs=1 keeps memory low on free hosting
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    metrics = {
        "accuracy": accuracy_score(y_test, model.predict(X_test)),
        "auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "best_params": grid.best_params_,
    }
    return model, feature_names, metrics


def risk_tier(prob):
    """Same thresholds as the notebook's risk scoring system."""
    if prob >= 0.80:
        return "Low Risk", "AUTO APPROVE", "success"
    if prob >= 0.50:
        return "Medium Risk", "MANUAL REVIEW", "warning"
    return "High Risk", "REJECT", "error"


# ----------------------------------------------------------------------
# 2. Page layout
# ----------------------------------------------------------------------
st.title("🏦 AI-Powered Loan Default Prediction")
st.caption("XGBoost (tuned) + SHAP explainability + Low / Medium / High risk scoring")

try:
    with st.spinner("Training the model for the first time (about 30 seconds)..."):
        model, feature_names, metrics = train_model()
except Exception as e:
    st.error(
        "Could not load the dataset or train the model. Check your internet "
        "connection, or download train.csv and place it next to app.py."
    )
    st.exception(e)
    st.stop()

# ---- Sidebar: applicant form ----
st.sidebar.header("Applicant Details")
gender = st.sidebar.selectbox("Gender", list(GENDER))
married = st.sidebar.selectbox("Married", list(MARRIED))
dependents = st.sidebar.selectbox("Dependents", list(DEPENDENTS))
education = st.sidebar.selectbox("Education", list(EDUCATION))
self_emp = st.sidebar.selectbox("Self Employed", list(SELF_EMPLOYED))
app_income = st.sidebar.number_input("Applicant Income (monthly)", 0, 200000, 5000, step=500)
co_income = st.sidebar.number_input("Co-applicant Income (monthly)", 0, 100000, 2000, step=500)
loan_amount = st.sidebar.number_input("Loan Amount (in thousands)", 1, 700, 150, step=10)
loan_term = st.sidebar.selectbox("Loan Term (months)", [360, 180, 480, 300, 240, 120, 84, 60, 36, 12], index=0)
credit = st.sidebar.selectbox("Credit History", ["Good (1)", "Bad (0)"])
area = st.sidebar.selectbox("Property Area", list(PROPERTY_AREA), index=2)
predict = st.sidebar.button("Predict", type="primary", use_container_width=True)

tab_predict, tab_model = st.tabs(["Prediction", "About the Model"])

# ---- Tab 1: prediction ----
with tab_predict:
    if not predict:
        st.info("Fill in the applicant details in the sidebar and click **Predict**.")
    else:
        applicant = {
            "Gender": GENDER[gender],
            "Married": MARRIED[married],
            "Dependents": DEPENDENTS[dependents],
            "Education": EDUCATION[education],
            "Self_Employed": SELF_EMPLOYED[self_emp],
            "ApplicantIncome": app_income,
            "CoapplicantIncome": co_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": 1 if credit.startswith("Good") else 0,
            "Property_Area": PROPERTY_AREA[area],
        }
        applicant_df = add_engineered_features(pd.DataFrame([applicant]))[feature_names]

        prob = float(model.predict_proba(applicant_df)[0][1])
        decision = "APPROVED" if prob >= 0.5 else "REJECTED"
        tier, action, level = risk_tier(prob)

        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", decision)
        c2.metric("Approval Probability", f"{prob * 100:.1f}%")
        c3.metric("Risk Category", tier)
        getattr(st, level)(f"Recommended action: **{action}**")

        # SHAP explanation for this one applicant
        st.subheader("Why did the model decide this?")
        # XGBoost's built-in TreeSHAP values (same SHAP values, no heavy extra library)
        dmat = xgb.DMatrix(applicant_df)
        shap_vals = model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]
        contrib = (
            pd.Series(shap_vals, index=feature_names)
            .reindex(pd.Series(shap_vals, index=feature_names).abs().sort_values(ascending=False).index)
            .head(8)[::-1]
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(contrib.index, contrib.values,
                color=["#1E8449" if v > 0 else "#C0392B" for v in contrib.values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Impact on approval  (green = pushes toward approval, red = toward rejection)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ---- Tab 2: model info ----
with tab_model:
    st.subheader("Final model: XGBoost (Tuned)")
    m1, m2 = st.columns(2)
    m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Test ROC-AUC", f"{metrics['auc']:.3f}")
    st.write("**Best hyperparameters (GridSearchCV, 5-fold, scored on ROC-AUC):**")
    st.json(metrics["best_params"])
    st.markdown(
        """
**Risk tiers**
- Approval probability ≥ 80%: Low Risk, auto approve
- 50% to 80%: Medium Risk, manual review
- Below 50%: High Risk, reject
"""
    )
