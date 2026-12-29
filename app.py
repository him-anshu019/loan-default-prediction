"""AI-Powered Loan Default Prediction - run with: streamlit run app.py"""
import joblib, matplotlib.pyplot as plt, numpy as np, pandas as pd, streamlit as st, xgboost as xgb

st.set_page_config(page_title="Loan Default Prediction", page_icon="🏦", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

b = load()
model, cut, high, opts = b["model"], b["cut"], b["high"], b["options"]
COLS = b["num"] + b["cat"]

def tier(p):
    if p < cut: return "Low Risk", "AUTO APPROVE", "success"
    if p < high: return "Medium Risk", "MANUAL REVIEW", "warning"
    return "High Risk", "REJECT", "error"

st.title("🏦 AI-Powered Loan Default Prediction")
st.caption("XGBoost + SHAP explainability + Low / Medium / High risk scoring")

s = st.sidebar
s.header("Business & Loan Details")
pick = lambda label, c: s.selectbox(label, opts[c])
row = {
    "Term": s.number_input("Loan Term (months)", 1, 360, 84),
    "NoEmp": s.number_input("Number of Employees", 0, 10000, 5),
    "CreateJob": s.number_input("Jobs to be Created", 0, 5000, 0),
    "RetainedJob": s.number_input("Jobs Retained", 0, 5000, 0),
    "GrAppv": s.number_input("Loan Amount ($)", 1000, 6000000, 100000, step=5000),
}
pct = s.slider("SBA Guaranteed Share (%)", 0, 100, 75)
row["SBA_Appv"] = row["GrAppv"] * pct / 100
row["SBA_Portion"] = pct / 100
for label, c in [("Business Type", "NewExist"), ("Location", "UrbanRural"), ("Revolving Credit Line", "RevLineCr"),
                 ("LowDoc Program", "LowDoc"), ("Franchise", "IsFranchise"), ("Industry (NAICS code)", "Sector"), ("State", "State")]:
    row[c] = pick(label, c)
predict = s.button("Predict", type="primary", use_container_width=True)

tab_predict, tab_batch, tab_model = st.tabs(["Prediction", "Batch CSV", "About the Model"])

with tab_predict:
    if not predict:
        st.info("Fill in the details in the sidebar and click **Predict**.")
    else:
        X = pd.DataFrame([row])[COLS]
        p = float(model.predict_proba(X)[0, 1])
        name, action, level = tier(p)
        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", {"Low Risk": "APPROVE", "Medium Risk": "REVIEW", "High Risk": "REJECT"}[name])
        c2.metric("Default Probability", f"{p * 100:.1f}%")
        c3.metric("Risk Category", name)
        getattr(st, level)(f"Recommended action: **{action}**")

        st.subheader("Why did the model decide this?")
        names = model[:-1].get_feature_names_out()
        vals = model[-1].get_booster().predict(xgb.DMatrix(model[:-1].transform(X)), pred_contribs=True)[0][:-1]
        # join one-hot columns back into the original feature
        orig = [next(c for c in COLS if n.split("__")[1] == c or n.split("__")[1].startswith(c + "_")) for n in names]
        contrib = pd.Series(vals).groupby(orig).sum()
        contrib = contrib.loc[contrib.abs().sort_values(ascending=False).index].head(8)[::-1]
        for f, v in contrib[::-1].head(3).items():
            st.write(f"- **{f}** {'increased' if v > 0 else 'reduced'} the risk")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(contrib.index, contrib.values, color=["#C0392B" if v > 0 else "#1E8449" for v in contrib.values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Impact on default risk  (red = raises risk, green = lowers risk)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab_batch:
    st.write("Upload a CSV with these columns:")
    st.code(",".join(COLS))
    f = st.file_uploader("CSV file", type="csv")
    if f:
        d = pd.read_csv(f, dtype={c: str for c in b["cat"]})
        missing = [c for c in COLS if c not in d]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            d["Default_Probability"] = model.predict_proba(d[COLS])[:, 1].round(3)
            d["Risk"] = d.Default_Probability.map(lambda p: tier(p)[0])
            st.dataframe(d)
            st.download_button("Download results", d.to_csv(index=False), "scored.csv")

with tab_model:
    m = b["metrics"]
    st.subheader("Final model: XGBoost")
    for col, (label, v) in zip(st.columns(3), [("Test ROC-AUC", m["auc"]), ("Recall", m["recall"]), ("Precision", m["precision"])]):
        col.metric(label, f"{v:.3f}")
    st.markdown(f"""
**Risk tiers (default probability)**
- Below {cut:.0%}: Low Risk, auto approve
- {cut:.0%} to {high:.0%}: Medium Risk, manual review
- {high:.0%} and above: High Risk, reject

Trained on a 30,000-row sample of US SBA small business loans. For learning use only.
""")
