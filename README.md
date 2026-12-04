# AI-Powered Loan Default Prediction System

**Live demo:** https://loan-default-prediction-him.streamlit.app

![Python](https://img.shields.io/badge/Python-3.x-blue) ![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green) ![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-orange) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-red)

## Project Overview
An end-to-end machine learning system that predicts whether a loan applicant will default, assigns a risk score, and explains the prediction using SHAP (Explainable AI). Designed to support data-driven loan approval decisions in banking and fintech, where a model's output alone isn't enough — the *reason* behind a rejection matters just as much as the prediction itself.

---<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/4c792a58-6b88-487d-b041-134921aa5861" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/ee870761-0115-487a-8822-c0019f541caf" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/cccc2901-b12b-4038-b6d7-f7196378f828" />


## Objectives
- Predict loan default risk from applicant data
- Compare multiple ML models and select the best
- Apply hyperparameter tuning for optimal performance
- Use SHAP values to explain model predictions transparently
- Build a risk scoring system (Low / Medium / High Risk)

---

## Dataset
- **Source:** Loan Prediction Dataset (publicly available)
- **Records:** 614 applicants | 13 raw features
- **Target:** Loan_Status (Approved / Rejected)
- **Features:** Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area

---

## Project Architecture

**How data flows through the system, end to end:**

```
┌───────────────────────────────┐
│      Raw Applicant Data       │
└───────────────────────────────┘
  → 614 records x 13 features (Loan Prediction dataset)
               │
               ▼
┌───────────────────────────────┐
│         Preprocessing         │
└───────────────────────────────┘
  → Fill missing values (mode/median) + label-encode categoricals
               │
               ▼
┌───────────────────────────────┐
│      Feature Engineering      │
└───────────────────────────────┘
  → Total_Income, Income_to_Loan_Ratio, Log transforms
               │
               ▼
┌───────────────────────────────┐
│  Train/Test Split + Scaling   │
└───────────────────────────────┘
  → 80/20 stratified split, StandardScaler for Logistic Regression
               │
               ▼
┌───────────────────────────────┐
│        Model Training         │
└───────────────────────────────┘
  → 4 models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
               │
               ▼
┌───────────────────────────────┐
│     Hyperparameter Tuning     │
└───────────────────────────────┘
  → GridSearchCV (5-fold CV) on XGBoost -> XGBoost (Tuned) = final model
               │
               ▼
┌───────────────────────────────┐
│          Evaluation           │
└───────────────────────────────┘
  → Confusion matrices, ROC-AUC curves, accuracy comparison
               │
               ▼
┌───────────────────────────────┐
│      SHAP Explainability      │
└───────────────────────────────┘
  → Per-feature contribution to each prediction - the 'why' behind the 'what'
               │
               ▼
┌───────────────────────────────┐
│         Risk Scoring          │
└───────────────────────────────┘
  → Each applicant bucketed into Low / Medium / High risk
               │
               ▼
┌───────────────────────────────┐
│  Single Applicant Prediction  │
└───────────────────────────────┘
  → Demo cell: feed in applicant details -> prediction + risk tier + explanation
```

**Why this order matters:** feature engineering is designed to mirror what would happen for a brand-new applicant at inference time (not just a one-off transformation on the training set). SHAP explainability is deliberately placed *after* the final model is chosen — explaining a tuned, production-candidate model is more meaningful than explaining an early draft.

**Project structure (files in this repo):**
```
loan-default-prediction/
├── loan_default_prediction.ipynb   ← full pipeline: EDA → risk scoring
├── app.py                          ← Streamlit web app (live predictions + SHAP)
├── README.md                       ← this file
├── requirements.txt                ← pip-installable dependencies
├── .gitignore                      ← excludes checkpoint/cache files
├── eda_loan.png                    ← exploratory data analysis charts
├── correlation_matrix.png          ← feature correlation heatmap
├── confusion_matrices.png          ← per-model confusion matrices
├── model_comparison.png            ← accuracy + AUC comparison
├── roc_curves.png                  ← ROC-AUC curves, all models
├── shap_importance.png             ← SHAP feature importance bar chart
├── shap_summary.png                ← SHAP impact-direction plot
├── xgb_feature_importance.png      ← XGBoost's built-in importance
└── risk_distribution.png           ← Low/Medium/High risk breakdown
```

---

## Project Pipeline (Quick View)

```
Data Loading → EDA → Preprocessing → Feature Engineering
→ Model Training → Hyperparameter Tuning → SHAP Explainability → Risk Scoring
```

---

## Data Preprocessing & Feature Engineering

**Handling missing values:**
- Categorical columns (Gender, Married, Dependents, Self_Employed, Loan_Amount_Term, Credit_History) → filled with the mode
- LoanAmount → filled with the median (more robust to outliers than mean)

**Engineered features:**
| Feature | Formula | Why |
|---|---|---|
| `Total_Income` | ApplicantIncome + CoapplicantIncome | Combined household earning power |
| `Income_to_Loan_Ratio` | Total_Income / LoanAmount | Affordability signal, not just raw income |
| `Log_LoanAmount` | log1p(LoanAmount) | Reduces skew from a few large loans |
| `Log_Total_Income` | log1p(Total_Income) | Reduces skew from high-income outliers |

**Encoding & scaling:**
- Categorical columns label-encoded, target mapped to binary (Y→1, N→0)
- Features standardized with `StandardScaler` (used for Logistic Regression; tree-based models trained on unscaled data since they don't need it)
- 80/20 stratified train-test split (`random_state=42`) to preserve class balance across splits

---

## Models Used

| Model | Type |
|---|---|
| Logistic Regression | Baseline (linear) |
| Random Forest | Ensemble (Bagging) |
| Gradient Boosting | Ensemble (Boosting) |
| XGBoost | Ensemble (Boosting) |
| XGBoost (Tuned) | Optimised Boosting ✅ Best |

## Hyperparameter Tuning

XGBoost was tuned using `GridSearchCV` with 5-fold cross-validation, optimizing for ROC-AUC (a better metric than accuracy here, since the dataset has a moderate class imbalance toward approvals):

```python
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2]
}
```

27 parameter combinations were evaluated (3×3×3), each validated across 5 folds — 135 total model fits — to find the configuration that generalizes best rather than just memorizing the training data.

---

## How the Model Works (Technical Explanation)

**Why gradient boosting, in plain terms:**
XGBoost doesn't build one big decision tree — it builds hundreds of small, weak trees *one after another*. Each new tree is trained specifically to correct the mistakes of all the trees before it. If the current ensemble is under-predicting default risk for a certain type of applicant, the next tree focuses its learning on exactly those cases. This "learn from your errors, repeatedly" approach is why boosted models often outperform a single decision tree or even a random forest on structured/tabular data like this loan dataset.

**Key hyperparameters and what they control:**
| Parameter | What it does | Trade-off |
|---|---|---|
| `n_estimators` | Number of trees built sequentially | More trees = more learning capacity, but risk of overfitting and slower training |
| `max_depth` | How many splits deep each tree can go | Deeper trees capture more complex patterns, but memorize noise more easily |
| `learning_rate` | How much each new tree's correction is "trusted" | Lower rate = more conservative, stable learning; needs more trees to compensate |

GridSearchCV tries every combination of these three parameters and picks the one with the best average ROC-AUC across 5 different train/validation splits — not just one split — so the chosen configuration is less likely to be a lucky fluke on one particular slice of data.

**Why ROC-AUC instead of accuracy for model selection:**
Accuracy just counts "how many did I get right," which can be misleading when one class (Approved) is more common than the other (Rejected) — a lazy model that always predicts "Approved" would still score high accuracy while being useless. ROC-AUC instead measures how well the model *ranks* applicants from lowest to highest risk across every possible decision threshold, which is what actually matters for a risk-scoring system where you want a reliable ordering, not just a single yes/no cutoff.

**How SHAP explains individual predictions:**
SHAP (SHapley Additive exPlanations) is based on game theory — it treats each feature (Credit_History, Income, etc.) like a "player" contributing to a "payout" (the model's prediction). For every single applicant, SHAP calculates exactly how much each feature pushed the prediction up (toward approval) or down (toward rejection), compared to the average prediction across all applicants. This is what makes the SHAP summary plot readable: each dot is one applicant, its color shows whether that feature's value was high or low for them, and its position shows whether that pushed their prediction up or down. That's how you get statements like *"this applicant's low Credit_History score was the single biggest reason their risk score is high"* instead of a black-box number with no explanation.

**Why SHAP matters beyond just accuracy:**
In lending, a purely accurate black-box model isn't enough — regulations (and basic fairness) require lenders to be able to explain *why* someone was rejected. SHAP turns "the model said no" into "the model said no primarily because of X, secondarily because of Y" — which is auditable, explainable to a loan officer, and defensible if challenged.

---

## Key Features

- **Feature Engineering** — Total Income, Income-to-Loan Ratio, Log transforms to reduce skew
- **Hyperparameter Tuning** — GridSearchCV with 5-fold cross-validation, optimized for ROC-AUC
- **Explainable AI** — SHAP summary and bar plots for model transparency, cross-validated against XGBoost's built-in feature importance
- **Risk Scoring System** — Low / Medium / High risk categories per applicant, enabling tiered manual review instead of a binary approve/reject
- **Single Applicant Prediction** — a demo cell that scores one applicant's data end-to-end, simulating how this would plug into a real approval workflow
- **Streamlit Web App** — interactive UI where anyone can enter applicant details and get a prediction, risk tier and per-applicant SHAP explanation
- **Full Visualisations** — EDA, Confusion Matrix, ROC-AUC, SHAP plots, all regenerated directly from code (not static screenshots)

---

## Tools & Technologies

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Web App | Streamlit |
| Environment | Jupyter Notebook |

---

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 86.18% | 0.819 |
| Random Forest | 85.37% | 0.847 |
| Gradient Boosting | 82.93% | 0.810 |
| XGBoost | 83.74% | 0.831 |
| **XGBoost (Tuned)** | **86.18%** | **~0.84** |

- **Credit_History dominates every explainability method** — SHAP importance, SHAP direction plot, and XGBoost's built-in feature importance all independently rank it #1, with ApplicantIncome and LoanAmount as secondary drivers. Agreement across three separate methods makes this a trustworthy finding, not a fluke of one technique.
- XGBoost (Tuned) was selected as the final model over Logistic Regression despite matching accuracy — its higher AUC means better-ranked probability estimates, which matters more than raw accuracy when the output feeds into a risk-tiering system rather than a single yes/no decision.
- Risk scoring system enables a tiered review pipeline (Low Risk → auto-approve, Medium Risk → manual review, High Risk → auto-reject) instead of forcing every application through manual review.

### Applicant Risk Distribution (on test set)
| Risk Category | Applicants |
|---|---|
| Low Risk — Approve | 57 |
| Medium Risk — Review | 37 |
| High Risk — Reject | 29 |

---

## Visuals

| | |
|---|---|
| **EDA Overview** — approval distribution, education, credit history, income & loan amount spread | `eda_loan.png` |
| **Feature Correlation Matrix** | `correlation_matrix.png` |
| **Confusion Matrix Comparison** (all 4 base models) | `confusion_matrices.png` |
| **Model Performance Summary** (accuracy + AUC bar charts) | `model_comparison.png` |
| **ROC-AUC Curve** (all models overlaid) | `roc_curves.png` |
| **SHAP Feature Importance** (bar chart) | `shap_importance.png` |
| **SHAP Summary** (impact direction per feature) | `shap_summary.png` |
| **XGBoost Built-in Feature Importance** | `xgb_feature_importance.png` |
| **Applicant Risk Distribution** | `risk_distribution.png` |

---

## How to Run

```bash
git clone https://github.com/YOUR-USERNAME/loan-default-prediction.git
cd loan-default-prediction
pip install -r requirements.txt
jupyter notebook loan_default_prediction.ipynb
```

### Run the Streamlit web app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. On first launch it trains the tuned XGBoost model (about 30 seconds), then caches it. Enter applicant details in the sidebar and click **Predict** to get the decision, approval probability, risk tier (Low / Medium / High) and a SHAP chart explaining that specific prediction.

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
shap
matplotlib
seaborn
jupyter
streamlit
```

---

## Business Value

- Reduces manual loan review time significantly
- Provides transparent, explainable rejection reasons (SHAP)
- Applicable to banks, NBFCs, fintech, and microfinance institutions

---

## Author

**Himanshu**
Master of Computer Applications (MCA) | GIET University, Gunupur
Skills: Python, Machine Learning, Data Analysis, Explainable AI

---

## Future Improvements

- Deploy the Streamlit app online (Streamlit Community Cloud)
- Connect to live applicant database
- Add real-time prediction API
- Experiment with Neural Networks
