# AI-Powered Loan Default Prediction System

**Live demo:** https://loan-default-prediction-him.streamlit.app

Predicts whether a US small business loan will be charged off (default), gives a Low / Medium / High risk tier and explains each prediction with SHAP.

## Dataset
[Should This Loan be Approved or Denied?](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) (Li, Mickel & Taylor, 2018). A stratified sample of 30,000 loans from 899,164. The data is not stored in this repository.

## Method
- Inputs limited to loan and business details; outcome columns (charge-off date and amount, balance) and disbursement columns are removed
- One scikit-learn `Pipeline` for encoding and the model
- Logistic Regression, Random Forest, Gradient Boosting and XGBoost compared; tuned XGBoost is used in the app with SHAP explanations
- Risk tiers: below 20% Low, 20% to 50% Medium, 50% and above High

## Results
<!--R-->
| Model | Accuracy | ROC-AUC | CV Accuracy |
|---|---|---|---|
| Logistic Regression | 84.98% | 0.8269 | 85.01% |
| Random Forest | 90.00% | 0.9128 | 90.37% |
| Gradient Boosting | 92.40% | 0.9396 | 92.82% |
| XGBoost | 92.90% | 0.9568 | 93.18% |

Tuned XGBoost at the 20% cut-off: recall 0.878, precision 0.672
<!--/R-->

## Charts
![EDA](eda_loan.png)
![Confusion matrix](confusion_matrices.png)
![SHAP summary](shap_summary.png)
![Correlation matrix](correlation_matrix.png)
![ROC curves](roc_curves.png)
![Model comparison](model_comparison.png)
![SHAP importance](shap_importance.png)
![Risk distribution](risk_distribution.png)
![Feature importance](xgb_feature_importance.png)

## How to Run
Download `SBAnational.csv` from the dataset link above into a `data/` folder, then run:
```bash
pip install -r requirements.txt
python make_sample.py
jupyter notebook loan_default_prediction.ipynb   # Run All
streamlit run app.py
```

## Limitations
- Old US small business data, so results do not apply to current or Indian personal loans
- `Term` may carry some information about the outcome; so scores may be optimistic
- A random split, not a time-based one, so real future performance may be lower

## Author
**Himanshu** — MCA, GIET University, Gunupur
