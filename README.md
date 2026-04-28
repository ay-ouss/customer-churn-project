<div style='text-align:center;'>
    <h1 style='font-size:28px; font-weight:bold; margin-bottom:5px;'>Customer Churn Prediction</h1>
    <h3 style='font-weight:bold; margin-top:0;'>from 'Machine Learning' to profit optimization</h3>
</div>

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Executive summary</h5>
Most churn models answer the following question:

> 'Who is likely to leave?'

This project answers a more critical question:
> 'Who should be targeted to maximize profit?'

By combining machine learning with economic modeling, this project transforms churn prediction into a <b>decision-making system</b> that optimizes retention strategies based on Return on Investment (<b>ROI</b>).

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Business problem</h5>
Customer churn leads to significant revenue loss. However, retention campaigns are costly and cannot be applied to everyone.

This creates a fundamental trade-off: targeting too many customers leads to high costs; targeting too few customers leads to lost revenue. The challenge is <b>not prediction</b>—it is <b>optimal decision-making under constraints</b>—.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Solution approach</h5>
This project designs a full pipeline that:

- predicts churn probability;
- calibrates probabilities for reliability;
- converts predictions into financial outcomes;
- optimizes decision thresholds based on profit;
- quantifies uncertainty using simulation.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Key results</h5>

- [🏆] <b>Selected model</b>: Random Forest (<b>RF</b>)—calibrated—
- [🎯] <b>Recall</b>: ~99% of churners detected
- [💰] <b>Return on Investment</b> (<b>ROI</b>): +22.8%
- [📈] <b>Net profit</b> (test set): ~$14,500
- [⚠️] <b>Break-even retention rate</b>: ~15%

The model remains profitable even under conservative assumptions.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Key strategic decisions</h5>

1. <b>Recall prioritized over precision</b> | Missing a churner is significantly more costly than contacting a non-churner. Optimization was deliberately made for <b>profit</b>, and <b>F2-score</b> was also key.
2. <b>Conservative revenue assumption</b> | Customer Lifetime Value (<b>CLV</b>) is estimated over <b>24 months</b>, while actual median tenure is <b>38 months</b>. This ensures profitability is <b>underestimated rather than inflated</b>.
3. <b>Threshold different from 0.5</b> | The optimal threshold (~0.07) is derived from <b>profit maximization</b>, not statistical convention.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Advanced business analytics</h5>

- <b>Lift curve</b>: marketing efficiency
- <b>SHAP values</b>: model interpretability
- <b>Risk segmentation</b>: actionable strategy
- <b>Monte Carlo simulation</b>: profit uncertainty
- <b>Sensitivity analysis</b>: robustness under degraded performance
- <b>Population Stability Index</b> (<b>PSI</b>): production stability

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Project structure</h5>

churn-project/  
│  
├── dashboard/  
│   └── app.py  
│  
├── data/  
│   ├── raw/  
│   │   └── customer_churn_raw.csv  
│   └── processed/  
│       ├── customer_churn_cleaned.csv  
│       ├── customer_churn_processed.csv  
│       ├── X_test_final.parquet  
│       └── y_test_final.parquet  
│  
├── models/  
│   ├── selected_model.pkl  
│   └── selected_model_preprocessor.pkl  
│  
├── notebooks/  
│   ├── 01_business_understanding.ipynb  
│   ├── 02_eda.ipynb  
│   ├── 03_preprocessing_feature_engineering.ipynb  
│   ├── 04_modeling_and_evaluation.ipynb  
│   └── 05_business_impact_and_roi.ipynb  
│  
├── outputs/  
│   ├── figures/  
│   │   └── (visualisations, graphs, etc.)  
│   └── results/  
│       └── final_business_metrics.json  
│  
├── src/  
│   ├── __init__.py  
│   ├── drift.py  
│   ├── evaluation.py  
│   ├── predict.py  
│   ├── preprocessing.py  
│   └── train.py  
│  
├── venv/  
│  
├── .gitignore  
├── README.md  
└── requirements.txt

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Technical stack</h5>

- Python (Pandas, NumPy)
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib / Seaborn

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•From model to decision</h5>
This project demonstrates a shift from traditional machine learning (predict churn, accuracy, static threshold, deterministic output) to a decision-making engine (optimize profit, ROI, economic threshold, probabilistic simulation).

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•How to run?</h5>

```bash
git clone <your-repo>
cd <your-repo>
pip install -r requirements.txt
```

Run notebooks in order.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Key takeaway</h5>
'Machine Learning' alone does not create value. Value comes from <b>turning predictions into decisions under economic constraints</b>.

---

<h5 style='font-weight:bold; margin-top:0; margin-bottom:0'>•Author</h5>
Ayman Oussaid
LinkedIn: 