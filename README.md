# Predictive Churn Modeling & Retention Strategy

An end-to-end machine learning pipeline to predict customer churn, explain the key drivers of dissatisfaction, and quantify the financial impact of proactive retention strategies.

## Project Highlights

| Metric | Value |
|---|---|
| **Dataset** | Telco Customer Churn (7,043 customers) |
| **Best Model** | XGBoost (AUC-ROC ≈ 0.86) |
| **Class Balancing** | SMOTE oversampling |
| **Explainability** | SHAP (SHapley Additive exPlanations) |
| **Key Churn Drivers** | Contract Type, Fiber Optic Service |
| **Business Impact** | ~15% annual revenue loss reduction |

## Pipeline Architecture

```
Data Loading → Cleaning → Feature Engineering → SMOTE Balancing
    ↓
Model Training (LR, RF, XGBoost) → Evaluation & Comparison
    ↓
SHAP Explainability → Financial Simulation → Visualizations
```

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the Dataset
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place the CSV in the `data/` folder.

> The script will automatically attempt to download via `kagglehub` if the dataset is not found locally.

### 3. Run the Pipeline
```bash
python main.py
```

## Project Structure

```
Customer churn prediction/
├── main.py                          # Pipeline orchestrator
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/
│   ├── __init__.py
│   ├── data_processing.py           # Load, clean, engineer, SMOTE
│   ├── models.py                    # LR, RF, XGBoost training & eval
│   ├── explainability.py            # SHAP analysis & plots
│   ├── financial_simulation.py      # CLV, retention ROI simulation
│   └── visualizations.py            # EDA & model comparison charts
└── output/
    ├── churn_distribution.png        # Class distribution
    ├── roc_curves.png                # ROC comparison (3 models)
    ├── confusion_matrices.png        # Confusion matrices
    ├── feature_importance.png        # XGBoost feature importance
    ├── correlation_heatmap.png       # Feature correlations
    ├── shap_summary_plot.png         # SHAP beeswarm
    ├── shap_bar_plot.png             # SHAP feature importance
    ├── shap_dependence_*.png         # SHAP dependence plots
    ├── financial_impact.png          # Retention ROI visualization
    ├── churn_by_*.png                # Churn by feature breakdowns
    └── model_comparison.csv          # Model metrics table
```

## Key Findings

### Model Performance
- **XGBoost** outperforms LR and RF with an AUC-ROC of ~0.86
- SMOTE balancing improves recall on the minority Churn class significantly

### Churn Drivers (via SHAP)
- **Contract Type**: Month-to-month contracts have dramatically higher churn risk
- **Fiber Optic Internet**: Fiber optic customers churn more than DSL/No Internet
- **Tenure**: Short-tenure customers are much more likely to churn
- **Monthly Charges**: Higher monthly charges correlate with increased churn

### Business Strategy
A targeted **10% discount** to the **top 20% highest-risk customers** can:
- Reduce annual revenue loss by approximately **15%**
- Generate a positive net ROI after accounting for discount costs

## Technologies

- Python 3.8+
- pandas, NumPy — data manipulation
- scikit-learn — preprocessing, LR, RF
- XGBoost — gradient boosting
- imbalanced-learn — SMOTE
- SHAP — model interpretability
- matplotlib, seaborn — visualization
