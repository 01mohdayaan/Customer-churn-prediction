"""
Predictive Churn Modeling & Retention Strategy
===============================================

End-to-end ML pipeline that:
1. Loads & cleans the Telco Customer Churn dataset (Kaggle)
2. Engineers features and applies SMOTE for class balancing
3. Trains and compares Logistic Regression, Random Forest, and XGBoost
4. Uses SHAP to explain the key drivers of churn
5. Simulates the financial impact of a targeted retention strategy

Usage
-----
    python main.py

The dataset should be placed at: data/WA_Fn-UseC_-Telco-Customer-Churn.csv
You can download it from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Alternatively, the script will attempt to download it via kagglehub.
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import load_data, engineer_features, encode_and_scale, split_and_balance
from src.models import (
    train_logistic_regression, train_random_forest, train_xgboost,
    evaluate_model, compare_models
)
from src.explainability import generate_shap_analysis
from src.financial_simulation import (
    simulate_retention, print_financial_report, plot_financial_impact
)
from src.visualizations import (
    generate_all_eda_plots, plot_roc_curves, plot_feature_importance,
    plot_correlation_heatmap, plot_confusion_matrices
)


def find_or_download_data(data_dir):
    """
    Locate the Telco dataset or download it via kagglehub.
    
    Returns
    -------
    str
        Path to the CSV file.
    """
    # Check common file names
    possible_names = [
        'WA_Fn-UseC_-Telco-Customer-Churn.csv',
        'Telco-Customer-Churn.csv',
        'telco_churn.csv',
        'telco-customer-churn.csv',
    ]
    
    for name in possible_names:
        filepath = os.path.join(data_dir, name)
        if os.path.exists(filepath):
            print(f"[DATA] Found dataset at {filepath}")
            return filepath
    
    # Also check if any CSV exists in data_dir
    if os.path.exists(data_dir):
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        if csv_files:
            filepath = os.path.join(data_dir, csv_files[0])
            print(f"[DATA] Found CSV file at {filepath}")
            return filepath
    
    # Try downloading via kagglehub
    print("[DATA] Dataset not found locally. Attempting download via kagglehub...")
    try:
        import kagglehub
        path = kagglehub.dataset_download("blastchar/telco-customer-churn")
        print(f"[DATA] Downloaded dataset to {path}")
        
        # Find the CSV in the downloaded path
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith('.csv'):
                    src_path = os.path.join(root, file)
                    dst_path = os.path.join(data_dir, file)
                    
                    # Copy to our data directory
                    import shutil
                    os.makedirs(data_dir, exist_ok=True)
                    shutil.copy2(src_path, dst_path)
                    print(f"[DATA] Copied dataset to {dst_path}")
                    return dst_path
        
        raise FileNotFoundError("No CSV found in downloaded data")
        
    except ImportError:
        print("[ERROR] kagglehub not installed. Install with: pip install kagglehub")
        print("[ERROR] Or manually download the dataset from:")
        print("        https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print(f"        and place it in: {data_dir}")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to download dataset: {e}")
        print("[ERROR] Please manually download from:")
        print("        https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print(f"        and place it in: {data_dir}")
        sys.exit(1)


def main():
    """Run the complete churn prediction pipeline."""
    
    print("=" * 70)
    print("  PREDICTIVE CHURN MODELING & RETENTION STRATEGY")
    print("  End-to-End Machine Learning Pipeline")
    print("=" * 70)
    
    # ── Setup ──────────────────────────────────────────────────────────
    data_dir = os.path.join(PROJECT_ROOT, 'data')
    output_dir = os.path.join(PROJECT_ROOT, 'output')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # ── Step 1: Load & Clean Data ──────────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 1: DATA LOADING & CLEANING")
    print("-" * 70)
    
    data_path = find_or_download_data(data_dir)
    df_raw = pd.read_csv(data_path)  # Keep raw copy for financial simulation
    df = load_data(data_path)
    
    # ── Step 2: Feature Engineering ────────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 2: FEATURE ENGINEERING")
    print("-" * 70)
    
    df_engineered = engineer_features(df)
    
    # ── Step 3: Generate EDA Visualizations ────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 3: EXPLORATORY DATA ANALYSIS")
    print("-" * 70)
    
    generate_all_eda_plots(df_engineered, output_dir)
    
    # ── Step 4: Encode & Split ─────────────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 4: ENCODING, SCALING & SMOTE BALANCING")
    print("-" * 70)
    
    X, y, feature_names = encode_and_scale(df_engineered)
    X_train, X_test, y_train, y_test = split_and_balance(X, y)
    
    # Plot correlation heatmap on encoded features
    plot_correlation_heatmap(X, feature_names, output_dir)
    
    # ── Step 5: Train Models ───────────────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 5: MODEL TRAINING & EVALUATION")
    print("-" * 70)
    
    # Train all models
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)
    
    # Evaluate all models
    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    xgb_results = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    
    all_results = [lr_results, rf_results, xgb_results]
    
    # Model comparison
    comparison_df = compare_models(all_results)
    comparison_df.to_csv(os.path.join(output_dir, 'model_comparison.csv'), index=False)
    
    # Plot model comparison visuals
    plot_roc_curves(all_results, output_dir)
    plot_confusion_matrices(all_results, output_dir)
    plot_feature_importance(xgb_model, feature_names, output_dir)
    
    # ── Step 6: SHAP Explainability ────────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 6: MODEL EXPLAINABILITY (SHAP)")
    print("-" * 70)
    
    shap_values, top_features = generate_shap_analysis(
        xgb_model, X_test, feature_names, output_dir
    )
    
    # ── Step 7: Financial Simulation ───────────────────────────────────
    print("\n" + "-" * 70)
    print("  STEP 7: FINANCIAL IMPACT SIMULATION")
    print("-" * 70)
    
    # Use XGBoost (best model) for churn probabilities
    churn_probs = xgb_results['y_prob']
    
    financial_results = simulate_retention(
        df_raw, churn_probs,
        model_name="XGBoost",
        discount_rate=0.10,
        target_percentile=80
    )
    
    print_financial_report(financial_results)
    plot_financial_impact(financial_results, output_dir)
    
    # ── Summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  [OUTPUT] All outputs saved to: {output_dir}")
    print(f"  [OUTPUT] Generated visualizations:")
    
    output_files = sorted(os.listdir(output_dir))
    for f in output_files:
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"      - {f} ({size/1024:.1f} KB)")
    
    print(f"\n  [BEST MODEL] XGBoost (AUC-ROC = {xgb_results['auc_roc']:.4f})")
    print(f"  [DRIVERS]    Top Churn Drivers: {', '.join([f[0] for f in top_features[:3]])}")
    print(f"  [IMPACT]     Revenue Loss Reduction: {financial_results['pct_loss_reduction']:.1f}%")
    print(f"  [BENEFIT]    Estimated Annual Net Benefit: ${financial_results['estimated_full_base_benefit']:,.2f}")
    print("\n" + "=" * 70)
    
    return {
        'models': {'lr': lr_model, 'rf': rf_model, 'xgb': xgb_model},
        'results': all_results,
        'comparison': comparison_df,
        'shap_values': shap_values,
        'top_features': top_features,
        'financial_results': financial_results
    }


if __name__ == '__main__':
    main()
