"""
Models Module
=============
Train, evaluate, and compare Logistic Regression, Random Forest, and XGBoost
classifiers for customer churn prediction.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_score, recall_score, f1_score, accuracy_score
)


def train_logistic_regression(X_train, y_train):
    """Train a Logistic Regression model with tuned hyperparameters."""
    model = LogisticRegression(
        C=0.5,
        penalty='l2',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("[MODEL] Logistic Regression trained successfully")
    return model


def train_random_forest(X_train, y_train):
    """Train a Random Forest classifier with tuned hyperparameters."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("[MODEL] Random Forest trained successfully")
    return model


def train_xgboost(X_train, y_train):
    """Train an XGBoost classifier with tuned hyperparameters."""
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=1,
        reg_alpha=0.5,
        reg_lambda=1.0,
        scale_pos_weight=1,  # SMOTE already balanced
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train, y_train)
    print("[MODEL] XGBoost trained successfully")
    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a trained model and return comprehensive metrics.
    
    Returns
    -------
    dict
        Dictionary containing all evaluation metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    auc_roc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    
    print(f"\n{'='*60}")
    print(f" {model_name} — Evaluation Results")
    print(f"{'='*60}")
    print(f" AUC-ROC:   {auc_roc:.4f}")
    print(f" Accuracy:  {accuracy:.4f}")
    print(f" Precision: {precision:.4f}")
    print(f" Recall:    {recall:.4f}")
    print(f" F1-Score:  {f1:.4f}")
    print(f"\n Confusion Matrix:")
    print(f"   TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"   FN={cm[1][0]}  TP={cm[1][1]}")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    
    return {
        'model_name': model_name,
        'model': model,
        'auc_roc': auc_roc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'fpr': fpr,
        'tpr': tpr,
        'y_pred': y_pred,
        'y_prob': y_prob
    }


def compare_models(results_list):
    """
    Create a comparison table of all model results.
    
    Parameters
    ----------
    results_list : list[dict]
        List of evaluation result dictionaries.
    
    Returns
    -------
    pd.DataFrame
        Comparison table sorted by AUC-ROC.
    """
    comparison_data = []
    for r in results_list:
        comparison_data.append({
            'Model': r['model_name'],
            'AUC-ROC': round(r['auc_roc'], 4),
            'Accuracy': round(r['accuracy'], 4),
            'Precision': round(r['precision'], 4),
            'Recall': round(r['recall'], 4),
            'F1-Score': round(r['f1'], 4)
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('AUC-ROC', ascending=False).reset_index(drop=True)
    
    print("\n" + "="*80)
    print(" MODEL COMPARISON (sorted by AUC-ROC)")
    print("="*80)
    print(comparison_df.to_string(index=False))
    print("="*80)
    
    best = comparison_df.iloc[0]
    print(f"\n[BEST MODEL] {best['Model']} with AUC-ROC = {best['AUC-ROC']}")
    
    return comparison_df
