"""
Explainability Module
=====================
SHAP-based model interpretability for the XGBoost churn model.
Generates summary, bar, and dependence plots to explain predictions.
"""

import shap
import matplotlib.pyplot as plt
import numpy as np
import os


def compute_shap_values(model, X_test, feature_names=None):
    """
    Compute SHAP values for the XGBoost model.
    
    Parameters
    ----------
    model : XGBClassifier
        Trained XGBoost model.
    X_test : array-like
        Test feature matrix.
    feature_names : list, optional
        Feature names for labeling.
    
    Returns
    -------
    shap.Explanation
        SHAP explanation object.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    
    if feature_names is not None:
        shap_values.feature_names = feature_names
    
    print(f"[SHAP] Computed SHAP values for {X_test.shape[0]} samples, "
          f"{X_test.shape[1]} features")
    
    return shap_values


def get_top_features(shap_values, top_n=10):
    """
    Get the top N most important features by mean |SHAP|.
    
    Returns
    -------
    list[tuple]
        List of (feature_name, mean_abs_shap) tuples.
    """
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    feature_names = shap_values.feature_names
    
    feature_importance = sorted(
        zip(feature_names, mean_abs_shap),
        key=lambda x: x[1],
        reverse=True
    )
    
    print(f"\n[SHAP] Top {top_n} Features by Mean |SHAP| Value:")
    print("-" * 50)
    for i, (name, val) in enumerate(feature_importance[:top_n], 1):
        print(f"  {i:2d}. {name:35s} {val:.4f}")
    print("-" * 50)
    
    return feature_importance[:top_n]


def plot_shap_summary(shap_values, X_test, output_dir):
    """Generate SHAP beeswarm summary plot."""
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, show=False, max_display=15)
    plt.title("SHAP Summary Plot — Feature Impact on Churn Prediction", 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'shap_summary_plot.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SHAP] Summary plot saved to {filepath}")


def plot_shap_bar(shap_values, output_dir):
    """Generate SHAP mean absolute value bar plot."""
    plt.figure(figsize=(12, 8))
    shap.plots.bar(shap_values, show=False, max_display=15)
    plt.title("SHAP Feature Importance — Mean |SHAP| Values", 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'shap_bar_plot.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SHAP] Bar plot saved to {filepath}")


def plot_shap_dependence(shap_values, X_test, feature_name, output_dir):
    """Generate SHAP dependence plot for a specific feature."""
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        feature_name, shap_values.values, X_test,
        feature_names=shap_values.feature_names,
        show=False
    )
    plt.title(f"SHAP Dependence Plot — {feature_name}", 
              fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    safe_name = feature_name.replace(' ', '_').replace('/', '_')
    filepath = os.path.join(output_dir, f'shap_dependence_{safe_name}.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SHAP] Dependence plot for '{feature_name}' saved to {filepath}")


def generate_shap_analysis(model, X_test, feature_names, output_dir):
    """
    Run the complete SHAP explainability analysis pipeline.
    
    Parameters
    ----------
    model : XGBClassifier
        Trained XGBoost model.
    X_test : array-like
        Test feature matrix.
    feature_names : list
        Feature names.
    output_dir : str
        Output directory for plots.
    
    Returns
    -------
    tuple
        (shap_values, top_features)
    """
    import pandas as pd
    
    print("\n" + "="*60)
    print(" SHAP EXPLAINABILITY ANALYSIS")
    print("="*60)
    
    # Convert to DataFrame with feature names for SHAP
    if not isinstance(X_test, pd.DataFrame):
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
    else:
        X_test_df = X_test
    
    # Compute SHAP values
    shap_values = compute_shap_values(model, X_test_df, feature_names)
    
    # Get top features
    top_features = get_top_features(shap_values)
    
    # Generate plots
    plot_shap_summary(shap_values, X_test_df, output_dir)
    plot_shap_bar(shap_values, output_dir)
    
    # Dependence plots for the top 2 drivers
    if len(top_features) >= 2:
        for feat_name, _ in top_features[:2]:
            plot_shap_dependence(shap_values, X_test_df, feat_name, output_dir)
    
    print(f"\n[SHAP] Analysis complete — all plots saved to {output_dir}")
    
    return shap_values, top_features
