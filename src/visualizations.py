"""
Visualizations Module
=====================
Generate comprehensive visualizations for data exploration,
model comparison, and results presentation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os


# Set global style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_churn_distribution(df, output_dir):
    """Plot churn class distribution with percentages."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Customer Churn Distribution', fontsize=16, fontweight='bold')
    
    # Bar chart
    ax1 = axes[0]
    churn_counts = df['Churn'].value_counts()
    colors = ['#27ae60', '#e74c3c']
    bars = ax1.bar(churn_counts.index, churn_counts.values, color=colors,
                   width=0.5, edgecolor='white', linewidth=1.5)
    for bar, count in zip(bars, churn_counts.values):
        pct = count / len(df) * 100
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + len(df)*0.005,
                 f'{count:,}\n({pct:.1f}%)', ha='center', va='bottom',
                 fontsize=12, fontweight='bold')
    ax1.set_xlabel('Churn Status', fontsize=12)
    ax1.set_ylabel('Number of Customers', fontsize=12)
    ax1.set_title('Count by Class', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, max(churn_counts.values) * 1.15)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Pie chart
    ax2 = axes[1]
    ax2.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90, explode=(0, 0.05),
            textprops={'fontsize': 12, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    ax2.set_title('Proportion', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'churn_distribution.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Churn distribution plot saved to {filepath}")


def plot_roc_curves(results_list, output_dir):
    """Overlay ROC curves for all models."""
    plt.figure(figsize=(10, 8))
    
    colors = ['#3498db', '#e67e22', '#e74c3c']
    
    for i, result in enumerate(results_list):
        plt.plot(result['fpr'], result['tpr'],
                 color=colors[i % len(colors)], linewidth=2.5,
                 label=f"{result['model_name']} (AUC = {result['auc_roc']:.4f})")
    
    # Diagonal reference line
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=1.5, label='Random Classifier')
    
    plt.xlabel('False Positive Rate', fontsize=13)
    plt.ylabel('True Positive Rate', fontsize=13)
    plt.title('ROC Curves — Model Comparison', fontsize=16, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11, framealpha=0.9)
    plt.grid(True, alpha=0.3)
    
    # Style
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'roc_curves.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] ROC curves plot saved to {filepath}")


def plot_feature_importance(model, feature_names, output_dir, top_n=15):
    """Plot XGBoost feature importance."""
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1][:top_n]
    
    plt.figure(figsize=(12, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, top_n))
    
    plt.barh(range(top_n), importance[indices][::-1], color=colors[::-1],
             edgecolor='white', linewidth=0.5)
    plt.yticks(range(top_n),
               [feature_names[i] for i in indices][::-1],
               fontsize=10)
    plt.xlabel('Feature Importance (Gain)', fontsize=12)
    plt.title('XGBoost Feature Importance — Top 15 Features',
              fontsize=14, fontweight='bold')
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Feature importance plot saved to {filepath}")


def plot_correlation_heatmap(X, feature_names, output_dir, top_n=20):
    """Plot correlation heatmap of top features."""
    if isinstance(X, pd.DataFrame):
        df_corr = X
    else:
        df_corr = pd.DataFrame(X, columns=feature_names)
    
    # Select top N features by variance for readability
    variances = df_corr.var().sort_values(ascending=False)
    top_features = variances.head(top_n).index.tolist()
    
    corr_matrix = df_corr[top_features].corr()
    
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, square=True,
                linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 7})
    
    plt.title(f'Feature Correlation Heatmap (Top {top_n} by Variance)',
              fontsize=14, fontweight='bold', pad=15)
    plt.xticks(fontsize=8, rotation=45, ha='right')
    plt.yticks(fontsize=8)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Correlation heatmap saved to {filepath}")


def plot_confusion_matrices(results_list, output_dir):
    """Plot confusion matrices for all models side by side."""
    n_models = len(results_list)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    fig.suptitle('Confusion Matrices — Model Comparison',
                 fontsize=16, fontweight='bold', y=1.02)
    
    if n_models == 1:
        axes = [axes]
    
    for ax, result in zip(axes, results_list):
        cm = result['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Churn', 'Churn'],
                    yticklabels=['No Churn', 'Churn'],
                    cbar=False, annot_kws={"size": 14, "fontweight": "bold"})
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('Actual', fontsize=11)
        ax.set_title(f"{result['model_name']}\nAUC = {result['auc_roc']:.4f}",
                     fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'confusion_matrices.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Confusion matrices saved to {filepath}")


def plot_churn_by_feature(df, feature, output_dir):
    """Plot churn rate by a categorical feature."""
    plt.figure(figsize=(10, 6))
    
    churn_rates = df.groupby(feature)['Churn'].apply(
        lambda x: (x == 'Yes').mean() * 100
    ).sort_values(ascending=False)
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(churn_rates)))
    
    bars = plt.bar(range(len(churn_rates)), churn_rates.values,
                   color=colors, edgecolor='white', linewidth=1)
    plt.xticks(range(len(churn_rates)), churn_rates.index, rotation=45, ha='right')
    
    for bar, val in zip(bars, churn_rates.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel(feature, fontsize=12)
    plt.ylabel('Churn Rate (%)', fontsize=12)
    plt.title(f'Churn Rate by {feature}', fontsize=14, fontweight='bold')
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    safe_name = feature.replace(' ', '_').lower()
    filepath = os.path.join(output_dir, f'churn_by_{safe_name}.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIZ] Churn by {feature} plot saved to {filepath}")


def generate_all_eda_plots(df, output_dir):
    """Generate all exploratory data analysis plots."""
    print("\n[VIZ] Generating EDA visualizations...")
    
    plot_churn_distribution(df, output_dir)
    
    # Key feature breakdowns
    for feature in ['Contract', 'InternetService', 'PaymentMethod', 'tenure_group']:
        if feature in df.columns:
            plot_churn_by_feature(df, feature, output_dir)
    
    print("[VIZ] EDA visualizations complete")
