"""
Financial Simulation Module
============================
Simulates the business impact of proactive retention strategies.
Models CLV, targeted discount programs, and quantifies revenue impact.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def calculate_clv(monthly_charges, tenure, avg_lifespan_months=36, margin=0.7):
    """
    Estimate Customer Lifetime Value.
    
    Parameters
    ----------
    monthly_charges : array-like
        Monthly charges per customer.
    tenure : array-like
        Current tenure in months.
    avg_lifespan_months : int
        Average total customer lifespan (months).
    margin : float
        Profit margin on revenue.
    
    Returns
    -------
    np.ndarray
        Estimated CLV for each customer.
    """
    remaining_months = np.maximum(avg_lifespan_months - tenure, 0)
    clv = monthly_charges * remaining_months * margin
    return clv


def simulate_retention(df_original, churn_probabilities, model_name="XGBoost",
                       discount_rate=0.10, target_percentile=80):
    """
    Simulate a targeted retention strategy and quantify financial impact.
    
    Strategy: Offer a discount to the top N% highest-risk customers
    to prevent their churn.
    
    Parameters
    ----------
    df_original : pd.DataFrame
        Original (uncleaned) DataFrame with MonthlyCharges and tenure.
    churn_probabilities : np.ndarray
        Predicted churn probabilities for the test set.
    model_name : str
        Name of the model used for predictions.
    discount_rate : float
        Discount offered to at-risk customers (e.g. 0.10 = 10%).
    target_percentile : int
        Percentile threshold for targeting (e.g. 80 = top 20%).
    
    Returns
    -------
    dict
        Financial simulation results.
    """
    print("\n" + "="*60)
    print(" FINANCIAL IMPACT SIMULATION")
    print("="*60)
    
    # Use a subset matching test set size
    n_test = len(churn_probabilities)
    sim_df = df_original.tail(n_test).copy().reset_index(drop=True)
    
    # Ensure numeric types
    sim_df['MonthlyCharges'] = pd.to_numeric(sim_df['MonthlyCharges'], errors='coerce').fillna(0)
    sim_df['tenure'] = pd.to_numeric(sim_df['tenure'], errors='coerce').fillna(0)
    
    sim_df['churn_probability'] = churn_probabilities
    
    # Calculate CLV
    sim_df['CLV'] = calculate_clv(
        sim_df['MonthlyCharges'].values,
        sim_df['tenure'].values
    )
    
    # Annual revenue per customer
    sim_df['annual_revenue'] = sim_df['MonthlyCharges'] * 12
    
    # === Scenario 1: No Intervention (baseline) ===
    sim_df['expected_loss_no_action'] = sim_df['churn_probability'] * sim_df['annual_revenue']
    total_loss_no_action = sim_df['expected_loss_no_action'].sum()
    
    # === Scenario 2: Targeted Retention ===
    # Identify top 20% highest-risk customers
    risk_threshold = np.percentile(churn_probabilities, target_percentile)
    sim_df['is_targeted'] = sim_df['churn_probability'] >= risk_threshold
    
    n_targeted = sim_df['is_targeted'].sum()
    n_total = len(sim_df)
    
    # For targeted customers, assume the intervention reduces churn probability by 30%
    retention_effectiveness = 0.30
    sim_df['adjusted_churn_prob'] = sim_df.apply(
        lambda row: row['churn_probability'] * (1 - retention_effectiveness)
        if row['is_targeted'] else row['churn_probability'],
        axis=1
    )
    
    # Expected loss after intervention
    sim_df['expected_loss_with_action'] = sim_df['adjusted_churn_prob'] * sim_df['annual_revenue']
    total_loss_with_action = sim_df['expected_loss_with_action'].sum()
    
    # Cost of the discount program
    targeted_customers = sim_df[sim_df['is_targeted']]
    discount_cost = (targeted_customers['annual_revenue'] * discount_rate).sum()
    
    # Net benefit
    revenue_saved = total_loss_no_action - total_loss_with_action
    net_benefit = revenue_saved - discount_cost
    pct_loss_reduction = (revenue_saved / total_loss_no_action * 100) if total_loss_no_action > 0 else 0
    
    # Scale to full customer base estimate
    scale_factor = 7043 / n_test  # Scale to full dataset
    
    results = {
        'model_name': model_name,
        'total_customers_analyzed': n_total,
        'customers_targeted': n_targeted,
        'pct_targeted': round(n_targeted / n_total * 100, 1),
        'discount_rate': discount_rate,
        'retention_effectiveness': retention_effectiveness,
        'annual_revenue_at_risk_no_action': round(total_loss_no_action, 2),
        'annual_revenue_at_risk_with_action': round(total_loss_with_action, 2),
        'revenue_saved': round(revenue_saved, 2),
        'discount_program_cost': round(discount_cost, 2),
        'net_benefit': round(net_benefit, 2),
        'pct_loss_reduction': round(pct_loss_reduction, 1),
        'estimated_full_base_benefit': round(net_benefit * scale_factor, 2),
        'avg_clv_targeted': round(targeted_customers['CLV'].mean(), 2),
        'avg_churn_prob_targeted': round(targeted_customers['churn_probability'].mean(), 4),
        'risk_threshold': round(risk_threshold, 4),
        'sim_df': sim_df
    }
    
    return results


def print_financial_report(results):
    """Print a formatted financial impact report."""
    print(f"\n{'-'*60}")
    print(f" RETENTION STRATEGY FINANCIAL REPORT")
    print(f" Model: {results['model_name']}")
    print(f"{'-'*60}")
    print(f"\n [TARGETING]")
    print(f"   Total customers analyzed:     {results['total_customers_analyzed']:,}")
    print(f"   Customers targeted (top 20%): {results['customers_targeted']:,} "
          f"({results['pct_targeted']:.1f}%)")
    print(f"   Risk probability threshold:   {results['risk_threshold']:.2%}")
    print(f"   Avg churn prob (targeted):    {results['avg_churn_prob_targeted']:.2%}")
    print(f"   Avg CLV (targeted):           ${results['avg_clv_targeted']:,.2f}")
    
    print(f"\n [FINANCIAL IMPACT (Annual)]")
    print(f"   Revenue at risk (no action):  ${results['annual_revenue_at_risk_no_action']:,.2f}")
    print(f"   Revenue at risk (with action): ${results['annual_revenue_at_risk_with_action']:,.2f}")
    print(f"   Revenue saved:                ${results['revenue_saved']:,.2f}")
    print(f"   Discount program cost:        ${results['discount_program_cost']:,.2f}")
    print(f"   -------------------------------")
    print(f"   NET BENEFIT:                  ${results['net_benefit']:,.2f}")
    print(f"   Revenue loss reduction:       {results['pct_loss_reduction']:.1f}%")
    
    print(f"\n [FULL CUSTOMER BASE ESTIMATE]")
    print(f"   Estimated annual net benefit: ${results['estimated_full_base_benefit']:,.2f}")
    print(f"{'-'*60}\n")


def plot_financial_impact(results, output_dir):
    """Generate financial impact visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Financial Impact of Targeted Retention Strategy',
                 fontsize=16, fontweight='bold', y=1.02)
    
    # --- Plot 1: Revenue at Risk Comparison ---
    ax1 = axes[0]
    categories = ['No Action', 'With Retention\nStrategy']
    values = [results['annual_revenue_at_risk_no_action'],
              results['annual_revenue_at_risk_with_action']]
    colors = ['#e74c3c', '#27ae60']
    bars = ax1.bar(categories, values, color=colors, width=0.5, edgecolor='white')
    ax1.set_ylabel('Annual Revenue at Risk ($)', fontsize=11)
    ax1.set_title('Revenue at Risk Comparison', fontsize=13, fontweight='bold')
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                 f'${val:,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax1.set_ylim(0, max(values) * 1.15)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # --- Plot 2: Cost vs Benefit Breakdown ---
    ax2 = axes[1]
    breakdown_categories = ['Revenue\nSaved', 'Discount\nCost', 'Net\nBenefit']
    breakdown_values = [results['revenue_saved'], results['discount_program_cost'],
                        results['net_benefit']]
    breakdown_colors = ['#2ecc71', '#e67e22', '#3498db']
    bars2 = ax2.bar(breakdown_categories, breakdown_values, color=breakdown_colors,
                    width=0.5, edgecolor='white')
    ax2.set_ylabel('Amount ($)', fontsize=11)
    ax2.set_title('Cost-Benefit Breakdown', fontsize=13, fontweight='bold')
    for bar, val in zip(bars2, breakdown_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(breakdown_values)*0.01,
                 f'${val:,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.set_ylim(0, max(breakdown_values) * 1.2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # --- Plot 3: Churn Probability Distribution ---
    ax3 = axes[2]
    sim_df = results['sim_df']
    targeted = sim_df[sim_df['is_targeted']]['churn_probability']
    non_targeted = sim_df[~sim_df['is_targeted']]['churn_probability']
    
    ax3.hist(non_targeted, bins=30, alpha=0.6, color='#95a5a6', label='Not Targeted', edgecolor='white')
    ax3.hist(targeted, bins=30, alpha=0.7, color='#e74c3c', label='Targeted (Top 20%)', edgecolor='white')
    ax3.axvline(x=results['risk_threshold'], color='#2c3e50', linestyle='--',
                linewidth=2, label=f'Threshold ({results["risk_threshold"]:.2f})')
    ax3.set_xlabel('Churn Probability', fontsize=11)
    ax3.set_ylabel('Number of Customers', fontsize=11)
    ax3.set_title('Customer Risk Distribution', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'financial_impact.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[FINANCE] Financial impact plot saved to {filepath}")
