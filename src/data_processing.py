"""
Data Processing Module
======================
Handles loading, cleaning, feature engineering, encoding, and SMOTE balancing
for the Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_data(filepath):
    """
    Load the Telco Customer Churn dataset and perform initial cleaning.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    
    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    df = pd.read_csv(filepath)
    
    # Drop customerID — not a predictive feature
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    
    # TotalCharges has blanks for new customers — convert to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill missing TotalCharges with MonthlyCharges (tenure=0 customers)
    df['TotalCharges'].fillna(df['MonthlyCharges'], inplace=True)
    
    # Convert SeniorCitizen from 0/1 to No/Yes for consistency
    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    
    print(f"[DATA] Loaded {len(df)} records with {df.shape[1]} features")
    print(f"[DATA] Churn distribution:\n{df['Churn'].value_counts()}")
    print(f"[DATA] Churn rate: {df['Churn'].value_counts(normalize=True)['Yes']:.1%}")
    
    return df


def engineer_features(df):
    """
    Create derived features to improve model predictive power.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with engineered features added.
    """
    df = df.copy()
    
    # Average monthly spend (handles tenure=0)
    df['AvgMonthlySpend'] = np.where(
        df['tenure'] > 0,
        df['TotalCharges'] / df['tenure'],
        df['MonthlyCharges']
    )
    
    # Tenure groups
    def tenure_group(tenure):
        if tenure <= 12:
            return '0-12'
        elif tenure <= 24:
            return '13-24'
        elif tenure <= 48:
            return '25-48'
        elif tenure <= 60:
            return '49-60'
        else:
            return '61-72'
    
    df['tenure_group'] = df['tenure'].apply(tenure_group)
    
    # Number of additional services subscribed
    service_cols = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    df['num_services'] = df[service_cols].apply(
        lambda row: sum(1 for val in row if val == 'Yes'), axis=1
    )
    
    # High-value customer flag (above median monthly charges)
    median_charges = df['MonthlyCharges'].median()
    df['high_value'] = (df['MonthlyCharges'] > median_charges).astype(int)
    
    # Has partner and dependents (family indicator)
    df['has_family'] = ((df['Partner'] == 'Yes') & (df['Dependents'] == 'Yes')).astype(int)
    
    print(f"[FEATURES] Engineered 5 new features: AvgMonthlySpend, tenure_group, "
          f"num_services, high_value, has_family")
    
    return df


def encode_and_scale(df):
    """
    Encode categorical variables and scale numerical features.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with all features.
    
    Returns
    -------
    tuple
        (X, y, feature_names) — encoded features, target, and feature name list.
    """
    df = df.copy()
    
    # Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Separate target
    y = df['Churn']
    X = df.drop('Churn', axis=1)
    
    # Identify column types
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
    
    # One-hot encode categoricals
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    feature_names = X.columns.tolist()
    
    print(f"[ENCODE] {len(categorical_cols)} categorical columns one-hot encoded")
    print(f"[ENCODE] {len(numerical_cols)} numerical columns scaled")
    print(f"[ENCODE] Final feature count: {len(feature_names)}")
    
    return X, y, feature_names


def split_and_balance(X, y, test_size=0.2, random_state=42):
    """
    Split data into train/test sets and apply SMOTE to balance the training set.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    test_size : float
        Proportion of data for testing.
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    tuple
        (X_train_balanced, X_test, y_train_balanced, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n[SPLIT] Train set: {len(X_train)} samples")
    print(f"[SPLIT] Test set:  {len(X_test)} samples")
    print(f"[SPLIT] Train churn rate: {y_train.mean():.1%}")
    
    # Apply SMOTE to balance training data
    smote = SMOTE(random_state=random_state)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"\n[SMOTE] Before SMOTE — Class distribution:")
    print(f"        No Churn: {(y_train == 0).sum()}, Churn: {(y_train == 1).sum()}")
    print(f"[SMOTE] After SMOTE  — Class distribution:")
    print(f"        No Churn: {(y_train_balanced == 0).sum()}, Churn: {(y_train_balanced == 1).sum()}")
    
    return X_train_balanced, X_test, y_train_balanced, y_test
