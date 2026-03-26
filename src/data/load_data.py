"""
load_data.py
-------------
Loads and fully cleans fraud and loan datasets.
Ensures ALL features are numeric before returning.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_fraud_data(path='../data/raw/creditcard.csv', test_size=0.2, random_state=42):
    print(f"[load_fraud_data] Loading: {path}")
    
    df = pd.read_csv(path)
    
    # Step 1: Drop known non-numeric / ID columns
    drop_cols = [
        'Transaction_ID', 'Customer_ID', 'Transaction_Time',
        'Transaction_Type', 'Transaction_Location', 'Device_Used'
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    # Step 2: One-hot encode ALL categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if cat_cols:
        print(f"[load_fraud_data] Encoding categoricals: {cat_cols}")
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # Step 3: Target must be numeric
    if 'Class' in df.columns:
        df['Class'] = pd.to_numeric(df['Class'], errors='coerce').fillna(0).astype(int)
    
    # Step 4: Drop any rows with NaN
    df = df.dropna()
    
    # Step 5: Safety check - raise error if still non-numeric
    non_num_cols = df.select_dtypes(exclude=['number']).columns.tolist()
    if non_num_cols:
        raise ValueError(f"Non-numeric columns still present: {non_num_cols}")
    
    print(f"[load_fraud_data] Final shape: {df.shape}, numeric columns only")
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, df


def load_loan_data(path='../data/raw/loan_approval.csv', test_size=0.2, random_state=42):
    print(f"[load_loan_data] Loading: {path}")
    
    df = pd.read_csv(path)
    
    # Step 1: Drop known categorical columns
    drop_cols = [
        'person_gender', 'person_education', 'person_home_ownership',
        'loan_intent', 'previous_loan_defaults_on_file'
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    # Step 2: One-hot encode ALL remaining categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if cat_cols:
        print(f"[load_loan_data] Encoding categoricals: {cat_cols}")
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # Step 3: Target column (adjust name if different)
    target_col = 'loan_status'  # change if your column is 'approved', 'status', etc.
    if target_col in df.columns:
        if df[target_col].dtype == 'object':
            df[target_col] = df[target_col].map({'Approved': 1, 'Rejected': 0}).fillna(0).astype(int)
        else:
            df[target_col] = df[target_col].astype(int)
    
    # Step 4: Drop NaN rows
    df = df.dropna()
    
    # Step 5: Safety check
    non_num_cols = df.select_dtypes(exclude=['number']).columns.tolist()
    if non_num_cols:
        raise ValueError(f"Non-numeric columns still present in loan data: {non_num_cols}")
    
    print(f"[load_loan_data] Final shape: {df.shape}, numeric columns only")
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, df