import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

def run_mi_analysis():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Mutual Information (MI) Analysis...")
    df = pd.read_csv(file_path)
    
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    print("Calculating Forward Returns (1m, 5m, 10m)...")
    # Shift(-n) looks into the future and brings the price back to the current row
    df['Fwd_1m'] = df['Price'].shift(-60) / df['Price'] - 1
    df['Fwd_5m'] = df['Price'].shift(-300) / df['Price'] - 1
    df['Fwd_10m'] = df['Price'].shift(-600) / df['Price'] - 1
    
    targets = ['Fwd_1m', 'Fwd_5m', 'Fwd_10m']
    
    # Drop rows with NaNs (the last 600 rows won't have a 10m forward return)
    df_clean = df.dropna(subset=targets + pb_cols)
    
    X = df_clean[pb_cols]
    
    print(f"Running Mutual Information (MI) scoring on {len(pb_cols)} features...")
    print("Higher MI score = Higher predictive power.\n")
    
    for target in targets:
        print(f"--- Predicting: {target} ---")
        y = df_clean[target]
        
        # Calculate MI scores
        mi_scores = mutual_info_regression(X, y, random_state=42)
        
        # Sort and display top 10
        mi_series = pd.Series(mi_scores, index=pb_cols)
        mi_series = mi_series.sort_values(ascending=False)
        
        for feat, score in mi_series.head(10).items():
            print(f"  {feat:<10}: MI Score = {score:.5f}")
        print("\n")

if __name__ == "__main__":
    run_mi_analysis()
