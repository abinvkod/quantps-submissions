import pandas as pd
import numpy as np
import os
import sys

def run_forensics():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Feature Forensics...")
    df = pd.read_csv(file_path)
    
    # 1. Isolate the masked Price-Based columns
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    # 2. Generate our custom Trend Features across multiple standard Time Windows
    # We will test 10s, 30s, 60s, 120s, and 300s to see if we can catch their 'T' variables
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    print(f"Calculating SMA, EMA, Median, Max, and Min for windows: {windows}...")
    
    for w in windows:
        # Simple Moving Average
        col_sma = f'my_SMA_{w}'
        df[col_sma] = df['Price'].rolling(window=w).mean()
        
        # Exponential Moving Average
        col_ema = f'my_EMA_{w}'
        df[col_ema] = df['Price'].ewm(span=w, adjust=False).mean()
        
        # Simple Moving Median (SMD)
        col_med = f'my_Median_{w}'
        df[col_med] = df['Price'].rolling(window=w).median()
        
        # Rolling Max and Min
        col_max = f'my_Max_{w}'
        df[col_max] = df['Price'].rolling(window=w).max()
        
        col_min = f'my_Min_{w}'
        df[col_min] = df['Price'].rolling(window=w).min()
        
        custom_cols.extend([col_sma, col_ema, col_med, col_max, col_min])
    
    # Drop NaNs created by the 300-second rolling window
    df_clean = df.dropna(subset=custom_cols)
    
    # 3. Correlation Matrix
    print(f"\nCorrelating {len(custom_cols)} custom features against {len(pb_cols)} masked PB columns...")
    
    # Calculate cross-correlation only between our custom features and their PB features
    corr_matrix = df_clean[custom_cols + pb_cols].corr().loc[custom_cols, pb_cols]
    
    # Save the matrix to a CSV file
    out_dir = "/home/lazarus/Documents/quant/tests"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "trend_correlation_matrix.csv")
    corr_matrix.to_csv(out_file)
    print(f"Full Correlation Matrix saved to: {out_file}")
    
    # 4. Find the best matches (The "Forensics" part)
    print("\n--- FORENSICS RESULTS (Top Matches > 95%) ---")
    found_match = False
    
    for custom_col in custom_cols:
        # Get the highest correlation for this custom feature
        best_match_col = corr_matrix.loc[custom_col].idxmax()
        best_match_val = corr_matrix.loc[custom_col].max()
        
        # Get the lowest (negative) correlation
        worst_match_col = corr_matrix.loc[custom_col].idxmin()
        worst_match_val = corr_matrix.loc[custom_col].min()
        
        if best_match_val > 0.95:
            print(f"[MATCH] {custom_col:<15} perfectly matches -> {best_match_col:<8} (r = {best_match_val:.4f})")
            found_match = True
        elif abs(worst_match_val) > 0.95:
            print(f"[INVERSE MATCH] {custom_col:<15} inverses -> {worst_match_col:<8} (r = {worst_match_val:.4f})")
            found_match = True
            
    if not found_match:
        print("No matches > 95% found. The masked features might be using different time windows (e.g., T=600).")

if __name__ == "__main__":
    run_forensics()
