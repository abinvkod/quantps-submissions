import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def calc_rsi(series, window, method='wilder'):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    if method == 'wilder':
        # Wilder's original exponential smoothing
        avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    else:
        # Simple Moving Average smoothing
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
        
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def run_reversion_forensics():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Reversion Forensics...")
    df = pd.read_csv(file_path)
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    # Using the decoded time windows
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    print(f"Calculating Z-Scores, RSI, and Rate of Change for windows: {windows}...\n")
    
    for w in windows:
        # 1. Z-Score
        sma = df['Price'].rolling(w).mean()
        std = df['Price'].rolling(w).std(ddof=1)
        col_z = f'my_ZScore_{w}'
        df[col_z] = (df['Price'] - sma) / std
        
        # 2. RSI (Wilder's method)
        col_rsi_w = f'my_RSI_Wilder_{w}'
        df[col_rsi_w] = calc_rsi(df['Price'], w, 'wilder')
        
        # 2. RSI (Simple method)
        col_rsi_s = f'my_RSI_Simple_{w}'
        df[col_rsi_s] = calc_rsi(df['Price'], w, 'simple')
        
        # 3. Rate of Change / Log Returns over T periods
        col_ret = f'my_LogRet_{w}'
        df[col_ret] = np.log(df['Price'] / df['Price'].shift(w))
        
        # 4. Mean Deviation (Distance from average without StdDev scaling)
        col_mdev = f'my_MeanDev_{w}'
        df[col_mdev] = df['Price'] - sma
        
        custom_cols.extend([col_z, col_rsi_w, col_rsi_s, col_ret, col_mdev])
        
    df_clean = df.dropna(subset=custom_cols)
    
    print("Correlating against all 216 masked PB columns...")
    corr_matrix = df_clean[custom_cols + pb_cols].corr().loc[custom_cols, pb_cols]
    
    print("\n--- FORENSICS RESULTS (Top Matches > 99%) ---")
    found_match = False
    for custom_col in custom_cols:
        best_match_col = corr_matrix.loc[custom_col].idxmax()
        best_match_val = corr_matrix.loc[custom_col].max()
        
        # Check negative correlations too
        worst_match_col = corr_matrix.loc[custom_col].idxmin()
        worst_match_val = corr_matrix.loc[custom_col].min()
        
        if best_match_val > 0.99:
            print(f"[MATCH] {custom_col:<20} -> {best_match_col:<8} (r = {best_match_val:.6f})")
            found_match = True
        elif abs(worst_match_val) > 0.99:
            print(f"[INVERSE] {custom_col:<20} -> {worst_match_col:<8} (r = {worst_match_val:.6f})")
            found_match = True

    if not found_match:
        print("No exact matches found. The dataset formulas might be highly customized.")

if __name__ == "__main__":
    run_reversion_forensics()
