import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def run_advanced_forensics():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Advanced Feature Forensics...")
    df = pd.read_csv(file_path)
    
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    # We will use the exact time windows we just discovered!
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    print(f"Calculating SMA, EMA, and Rolling Standard Deviation for windows: {windows}...")
    
    for w in windows:
        # Simple Moving Average
        col_sma = f'my_SMA_{w}'
        df[col_sma] = df['Price'].rolling(window=w).mean()
        
        # Exponential Moving Average
        col_ema = f'my_EMA_{w}'
        df[col_ema] = df['Price'].ewm(span=w, adjust=False).mean()
        
        # Simple Moving Standard Deviation (Sample, ddof=1)
        col_std1 = f'my_StdDev_{w}'
        df[col_std1] = df['Price'].rolling(window=w).std(ddof=1)
        
        # Simple Moving Standard Deviation (Population, ddof=0)
        # We calculate both just in case the dataset creator used population math instead of sample math
        col_std0 = f'my_StdDevPop_{w}'
        df[col_std0] = df['Price'].rolling(window=w).std(ddof=0)
        
        custom_cols.extend([col_sma, col_ema, col_std1, col_std0])
    
    df_clean = df.dropna(subset=custom_cols)
    
    print(f"Correlating against {len(pb_cols)} masked PB columns...")
    corr_matrix = df_clean[custom_cols + pb_cols].corr().loc[custom_cols, pb_cols]
    
    print("\n--- FORENSICS RESULTS (Top Matches) ---")
    found_match = False
    
    for custom_col in custom_cols:
        best_match_col = corr_matrix.loc[custom_col].idxmax()
        best_match_val = corr_matrix.loc[custom_col].max()
        
        if best_match_val > 0.95:
            print(f"[BEST MATCH] {custom_col:<15} maps to -> {best_match_col:<8} (r = {best_match_val:.6f})")
            found_match = True
            
    if not found_match:
        print("No exact matches found. The dataset might be using a different moving average (e.g., Weighted MA).")

if __name__ == "__main__":
    run_advanced_forensics()
