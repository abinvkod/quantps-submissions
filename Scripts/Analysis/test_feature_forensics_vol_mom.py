import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def run_vol_mom_forensics():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Volatility & Momentum Forensics...")
    df = pd.read_csv(file_path)
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    print(f"Calculating Volatility and Momentum indicators for windows: {windows}...\n")
    
    for w in windows:
        roll_max = df['Price'].rolling(w).max()
        roll_min = df['Price'].rolling(w).min()
        roll_sma = df['Price'].rolling(w).mean()
        roll_ema = df['Price'].ewm(span=w, adjust=False).mean()
        
        # --- VOLATILITY INDICATORS ---
        # 1. Rolling Standard Deviation
        col_std = f'my_StdDev_{w}'
        df[col_std] = df['Price'].rolling(w).std(ddof=1)
        
        # 2. Rolling Variance
        col_var = f'my_Variance_{w}'
        df[col_var] = df['Price'].rolling(w).var(ddof=1)
        
        # 3. Rolling Range (Max - Min)
        col_range = f'my_Range_{w}'
        df[col_range] = roll_max - roll_min
        
        # --- MOMENTUM INDICATORS ---
        # 4. Stochastic Oscillator %K
        col_stoch = f'my_Stochastic_{w}'
        denom = (roll_max - roll_min).replace(0, np.nan)
        df[col_stoch] = ((df['Price'] - roll_min) / denom) * 100
        
        # 5. Simple Momentum (Raw Price Difference)
        col_mom = f'my_Momentum_{w}'
        df[col_mom] = df['Price'] - df['Price'].shift(w)
        
        # 6. Price Distance from SMA
        col_p_sma = f'my_Price_minus_SMA_{w}'
        df[col_p_sma] = df['Price'] - roll_sma
        
        # 7. Price Distance from EMA
        col_p_ema = f'my_Price_minus_EMA_{w}'
        df[col_p_ema] = df['Price'] - roll_ema
        
        custom_cols.extend([col_std, col_var, col_range, col_stoch, col_mom, col_p_sma, col_p_ema])
        
    df_clean = df.dropna(subset=custom_cols)
    corr_matrix = df_clean[custom_cols + pb_cols].corr().loc[custom_cols, pb_cols]
    
    print("\n--- FORENSICS RESULTS (Top Matches > 99%) ---")
    found_match = False
    for custom_col in custom_cols:
        best_match_col = corr_matrix.loc[custom_col].idxmax()
        best_match_val = corr_matrix.loc[custom_col].max()
        
        worst_match_col = corr_matrix.loc[custom_col].idxmin()
        worst_match_val = corr_matrix.loc[custom_col].min()
        
        if best_match_val > 0.99:
            print(f"[MATCH] {custom_col:<25} -> {best_match_col:<8} (r = {best_match_val:.6f})")
            found_match = True
        elif abs(worst_match_val) > 0.99:
            print(f"[INVERSE] {custom_col:<25} -> {worst_match_col:<8} (r = {worst_match_val:.6f})")
            found_match = True

    if not found_match:
        print("No exact matches found for these specific formulas.")

if __name__ == "__main__":
    run_vol_mom_forensics()
