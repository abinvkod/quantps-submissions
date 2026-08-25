import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

def calc_rsi(series, window, method='wilder'):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    if method == 'wilder':
        avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    else:
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def main():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data to build the master mapping dictionary...")
    df = pd.read_csv(file_path)
    
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    # We will test all known time windows
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    print("Generating the arsenal of 65 custom tracking indicators...")
    for w in windows:
        # Trend Overlays
        df[f'SMA_{w}'] = df['Price'].rolling(w).mean()
        df[f'EMA_{w}'] = df['Price'].ewm(span=w, adjust=False).mean()
        df[f'Max_{w}'] = df['Price'].rolling(w).max()
        df[f'Min_{w}'] = df['Price'].rolling(w).min()
        
        # Volatility
        std = df['Price'].rolling(w).std(ddof=1)
        df[f'StdDev_{w}'] = std
        df[f'Range_{w}'] = df[f'Max_{w}'] - df[f'Min_{w}']
        
        # Reversion Oscillators
        df[f'ZScore_{w}'] = (df['Price'] - df[f'SMA_{w}']) / std
        df[f'RSI_Wilder_{w}'] = calc_rsi(df['Price'], w, 'wilder')
        df[f'RSI_Simple_{w}'] = calc_rsi(df['Price'], w, 'simple')
        df[f'MeanDev_{w}'] = df['Price'] - df[f'SMA_{w}']
        
        # Momentum
        df[f'LogRet_{w}'] = np.log(df['Price'] / df['Price'].shift(w))
        df[f'Momentum_{w}'] = df['Price'] - df['Price'].shift(w)
        
        denom = (df[f'Max_{w}'] - df[f'Min_{w}']).replace(0, np.nan)
        df[f'Stochastic_{w}'] = ((df['Price'] - df[f'Min_{w}']) / denom) * 100
        
        custom_cols.extend([
            f'SMA_{w}', f'EMA_{w}', f'Max_{w}', f'Min_{w}', f'ZScore_{w}',
            f'RSI_Wilder_{w}', f'RSI_Simple_{w}', f'LogRet_{w}', f'Momentum_{w}',
            f'Stochastic_{w}', f'MeanDev_{w}', f'StdDev_{w}', f'Range_{w}'
        ])
        
    df_clean = df.dropna(subset=custom_cols)
    
    print("Running cross-correlation between all 216 masked features and our indicators...")
    corr_matrix = df_clean[pb_cols + custom_cols].corr().loc[pb_cols, custom_cols]
    
    # Custom sort to organize PB1_T1 to PB18_T12 logically
    def pb_sort_key(col_name):
        parts = col_name.replace('PB','').split('_T')
        return int(parts[0]), int(parts[1])
        
    pb_cols_sorted = sorted(pb_cols, key=pb_sort_key)
    
    # Build Markdown Document
    md_lines = []
    md_lines.append("# Price-Based (PB) Feature Forensics Mapping")
    md_lines.append("This document maps every single masked `PB` feature to the custom indicator it most strongly correlates with in our tests.\n")
    md_lines.append("> **✅ SOLVED:** Indicates a mathematical `1.0000` exact match. We know the exact formula.\n")
    md_lines.append("> **🔍 PROXY:** Indicates the closest match we found, meaning the dataset creators used a slight variation (like VWAP instead of SMA).\n\n")
    
    md_lines.append("| Dataset Feature | Most Correlated Indicator | Correlation (r) | Status |")
    md_lines.append("| :--- | :--- | :--- | :--- |")
    
    for pb in pb_cols_sorted:
        corrs = corr_matrix.loc[pb]
        # Find highest absolute correlation to catch inverse relationships
        best_match = corrs.abs().idxmax()
        best_val = corrs[best_match]
        
        status = "✅ SOLVED" if abs(best_val) > 0.999 else "🔍 PROXY"
        md_lines.append(f"| **{pb}** | `{best_match}` | {best_val:.5f} | {status} |")
        
    out_path = "/home/lazarus/Documents/quant/corr.md"
    with open(out_path, 'w') as f:
        f.write('\n'.join(md_lines))
        
    print(f"\nMaster correlation map successfully generated at: {out_path}")

if __name__ == "__main__":
    main()
