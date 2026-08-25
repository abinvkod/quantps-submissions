import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data to build the master Volume mapping dictionary...")
    df = pd.read_csv(file_path)
    
    vb_cols = [c for c in df.columns if c.startswith('VB')]
    
    # We will test all known time windows
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    # We use VB1_T1 as our "Base Raw Volume" for the 1-second tick
    base_vol = df['VB1_T1']
    
    print("Generating the arsenal of 50 custom Volume tracking indicators...")
    for w in windows:
        # Basic Rolling Stats
        df[f'Vol_SMA_{w}'] = base_vol.rolling(w).mean()
        df[f'Vol_EMA_{w}'] = base_vol.ewm(span=w, adjust=False).mean()
        df[f'Vol_Max_{w}'] = base_vol.rolling(w).max()
        df[f'Vol_Min_{w}'] = base_vol.rolling(w).min()
        df[f'Vol_Sum_{w}'] = base_vol.rolling(w).sum()
        
        # Volatility of Volume
        std = base_vol.rolling(w).std(ddof=1)
        df[f'Vol_StdDev_{w}'] = std
        
        # Derived Volume Stats
        df[f'Vol_ZScore_{w}'] = (base_vol - df[f'Vol_SMA_{w}']) / std
        
        sma_safe = df[f'Vol_SMA_{w}'].replace(0, np.nan)
        df[f'RVOL_{w}'] = base_vol / sma_safe
        
        vol_shift = base_vol.shift(w).replace(0, np.nan)
        df[f'VROC_{w}'] = (base_vol - vol_shift) / vol_shift
        df[f'Vol_Mom_{w}'] = base_vol - base_vol.shift(w)
        
        custom_cols.extend([
            f'Vol_SMA_{w}', f'Vol_EMA_{w}', f'Vol_Max_{w}', f'Vol_Min_{w}',
            f'Vol_Sum_{w}', f'Vol_StdDev_{w}', f'Vol_ZScore_{w}',
            f'RVOL_{w}', f'VROC_{w}', f'Vol_Mom_{w}'
        ])
        
    df_clean = df.dropna(subset=custom_cols)
    
    print(f"Running cross-correlation between all {len(vb_cols)} masked VB features and our indicators...")
    corr_matrix = df_clean[vb_cols + custom_cols].corr().loc[vb_cols, custom_cols]
    
    def vb_sort_key(col_name):
        parts = col_name.replace('VB','').split('_T')
        return int(parts[0]), int(parts[1])
        
    vb_cols_sorted = sorted(vb_cols, key=vb_sort_key)
    
    md_lines = []
    md_lines.append("# Volume-Based (VB) Feature Forensics Mapping")
    md_lines.append("This document maps every single masked `VB` feature to the custom volume indicator it most strongly correlates with.\n")
    md_lines.append("> **✅ SOLVED:** Indicates a mathematical exact match (`> 0.999`). We know the exact formula.\n")
    md_lines.append("> **🔍 PROXY:** Indicates the closest match we found. (If correlations are low, the dataset might be using order-book data or trade counts instead of raw share volume).\n\n")
    
    md_lines.append("| Dataset Feature | Most Correlated Indicator | Correlation (r) | Status |")
    md_lines.append("| :--- | :--- | :--- | :--- |")
    
    for vb in vb_cols_sorted:
        corrs = corr_matrix.loc[vb]
        best_match = corrs.abs().idxmax()
        best_val = corrs[best_match]
        
        status = "✅ SOLVED" if abs(best_val) > 0.999 else "🔍 PROXY"
        md_lines.append(f"| **{vb}** | `{best_match}` | {best_val:.5f} | {status} |")
        
    out_path = "/home/lazarus/Documents/quant/vcorr.md"
    with open(out_path, 'w') as f:
        f.write('\n'.join(md_lines))
        
    print(f"\nMaster volume correlation map successfully generated at: {out_path}")

if __name__ == "__main__":
    main()
