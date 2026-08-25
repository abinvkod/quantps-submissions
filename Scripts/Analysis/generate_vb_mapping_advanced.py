import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data to test Dollar Volume...")
    df = pd.read_csv(file_path)
    
    vb_cols = [c for c in df.columns if c.startswith('VB')]
    
    # We will test all known time windows
    windows = [10, 30, 60, 120, 300]
    custom_cols = []
    
    # Base Share Volume Proxy
    base_vol = df['VB1_T1']
    
    # DOLLAR VOLUME = Price * Shares Traded
    dollar_vol = df['Price'] * df['VB1_T1']
    
    print("Generating both Share Volume and Dollar Volume indicators...")
    for w in windows:
        # Standard Volume
        df[f'Vol_SMA_{w}'] = base_vol.rolling(w).mean()
        df[f'Vol_EMA_{w}'] = base_vol.ewm(span=w, adjust=False).mean()
        df[f'Vol_Max_{w}'] = base_vol.rolling(w).max()
        df[f'Vol_Min_{w}'] = base_vol.rolling(w).min()
        df[f'Vol_Sum_{w}'] = base_vol.rolling(w).sum()
        df[f'Vol_StdDev_{w}'] = base_vol.rolling(w).std(ddof=1)
        
        # Dollar Volume (DVol)
        df[f'DVol_SMA_{w}'] = dollar_vol.rolling(w).mean()
        df[f'DVol_EMA_{w}'] = dollar_vol.ewm(span=w, adjust=False).mean()
        df[f'DVol_Max_{w}'] = dollar_vol.rolling(w).max()
        df[f'DVol_Min_{w}'] = dollar_vol.rolling(w).min()
        df[f'DVol_Sum_{w}'] = dollar_vol.rolling(w).sum()
        df[f'DVol_StdDev_{w}'] = dollar_vol.rolling(w).std(ddof=1)
        
        custom_cols.extend([
            f'Vol_SMA_{w}', f'Vol_EMA_{w}', f'Vol_Max_{w}', f'Vol_Min_{w}', f'Vol_Sum_{w}', f'Vol_StdDev_{w}',
            f'DVol_SMA_{w}', f'DVol_EMA_{w}', f'DVol_Max_{w}', f'DVol_Min_{w}', f'DVol_Sum_{w}', f'DVol_StdDev_{w}'
        ])
        
    df_clean = df.dropna(subset=custom_cols)
    
    print(f"Running cross-correlation...")
    corr_matrix = df_clean[vb_cols + custom_cols].corr().loc[vb_cols, custom_cols]
    
    def vb_sort_key(col_name):
        parts = col_name.replace('VB','').split('_T')
        return int(parts[0]), int(parts[1])
        
    vb_cols_sorted = sorted(vb_cols, key=vb_sort_key)
    
    md_lines = []
    md_lines.append("# Volume-Based (VB) Feature Forensics Mapping (Incl. Dollar Volume)")
    md_lines.append("This document maps every single masked `VB` feature to the custom volume indicator it most strongly correlates with. We tested both Share Volume and Dollar Volume.\n")
    md_lines.append("> **✅ SOLVED:** Indicates a mathematical exact match (`> 0.999`).\n")
    md_lines.append("> **🔍 PROXY:** Indicates the closest match we found.\n\n")
    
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
        
    print(f"\nAdvanced volume correlation map successfully generated at: {out_path}")

if __name__ == "__main__":
    main()
