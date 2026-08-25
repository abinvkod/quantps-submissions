import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def run_pca_volume():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data for Volume PCA...")
    df = pd.read_csv(file_path)
    
    vb_cols = [c for c in df.columns if c.startswith('VB')]
    
    base_vol = df['VB1_T1']
    dollar_vol = df['Price'] * df['VB1_T1']
    
    custom_cols = []
    # We use 1-minute (60s) and 5-minute (300s) windows to anchor the interpretation
    windows = [60, 300] 
    
    print("Calculating baseline Share and Dollar Volume indicators...")
    for w in windows:
        # Share Volume
        df[f'Vol_SMA_{w}'] = base_vol.rolling(w).mean()
        df[f'Vol_Max_{w}'] = base_vol.rolling(w).max()
        std = base_vol.rolling(w).std(ddof=1)
        df[f'Vol_StdDev_{w}'] = std
        
        sma_safe = df[f'Vol_SMA_{w}'].replace(0, np.nan)
        df[f'RVOL_{w}'] = base_vol / sma_safe
        
        # Dollar Volume
        df[f'DVol_SMA_{w}'] = dollar_vol.rolling(w).mean()
        df[f'DVol_Max_{w}'] = dollar_vol.rolling(w).max()
        df[f'DVol_StdDev_{w}'] = dollar_vol.rolling(w).std(ddof=1)
        
        custom_cols.extend([
            f'Vol_SMA_{w}', f'Vol_Max_{w}', f'Vol_StdDev_{w}', f'RVOL_{w}',
            f'DVol_SMA_{w}', f'DVol_Max_{w}', f'DVol_StdDev_{w}'
        ])
        
    # Drop NaNs
    df_clean = df.dropna(subset=vb_cols + custom_cols).copy()
    
    print(f"Scaling {len(vb_cols)} VB features and running PCA (5 Components)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[vb_cols])
    
    pca = PCA(n_components=5)
    pcs = pca.fit_transform(X_scaled)
    
    pc_cols = [f'PC{i+1}' for i in range(5)]
    for i, col in enumerate(pc_cols):
        df_clean[col] = pcs[:, i]
        
    print("\n--- VOLUME PCA VARIANCE EXPLAINED ---")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {var*100:.2f}% of total Volume dataset variance")
        
    print("\nCorrelating Principal Components against our custom Volume indicators...")
    corr_matrix = df_clean[pc_cols + custom_cols].corr().loc[pc_cols, custom_cols]
    
    print("\n--- PCA TO VOLUME INDICATOR MAPPING ---")
    print("(Showing absolute correlations > 0.35 to identify Primary Drivers)")
    
    for pc in pc_cols:
        print(f"\n[{pc}] Driver Identity:")
        corrs = corr_matrix.loc[pc].abs().sort_values(ascending=False)
        
        found = False
        for ind, abs_val in corrs.items():
            if abs_val > 0.35:
                actual_val = corr_matrix.loc[pc, ind]
                print(f"  -> {ind:<15}: r = {actual_val:>7.4f}")
                found = True
        if not found:
            print("  -> No strong correlation with standard volume indicators (Likely Trade Count/Imbalance).")

if __name__ == "__main__":
    run_pca_volume()
