import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def calc_rsi(series, window):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/window, adjust=False).mean()
    return 100 - (100 / (1 + gain / loss))

def run_pca_correlation():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data...")
    df = pd.read_csv(file_path)
    
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    
    print("Calculating the known custom indicators (Window = 60s)...")
    w = 60
    df['ind_Max'] = df['Price'].rolling(w).max()
    df['ind_Min'] = df['Price'].rolling(w).min()
    df['ind_EMA'] = df['Price'].ewm(span=w, adjust=False).mean()
    
    sma = df['Price'].rolling(w).mean()
    std = df['Price'].rolling(w).std(ddof=1)
    df['ind_ZScore'] = (df['Price'] - sma) / std
    
    df['ind_RSI'] = calc_rsi(df['Price'], w)
    df['ind_LogRet'] = np.log(df['Price'] / df['Price'].shift(w))
    df['ind_Momentum'] = df['Price'] - df['Price'].shift(w)
    
    denom = (df['ind_Max'] - df['ind_Min']).replace(0, np.nan)
    df['ind_Stoch'] = ((df['Price'] - df['ind_Min']) / denom) * 100
    
    custom_cols = ['ind_Max', 'ind_Min', 'ind_EMA', 'ind_ZScore', 'ind_RSI', 'ind_LogRet', 'ind_Momentum', 'ind_Stoch']
    
    # Drop NaNs
    df_clean = df.dropna(subset=pb_cols + custom_cols).copy()
    
    print(f"Scaling {len(pb_cols)} PB features and running PCA (5 Components)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[pb_cols])
    
    pca = PCA(n_components=5)
    pcs = pca.fit_transform(X_scaled)
    
    # Add PCs to our dataframe
    pc_cols = [f'PC{i+1}' for i in range(5)]
    for i, col in enumerate(pc_cols):
        df_clean[col] = pcs[:, i]
        
    print("\n--- PCA VARIANCE EXPLAINED ---")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {var*100:.2f}% of total dataset variance")
        
    print("\nCorrelating Principal Components against our known indicators...")
    corr_matrix = df_clean[pc_cols + custom_cols].corr().loc[pc_cols, custom_cols]
    
    print("\n--- PCA TO INDICATOR MAPPING ---")
    print("(Showing correlations > 0.4 to identify what the Principal Components represent in plain English)")
    
    for pc in pc_cols:
        print(f"\n[{pc}] Driver Identity:")
        corrs = corr_matrix.loc[pc].abs().sort_values(ascending=False)
        
        found = False
        for ind, abs_val in corrs.items():
            if abs_val > 0.4:
                actual_val = corr_matrix.loc[pc, ind]
                print(f"  -> {ind:<15}: r = {actual_val:>7.4f}")
                found = True
        if not found:
            print("  -> No strong correlation with our 8 base indicators. (Likely a complex/mixed factor).")

if __name__ == "__main__":
    run_pca_correlation()
