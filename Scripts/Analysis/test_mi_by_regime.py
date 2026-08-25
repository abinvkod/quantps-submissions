import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_selection import mutual_info_regression
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ingestion import load_and_clean_day

def calc_daily_vr(file_path, q=60):
    df = load_and_clean_day(file_path)
    r1 = np.log(df['Price'] / df['Price'].shift(1)).dropna()
    rq = np.log(df['Price'] / df['Price'].shift(q)).dropna()
    v1, vq = r1.var(ddof=1), rq.var(ddof=1)
    return vq / (q * v1) if v1 != 0 else np.nan

def run_mi_by_regime():
    base_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day{}.csv"
    
    # 1. Cluster Days to find the absolute best representative for each Regime
    print("Clustering historical days to find the most perfect regime examples...")
    days_vr = []
    for i in range(1, 86):
        p = base_path.format(i)
        if os.path.exists(p):
            vr = calc_daily_vr(p)
            if not np.isnan(vr):
                days_vr.append((i, vr))
                
    df_vr = pd.DataFrame(days_vr, columns=['Day', 'VR'])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_vr['Cluster'] = kmeans.fit_predict(df_vr[['VR']])
    
    centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(centers)
    
    regime_map = {
        sorted_idx[0]: 'Mean-Reverting',
        sorted_idx[1]: 'Random Walk',
        sorted_idx[2]: 'Momentum (Trending)'
    }
    df_vr['Regime'] = df_vr['Cluster'].map(regime_map)
    
    best_days = {}
    for c_idx, regime in regime_map.items():
        center_val = centers[c_idx]
        df_vr['Dist'] = abs(df_vr['VR'] - center_val)
        best_day = df_vr[df_vr['Regime'] == regime].sort_values('Dist').iloc[0]['Day']
        best_days[regime] = int(best_day)
        print(f"Selected Day {int(best_day)} as perfect example of {regime} (VR={df_vr[df_vr['Day']==best_day]['VR'].values[0]:.4f})")
        
    # 2. Run MI specifically on those 3 distinct days
    target_col = 'Fwd_5m'
    print(f"\n--- Running Mutual Information for 5-minute Forward Returns across Regimes ---")
    
    for regime, day in best_days.items():
        print(f"\nAnalyzing {regime} Regime (Using Day {day} data)")
        df = load_and_clean_day(base_path.format(day))
        pb_cols = [c for c in df.columns if c.startswith('PB')]
        
        df[target_col] = df['Price'].shift(-300) / df['Price'] - 1
        df_clean = df.dropna(subset=[target_col] + pb_cols)
        
        X = df_clean[pb_cols]
        y = df_clean[target_col]
        
        mi_scores = mutual_info_regression(X, y, random_state=42)
        mi_series = pd.Series(mi_scores, index=pb_cols).sort_values(ascending=False)
        
        print(f"Top 5 Predictors for {regime} Markets:")
        for feat, score in mi_series.head(5).items():
            print(f"  {feat:<10}: MI Score = {score:.5f}")

if __name__ == "__main__":
    run_mi_by_regime()
