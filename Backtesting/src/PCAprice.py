import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ingestion import load_and_clean_day

def run_pca_price():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data...")
    df = load_and_clean_day(file_path)
    
    # 1. Filter PB columns
    pb_cols = [c for c in df.columns if c.startswith('PB')]
    df_pb = df[pb_cols].dropna()
    print(f"Extracted {len(pb_cols)} Price-Based (PB) features. Rows after dropna: {len(df_pb)}")
    
    # 2. Scale
    scaler = StandardScaler()
    pb_scaled = scaler.fit_transform(df_pb)
    
    # 3. PCA
    pca = PCA()
    pca.fit(pb_scaled)
    
    # 4. Variance analysis
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = explained_variance.cumsum()
    
    print("\n--- PCA Results for PRICE Features ---")
    for i in range(5):
        print(f"PC{i+1} explains: {explained_variance[i]*100:.2f}% of the variance")
        
    comp_90 = (cumulative_variance >= 0.90).argmax() + 1
    comp_95 = (cumulative_variance >= 0.95).argmax() + 1
    
    print(f"\nComponents for 90% variance: {comp_90}")
    print(f"Components for 95% variance: {comp_95}")
    
    # 5. EDA: Feature Loadings for PC1
    # Which original features contribute the most to PC1?
    pc1_loadings = pd.Series(pca.components_[0], index=pb_cols).abs().sort_values(ascending=False)
    print("\nTop 5 features driving Principal Component 1 (absolute loadings):")
    print(pc1_loadings.head(5))
    
    # 6. Save Plot
    plt.figure(figsize=(10, 6))
    plt.plot(cumulative_variance[:50], marker='o', linestyle='--') # Plot top 50 for readability
    plt.axhline(y=0.95, color='r', linestyle='-', label='95% Threshold')
    plt.title('PCA: Cumulative Explained Variance of Price-Based (PB) Features')
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Variance Explained')
    plt.legend()
    plt.grid(True)
    plt.savefig('pca_price_variance.png')
    print("\nSaved variance plot to pca_price_variance.png")

if __name__ == "__main__":
    import sys
    import os
    # Add current dir to path to import ingestion
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    run_pca_price()
