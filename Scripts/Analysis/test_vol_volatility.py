import pandas as pd
import numpy as np
import scipy.stats as stats
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ingestion import load_and_clean_day

def test_volume_volatility_correlation():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data to test Volume vs Volatility correlation...")
    
    df = load_and_clean_day(file_path)
    df['returns'] = np.log(df['Price'] / df['Price'].shift(1))
    df = df.dropna(subset=['returns', 'VB1_T1']).copy()
    
    # 1. Absolute returns (proxy for volatility/magnitude)
    df['abs_returns'] = df['returns'].abs()
    
    print("\n--- TEST 1: Spearman Rank Correlation (General Relationship) ---")
    # Using Spearman instead of Pearson because of Fat Tails (outliers)
    corr, p_val_spearman = stats.spearmanr(df['abs_returns'], df['VB1_T1'])
    print(f"Spearman Correlation Coefficient: {corr:.4f}")
    print(f"p-value: {p_val_spearman:.10e}")
    
    
    print("\n--- TEST 2: Welch's T-Test (Extreme Events specifically) ---")
    # Is the average volume during 3-sigma events significantly higher than normal events?
    std_dev = df['returns'].std()
    
    extreme_mask = df['abs_returns'] > (3 * std_dev)
    extreme_volume = df[extreme_mask]['VB1_T1']
    normal_volume = df[~extreme_mask]['VB1_T1']
    
    print(f"Average Volume during Normal seconds:  {normal_volume.mean():.2f}")
    print(f"Average Volume during 3-Sigma seconds: {extreme_volume.mean():.2f}")
    
    # Welch's T-Test (doesn't assume equal variances)
    t_stat, p_val_ttest = stats.ttest_ind(extreme_volume, normal_volume, equal_var=False)
    print(f"T-Statistic: {t_stat:.4f}")
    print(f"p-value: {p_val_ttest:.10e}")
    
if __name__ == "__main__":
    test_volume_volatility_correlation()
