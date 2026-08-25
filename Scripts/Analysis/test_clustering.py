import pandas as pd
import numpy as np
import scipy.stats as stats
import os
import sys

# Add the src directory to the path so we can import the ingestion module
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ingestion import load_and_clean_day

def test_sigma_clustering():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data to test for 3-sigma event clustering...")
    
    df = load_and_clean_day(file_path)
    
    # Calculate 1-second log returns
    df['returns'] = np.log(df['Price'] / df['Price'].shift(1))
    df = df.dropna(subset=['returns']).copy()
    
    # Calculate the 3-sigma threshold based on the day's standard deviation
    std_dev = df['returns'].std()
    threshold = 3 * std_dev
    
    # Flag the 3-sigma events
    df['is_extreme'] = (df['returns'].abs() > threshold).astype(int)
    
    total_events = df['is_extreme'].sum()
    print(f"\nTotal 3-sigma events detected: {total_events}")
    
    # Parse time to create 5-minute chunks (300 seconds)
    df['TimeDelta'] = pd.to_timedelta(df['Time'])
    df['Seconds'] = df['TimeDelta'].dt.total_seconds()
    
    chunk_size = 300 
    df['Chunk'] = (df['Seconds'] // chunk_size).astype(int)
    
    # Count events in each 5-minute bucket
    events_per_bin = df.groupby('Chunk')['is_extreme'].sum()
    
    N = len(events_per_bin)
    mean_events = events_per_bin.mean()
    var_events = events_per_bin.var(ddof=1)
    
    print(f"\n--- Poisson Dispersion Test (5-Minute Bins) ---")
    print(f"Total Bins: {N}")
    print(f"Mean events per bin: {mean_events:.4f}")
    print(f"Variance of events per bin: {var_events:.4f}")
    
    # Calculate Dispersion Index (Variance-to-Mean Ratio)
    dispersion_index = var_events / mean_events
    print(f"\nDispersion Index (Variance/Mean): {dispersion_index:.4f}")
    print("  (A ratio of 1.0 means perfect randomness. > 1.0 means clustering)")
    
    # Chi-Square Test Statistic (Degrees of freedom = N - 1)
    chi2_stat = (N - 1) * dispersion_index
    
    # Calculate p-value (survival function is 1 - cdf)
    p_value = stats.chi2.sf(chi2_stat, N - 1)
    
    print(f"\nChi-Square Statistic: {chi2_stat:.4f}")
    print(f"p-value: {p_value:.10e}")
    
    if p_value < 0.05:
        print("\n*** CONCLUSION: p-value < 0.05 ***")
        print("We MATHEMATICALLY REJECT the Null Hypothesis of randomness.")
        print("The 3-sigma events are heavily clustered in time.")
    else:
        print("\n*** CONCLUSION: p-value >= 0.05 ***")
        print("Failed to reject randomness. The events do not cluster significantly.")

if __name__ == "__main__":
    test_sigma_clustering()
