import pandas as pd
import json
from ingestion import load_and_clean_day
from stats import compute_descriptive_stats, test_normality, sigma_event_analysis

def run():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 for Analysis...")
    df = load_and_clean_day(file_path)
    
    print("\n--- Descriptive Stats ---")
    stats_dict = compute_descriptive_stats(df)
    for k, v in stats_dict.items():
        print(f"{k}: {v:.6f}")
        
    print("\n--- Normality Testing (1-min returns) ---")
    # Need to compute 1-min returns again to pass to the function
    prices = df['Price'].dropna()
    returns_1m = pd.Series(np.log(prices / prices.shift(60)).dropna())
    norm_tests = test_normality(returns_1m)
    for k, v in norm_tests.items():
        print(f"{k}: {v}")
        
    print("\n--- Sigma Event Analysis (1-min returns) ---")
    sigma_events = sigma_event_analysis(returns_1m)
    for k, v in sigma_events.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    import numpy as np
    run()
