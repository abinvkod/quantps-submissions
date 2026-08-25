import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import scipy.stats as stats
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ingestion import load_and_clean_day

def calculate_daily_vr(file_path, q=60):
    df = load_and_clean_day(file_path)
    ret_1 = np.log(df['Price'] / df['Price'].shift(1)).dropna()
    ret_q = np.log(df['Price'] / df['Price'].shift(q)).dropna()
    var_1 = ret_1.var(ddof=1)
    var_q = ret_q.var(ddof=1)
    if var_1 == 0: return np.nan
    return var_q / (q * var_1)

def test_markov_significance():
    base_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day{}.csv"
    days_vr = []
    valid_days = []
    
    print("Calculating daily regimes to test Markov significance...")
    for i in range(1, 86):
        file_path = base_path.format(i)
        if os.path.exists(file_path):
            days_vr.append(calculate_daily_vr(file_path))
            valid_days.append(i)
            
    X = np.array(days_vr).reshape(-1, 1)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_.flatten()
    
    sorted_indices = np.argsort(centers)
    mapping = {sorted_indices[0]: 'Mean-Revert', sorted_indices[1]: 'Random Walk', sorted_indices[2]: 'Momentum'}
    mapped_labels = [mapping[label] for label in labels]
    
    state_idx = {'Mean-Revert': 0, 'Random Walk': 1, 'Momentum': 2}
    transition_counts = np.zeros((3, 3))
    
    for idx in range(len(valid_days) - 1):
        if valid_days[idx + 1] == valid_days[idx] + 1:
            i = state_idx[mapped_labels[idx]]
            j = state_idx[mapped_labels[idx + 1]]
            transition_counts[i, j] += 1
            
    print("\nRaw Transition Counts (Observed):")
    print(transition_counts)
    
    # Run Chi-Square test of independence on the contingency table
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(transition_counts)
    
    print(f"\n--- Chi-Square Test for Markov Dependence ---")
    print(f"Null Hypothesis (H0): Tomorrow's regime is completely independent of Today's regime.")
    print(f"Chi-Square Statistic: {chi2_stat:.4f}")
    print(f"Degrees of Freedom: {dof}")
    print(f"p-value: {p_value:.10f}")
    
    if p_value < 0.05:
        print("\n*** CONCLUSION: p-value < 0.05 ***")
        print("We REJECT the Null Hypothesis.")
        print("The transition probabilities are mathematically significant. Today strongly predicts tomorrow.")
    else:
        print("\n*** CONCLUSION: p-value >= 0.05 ***")
        print("We FAIL TO REJECT the Null Hypothesis.")
        print("The transitions are not statistically significant. They could just be random noise.")

if __name__ == "__main__":
    test_markov_significance()
