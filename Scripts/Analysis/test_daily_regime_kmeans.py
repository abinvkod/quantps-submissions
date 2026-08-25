import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import os
import sys
import warnings
warnings.filterwarnings('ignore')  # Ignore pandas fragmentation warnings

# Add src to path so we can import the ingestion module
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ingestion import load_and_clean_day

def calculate_daily_vr(file_path, q=60):
    """Calculates the Variance Ratio of a whole day (60-sec vs 1-sec)"""
    df = load_and_clean_day(file_path)
    
    ret_1 = np.log(df['Price'] / df['Price'].shift(1)).dropna()
    ret_q = np.log(df['Price'] / df['Price'].shift(q)).dropna()
    
    var_1 = ret_1.var(ddof=1)
    var_q = ret_q.var(ddof=1)
    
    if var_1 == 0: 
        return np.nan
        
    vr = var_q / (q * var_1)
    return vr

def main():
    base_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day{}.csv"
    
    days_vr = []
    valid_days = []
    
    print("Calculating Variance Ratio (1-sec vs 60-sec) for each of the 85 days...")
    print("This requires loading all 70 available CSVs, please wait...\n")
    
    for i in range(1, 86):
        file_path = base_path.format(i)
        if os.path.exists(file_path):
            vr = calculate_daily_vr(file_path)
            days_vr.append(vr)
            valid_days.append(i)
            if len(valid_days) % 15 == 0:
                print(f"Processed {len(valid_days)} days...")
                
    print(f"\nSuccessfully processed all {len(valid_days)} available days.")
    
    # Reshape for scikit-learn
    X = np.array(days_vr).reshape(-1, 1)
    
    print("\nRunning K-Means (K=3) to mathematically discover regime thresholds...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_.flatten()
    
    # Sort clusters logically: Lowest VR = Mean Reverting, Highest = Momentum
    sorted_indices = np.argsort(centers)
    mapping = {
        sorted_indices[0]: 'Mean-Reverting',
        sorted_indices[1]: 'Random Walk',
        sorted_indices[2]: 'Momentum'
    }
    
    mapped_labels = [mapping[label] for label in labels]
    
    print("\n--- Cluster Centers Discovered by K-Means ---")
    for i in range(3):
        orig_label = sorted_indices[i]
        print(f"{mapping[orig_label]:<15}: VR Center = {centers[orig_label]:.4f}")
        
    print("\n--- Building Markov Transition Matrix ---")
    print("Testing Hypothesis: Do similar days follow each other?")
    
    state_idx = {'Mean-Reverting': 0, 'Random Walk': 1, 'Momentum': 2}
    transition_counts = np.zeros((3, 3))
    
    for idx in range(len(valid_days) - 1):
        current_day = valid_days[idx]
        next_day = valid_days[idx + 1]
        
        # Only count transitions if the days are consecutive (ignoring gaps like Day 64 to 80)
        if next_day == current_day + 1:
            current_state = mapped_labels[idx]
            next_state = mapped_labels[idx + 1]
            
            i = state_idx[current_state]
            j = state_idx[next_state]
            transition_counts[i, j] += 1
            
    # Convert counts to probabilities
    row_sums = transition_counts.sum(axis=1)
    transition_probs = np.zeros((3, 3))
    for i in range(3):
        if row_sums[i] > 0:
            transition_probs[i] = transition_counts[i] / row_sums[i]
            
    print("\nMarkov Transition Matrix (Probabilities):")
    print("From \\ To       | Mean-Revert | Random Walk | Momentum")
    print("-" * 55)
    for state, i in state_idx.items():
        print(f"{state:<15} | {transition_probs[i,0]:>10.1%} | {transition_probs[i,1]:>10.1%} | {transition_probs[i,2]:>10.1%}")

    print("\n--- Conclusion ---")
    print("If the diagonal values are heavily weighted (e.g., > 33%), your hypothesis is TRUE.")

if __name__ == "__main__":
    main()
