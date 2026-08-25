import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

def run_permutation_test():
    # We will test the top predictor (PB10_T7) from Day 46 (Mean-Reverting)
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day46.csv"
    print("Loading Day 46 data...")
    df = pd.read_csv(file_path)
    
    target_col = 'Fwd_5m'
    feature_col = 'PB10_T7'
    
    # Calculate 5-min forward return
    df[target_col] = df['Price'].shift(-300) / df['Price'] - 1
    df_clean = df.dropna(subset=[target_col, feature_col])
    
    X = df_clean[[feature_col]]
    y = df_clean[target_col].values
    
    print(f"Testing statistical significance of {feature_col} predicting {target_col}...")
    
    # 1. Calculate Actual MI
    actual_mi = mutual_info_regression(X, y, random_state=42)[0]
    print(f"Actual MI Score: {actual_mi:.5f}")
    
    # 2. Run Permutation Test (Shuffle Test)
    n_permutations = 100
    print(f"\nRunning Permutation Test ({n_permutations} shuffles to simulate pure noise)...")
    print("If our actual score beats the noise 95% of the time, p < 0.05.")
    
    null_mi_scores = []
    rng = np.random.default_rng(42)
    
    for i in range(n_permutations):
        # We completely shuffle the target variable, destroying any real relationship
        y_shuffled = rng.permutation(y)
        shuffled_mi = mutual_info_regression(X, y_shuffled, random_state=42)[0]
        null_mi_scores.append(shuffled_mi)
        
        if (i+1) % 25 == 0:
            print(f"  Completed {i+1}/{n_permutations} random shuffles...")
            
    # 3. Calculate p-value
    null_mi_scores = np.array(null_mi_scores)
    
    # How many times did pure random noise beat or equal our actual score?
    extreme_cases = np.sum(null_mi_scores >= actual_mi)
    
    # Standard formula for permutation p-value
    p_value = (extreme_cases + 1) / (n_permutations + 1)
    
    max_noise_mi = np.max(null_mi_scores)
    mean_noise_mi = np.mean(null_mi_scores)
    
    print("\n--- PERMUTATION TEST RESULTS ---")
    print(f"Noise Average MI Score : {mean_noise_mi:.5f}")
    print(f"Noise Maximum MI Score : {max_noise_mi:.5f}")
    print(f"Actual Feature MI Score: {actual_mi:.5f}")
    print(f"p-value                : {p_value:.5f}")
    
    if p_value < 0.05:
        print("\n*** CONCLUSION: p-value < 0.05 ***")
        print("The predictive power is STATISTICALLY SIGNIFICANT.")
        print("The relationship is real and cannot be explained by random chance.")
    else:
        print("\n*** CONCLUSION: p-value >= 0.05 ***")
        print("The predictive power is NOT significant. It is likely random noise.")

if __name__ == "__main__":
    run_permutation_test()
