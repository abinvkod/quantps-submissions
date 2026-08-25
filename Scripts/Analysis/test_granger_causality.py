import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

def calc_rsi(series, window):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/window, adjust=False).mean()
    return 100 - (100 / (1 + gain / loss))

def run_granger():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data...")
    df = pd.read_csv(file_path)
    
    # Target Y: 1-second log returns (Must be stationary for Granger math to work)
    df['LogRet'] = np.log(df['Price'] / df['Price'].shift(1))
    
    # Predictors X:
    df['PB10_T7'] = df['Price'].rolling(300).max()  # Price Ceiling (5-min)
    df['PB3_T4'] = calc_rsi(df['Price'], 60)        # RSI (1-min)
    df['Volume'] = df['VB1_T1']                     # Raw Volume Proxy
    
    df_clean = df.dropna(subset=['LogRet', 'PB10_T7', 'PB3_T4', 'Volume'])
    
    features = {
        'Price Channel Ceiling (PB10_T7)': 'PB10_T7',
        'RSI Oscillator (PB3_T4)': 'PB3_T4',
        'Raw Volume Proxy (VB1_T1)': 'Volume'
    }
    
    print("\n--- GRANGER CAUSALITY TEST RESULTS ---")
    print("Null Hypothesis (H0): The Feature does NOT Granger-cause Price Returns.")
    print("If p-value < 0.05, we reject H0 (Meaning the feature provides UNIQUE predictive power).\n")
    
    # We will test if the features from 5, 15, and 30 seconds ago help predict the return RIGHT NOW.
    lags_to_test = [5, 15, 30]
    
    for name, col in features.items():
        print(f"Testing: {name}")
        # grangercausalitytests expects a 2D array [Target, Predictor]
        data = df_clean[['LogRet', col]]
        
        # Run test
        res = grangercausalitytests(data, maxlag=lags_to_test, verbose=False)
        
        for lag in lags_to_test:
            # Extract F-test p-value and F-stat
            p_val = res[lag][0]['ssr_ftest'][1]
            f_stat = res[lag][0]['ssr_ftest'][0]
            
            status = "✅ SIGNIFICANT (Granger-Causes Price)" if p_val < 0.05 else "❌ NOT Significant"
            print(f"  Lag {lag:2}s -> F-Stat: {f_stat:6.2f} | p-value: {p_val:.4f} | {status}")
        print("")

if __name__ == "__main__":
    run_granger()
