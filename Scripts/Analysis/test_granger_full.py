import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

def calc_rsi(series, window, method='wilder'):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    if method == 'wilder':
        avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    else:
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def run_full_granger():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 Data for Full Granger Causality Matrix...")
    df = pd.read_csv(file_path)
    
    # Target Y: 1-second log returns (stationary)
    df['LogRet'] = np.log(df['Price'] / df['Price'].shift(1))
    
    # Standardize on a 60-second window (T4) for all features to keep the test perfectly fair
    w = 60 
    
    print("Calculating all decoded features (Window = 60s)...")
    # 1. Trend Overlays
    df['ind_Max'] = df['Price'].rolling(w).max()       # PB10
    df['ind_Min'] = df['Price'].rolling(w).min()       # PB11
    
    # 2. Reversion Oscillators
    std = df['Price'].rolling(w).std(ddof=1)
    sma = df['Price'].rolling(w).mean()
    df['ind_ZScore'] = (df['Price'] - sma) / std       # PB7
    df['ind_RSI'] = calc_rsi(df['Price'], w, 'wilder') # PB3
    df['ind_LogRet_60'] = np.log(df['Price'] / df['Price'].shift(w)) # PB13
    
    # 3. Momentum
    denom = (df['ind_Max'] - df['ind_Min']).replace(0, np.nan)
    df['ind_Stoch'] = ((df['Price'] - df['ind_Min']) / denom) * 100 # PB15
    
    # 4. Volume Features
    base_vol = df['VB1_T1']
    df['ind_Vol_SMA'] = base_vol.rolling(w).mean()
    df['ind_Vol_StdDev'] = base_vol.rolling(w).std(ddof=1)
    
    features = {
        'Rolling Max (PB10)': 'ind_Max',
        'Rolling Min (PB11)': 'ind_Min',
        'Z-Score (PB7)': 'ind_ZScore',
        'Wilders RSI (PB3)': 'ind_RSI',
        'Rate of Change (PB13)': 'ind_LogRet_60',
        'Stochastic %K (PB15)': 'ind_Stoch',
        'Volume SMA (Baseline Liq)': 'ind_Vol_SMA',
        'Volume StdDev (Volatility)': 'ind_Vol_StdDev'
    }
    
    df_clean = df.dropna(subset=['LogRet'] + list(features.values()))
    
    lags_to_test = [5, 15, 30]
    
    print("\n--- FULL GRANGER CAUSALITY TEST RESULTS ---")
    print("Testing if each feature Granger-causes 1-sec Price Returns.")
    print("✅ = p < 0.05 (Statistically Significant Predictive Power)\n")
    
    for name, col in features.items():
        print(f"Testing: {name}")
        data = df_clean[['LogRet', col]]
        res = grangercausalitytests(data, maxlag=lags_to_test, verbose=False)
        
        for lag in lags_to_test:
            p_val = res[lag][0]['ssr_ftest'][1]
            f_stat = res[lag][0]['ssr_ftest'][0]
            status = "✅ SIGNIFICANT" if p_val < 0.05 else "❌ NOT Sig"
            print(f"  Lag {lag:2}s -> F-Stat: {f_stat:6.2f} | p-value: {p_val:.4f} | {status}")
        print("")

if __name__ == "__main__":
    run_full_granger()
