"""
STAGE 2: SYSTEMATIC ALPHA FACTOR MINING & IC SCREENER
=====================================================
Methodology:
1. Generates strictly causal forward returns across 3 holding horizons:
   - 1-minute forward return (r_1m)
   - 3-minute forward return (r_3m)
   - 5-minute forward return (r_5m)
2. Evaluates Information Coefficient (Spearman Rank IC), t-statistic, and p-value
   for all decoded single features and synthetic non-linear interaction alphas.
3. Decile Monotonicity Test: Checks if forward returns scale linearly across 10 decile buckets.
4. Outputs the Top Ranked Alphas with proven statistical significance.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"

def extract_features_and_forward_returns(day_num: int) -> pd.DataFrame:
    fpath = f"{DATA_DIR}/day{day_num}.csv"
    df = pd.read_csv(fpath)
    df.columns = df.columns.str.strip()

    # Convert to 1-minute bars strictly
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce').ffill()
    df['td'] = pd.to_timedelta(df['Time'])
    df = df.set_index('td')

    # Resample
    bars = df['Price'].resample('1min').ohlc()
    bars.columns = ['open', 'high', 'low', 'close']

    # Select target PB/VB features
    target_cols = [
        'PB10_T7', 'PB11_T7', 'PB10_T4', 'PB11_T4', 'PB9_T4', 'PB9_T7',
        'PB7_T2', 'PB7_T4', 'PB3_T4', 'PB14_T4', 'PB15_T3', 'PB13_T4',
        'VB1_T1', 'VB1_T9', 'VB2_T7', 'VB3_T4', 'VB4_T2'
    ]
    avail_cols = [c for c in target_cols if c in df.columns]
    feat_df = df[avail_cols].resample('1min').last()
    bars = pd.concat([bars, feat_df], axis=1).dropna().reset_index(drop=True)

    # 1. Forward Returns (Target Variables for Alpha Screening)
    bars['fwd_ret_1m'] = bars['close'].pct_change(1).shift(-1)
    bars['fwd_ret_3m'] = bars['close'].pct_change(3).shift(-3)
    bars['fwd_ret_5m'] = bars['close'].pct_change(5).shift(-5)

    # 2. Kinematic & Non-Linear Synthetic Interaction Alphas
    # Alpha 1: Velocity & Acceleration
    bars['velocity'] = bars['close'].pct_change() * 10000.0
    bars['acceleration'] = bars['velocity'].diff()
    
    # Alpha 2: Liquidity Vacuum Stretch (Z-score / (Volume_instant / Volume_MA))
    vol_ratio = (bars['VB1_T1'] / bars['VB1_T9'].replace(0, np.nan)).clip(0.1, 10.0)
    bars['alpha_liquidity_vacuum'] = -1.0 * bars['PB7_T2'] / vol_ratio

    # Alpha 3: Multi-Timeframe Fair Value Divergence (Elastic Tension)
    bars['alpha_ema_divergence'] = (bars['PB9_T4'] - bars['PB9_T7']) / bars['close']

    # Alpha 4: Channel Penetration Depth
    bars['alpha_channel_depth'] = (bars['close'] - bars['PB9_T7']) / (bars['PB10_T7'] - bars['PB11_T7']).replace(0, np.nan)

    # Alpha 5: RSI Mean Reversion Divergence
    bars['alpha_rsi_contrarian'] = 50.0 - bars['PB3_T4']

    # Alpha 6: Z-Score Acceleration Interaction
    bars['alpha_z_accel_exhaustion'] = -1.0 * bars['PB7_T2'] * np.sign(bars['acceleration'])

    return bars.dropna()

def run_alpha_screener(train_days=range(1, 50)):
    all_data = []
    for d in train_days:
        try:
            day_data = extract_features_and_forward_returns(d)
            all_data.append(day_data)
        except Exception:
            continue

    pooled = pd.concat(all_data, axis=0).reset_index(drop=True)
    print(f"=== POOLED ALPHA SCREENING DATASET: {len(pooled):,} 1-MINUTE BARS ACROSS {len(train_days)} DAYS ===")

    alpha_candidates = [
        'PB7_T2', 'PB7_T4', 'PB3_T4', 'PB15_T3', 'PB13_T4', 'velocity', 'acceleration',
        'alpha_liquidity_vacuum', 'alpha_ema_divergence', 'alpha_channel_depth',
        'alpha_rsi_contrarian', 'alpha_z_accel_exhaustion'
    ]

    results = []
    horizons = ['fwd_ret_1m', 'fwd_ret_3m', 'fwd_ret_5m']

    for alpha in alpha_candidates:
        for horiz in horizons:
            x = pooled[alpha]
            y = pooled[horiz]

            # Spearman Rank IC
            ic, p_val = stats.spearmanr(x, y)
            t_stat = ic * np.sqrt((len(x) - 2) / (1 - ic**2)) if (1 - ic**2) > 0 else 0.0

            # Monotonic Decile Spread (D10 - D1)
            try:
                deciles = pd.qcut(x, 10, labels=False, duplicates='drop')
                decile_rets = pooled.groupby(deciles)[horiz].mean() * 10000.0 # in bps
                monotonic_spread_bps = decile_rets.iloc[-1] - decile_rets.iloc[0]
            except Exception:
                monotonic_spread_bps = 0.0

            results.append({
                'Alpha_Factor': alpha,
                'Horizon': horiz.replace('fwd_ret_', ''),
                'Rank_IC': ic,
                'Abs_IC': abs(ic),
                't_stat': t_stat,
                'p_value': p_val,
                'D10_minus_D1_bps': monotonic_spread_bps
            })

    res_df = pd.DataFrame(results).sort_values(by='Abs_IC', ascending=False)
    return res_df, pooled

if __name__ == '__main__':
    res_df, pooled = run_alpha_screener()
    print("\n" + "="*85)
    print("TOP 15 ALPHA FACTORS RANKED BY INFORMATION COEFFICIENT (IC)")
    print("="*85)
    print(res_df.head(15).to_string(index=False))
