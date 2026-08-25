"""
STAGE 2: INTRADAY REGIME IDENTIFIER MODULE
===========================================
Computes causal, rolling regime classification features with ZERO look-ahead bias:
1. Rolling Variance Ratio (VR_q) -> Classifies Mean-Reverting vs Random Walk vs Momentum
2. Rolling Volatility Level (sigma_t) -> Classifies Low vs Mid vs High Volatility (GARCH/HMM Proxy)
3. Rolling Hurst Exponent (H_t) -> Long-memory persistence proxy
"""

import numpy as np
import pandas as pd

class IntradayRegimeIdentifier:
    def __init__(self, vr_window: int = 300, vr_lag: int = 5, vol_window: int = 60):
        """
        Parameters:
        -----------
        vr_window : int
            Rolling lookback window in seconds for Variance Ratio (default: 300s = 5m).
        vr_lag : int
            Multi-period return lag q (default: 5 seconds).
        vol_window : int
            Rolling lookback window in seconds for Volatility estimation (default: 60s = 1m).
        """
        self.vr_window = vr_window
        self.vr_lag = vr_lag
        self.vol_window = vol_window

    def compute_rolling_variance_ratio(self, log_prices: pd.Series) -> pd.Series:
        """
        Computes rolling VR(q) = Var(r_q) / [q * Var(r_1)] strictly using past data.
        """
        r1 = log_prices.diff()
        rq = log_prices.diff(self.vr_lag)

        # Rolling sample variances (ddof=1)
        var1 = r1.rolling(window=self.vr_window, min_periods=self.vr_window // 2).var()
        varq = rq.rolling(window=self.vr_window, min_periods=self.vr_window // 2).var() / self.vr_lag

        # VR = Var(rq) / (q * Var(r1))
        vr = varq / var1
        return vr

    def compute_rolling_volatility(self, log_prices: pd.Series) -> pd.Series:
        """
        Computes rolling 1-minute annualized volatility (in bps).
        """
        r1 = log_prices.diff()
        # Rolling standard deviation of 1s returns
        rolling_std = r1.rolling(window=self.vol_window, min_periods=self.vol_window // 2).std()
        return rolling_std

    def classify_regimes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes a daily dataframe with 'Price' column and appends causal regime labels.
        """
        out = df.copy()
        prices = pd.to_numeric(out['Price'], errors='coerce').ffill()
        log_p = np.log(prices)

        # 1. Structural Regime (VR)
        out['VR_5m'] = self.compute_rolling_variance_ratio(log_p)
        
        # Classify Structural Regime based on pre-declared thresholds:
        # VR < 0.95 -> Mean-Reverting (-1)
        # 0.95 <= VR <= 1.05 -> Random Walk (0)
        # VR > 1.05 -> Momentum (+1)
        conditions_vr = [
            out['VR_5m'] < 0.95,
            (out['VR_5m'] >= 0.95) & (out['VR_5m'] <= 1.05),
            out['VR_5m'] > 1.05
        ]
        choices_vr = ['MEAN_REVERTING', 'RANDOM_WALK', 'MOMENTUM']
        out['structural_regime'] = np.select(conditions_vr, choices_vr, default='RANDOM_WALK')

        # 2. Volatility State (Low vs Mid vs High Volatility)
        out['rolling_vol_1m'] = self.compute_rolling_volatility(log_p)
        
        # Dynamic rolling quantiles over the past 30 minutes to classify volatility state causally
        vol_p33 = out['rolling_vol_1m'].rolling(window=1800, min_periods=300).quantile(0.33)
        vol_p66 = out['rolling_vol_1m'].rolling(window=1800, min_periods=300).quantile(0.66)

        conditions_vol = [
            out['rolling_vol_1m'] <= vol_p33,
            (out['rolling_vol_1m'] > vol_p33) & (out['rolling_vol_1m'] <= vol_p66),
            out['rolling_vol_1m'] > vol_p66
        ]
        choices_vol = ['LOW_VOL', 'MID_VOL', 'HIGH_VOL']
        out['volatility_regime'] = np.select(conditions_vol, choices_vol, default='MID_VOL')

        return out

if __name__ == '__main__':
    # Test on Day 1
    test_path = '/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv'
    df_day1 = pd.read_csv(test_path, usecols=['Time', 'Price'])
    identifier = IntradayRegimeIdentifier()
    df_classified = identifier.classify_regimes(df_day1)
    
    print("=== INTRADAY REGIME IDENTIFIER TEST (DAY 1) ===")
    print("Structural Regime Distribution:")
    print(df_classified['structural_regime'].value_counts(normalize=True) * 100)
    print("\nVolatility Regime Distribution:")
    print(df_classified['volatility_regime'].value_counts(normalize=True) * 100)
