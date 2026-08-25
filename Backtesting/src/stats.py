import pandas as pd
import numpy as np
import scipy.stats as stats

def compute_descriptive_stats(df: pd.DataFrame) -> dict:
    """
    Computes per-day statistics: mean, median, std, skew, kurtosis of price and returns.
    """
    if 'Price' not in df.columns:
        return {}
        
    prices = df['Price'].dropna()
    
    # Calculate 1-second, 1-minute, and 5-minute log returns
    # Assuming 1 row = 1 second.
    returns_1s = np.log(prices / prices.shift(1)).dropna()
    returns_1m = np.log(prices / prices.shift(60)).dropna()
    returns_5m = np.log(prices / prices.shift(300)).dropna()
    
    stats_dict = {
        'price_mean': prices.mean(),
        'price_median': prices.median(),
        'price_std': prices.std(),
        'price_skew': prices.skew(),
        'price_kurtosis': prices.kurtosis(),
        
        'ret_1s_mean': returns_1s.mean(),
        'ret_1s_std': returns_1s.std(),
        'ret_1s_skew': returns_1s.skew(),
        'ret_1s_kurtosis': returns_1s.kurtosis(),
        
        # 1-lag Autocorrelation for Microstructure noise (bid-ask bounce)
        # We expect this to be negative in high-frequency data
        'ret_1s_acf_lag1': returns_1s.autocorr(lag=1)
    }
    return stats_dict

def test_normality(returns: pd.Series, sample_size: int = 5000):
    """
    Tests for normality using Jarque-Bera and Shapiro-Wilk.
    Shapiro-Wilk can be slow on very large arrays, so we can sample if needed.
    """
    if len(returns) == 0:
        return None
        
    # Drop NaNs and infinites
    clean_rets = returns.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Jarque-Bera (Tests skewness and kurtosis against normal distribution)
    jb_stat, jb_p = stats.jarque_bera(clean_rets)
    
    # Shapiro-Wilk (Restricted to max 5000 samples for accuracy/speed usually)
    if len(clean_rets) > sample_size:
        sw_sample = clean_rets.sample(sample_size, random_state=42)
    else:
        sw_sample = clean_rets
        
    sw_stat, sw_p = stats.shapiro(sw_sample)
    
    return {
        'jarque_bera_stat': jb_stat,
        'jarque_bera_p': jb_p,
        'shapiro_stat': sw_stat,
        'shapiro_p': sw_p
    }

def sigma_event_analysis(returns: pd.Series):
    """
    Counts how many observations fall outside 1, 2, and 3 standard deviations.
    """
    clean_rets = returns.replace([np.inf, -np.inf], np.nan).dropna()
    mu = clean_rets.mean()
    sigma = clean_rets.std()
    
    # Z-scores
    z_scores = (clean_rets - mu) / sigma
    
    events = {
        'total_obs': len(clean_rets),
        'outside_1_sigma': (z_scores.abs() > 1).sum(),
        'outside_2_sigma': (z_scores.abs() > 2).sum(),
        'outside_3_sigma': (z_scores.abs() > 3).sum()
    }
    
    # Expected in a normal distribution:
    # 1 sigma: ~31.73%
    # 2 sigma: ~4.55%
    # 3 sigma: ~0.27%
    events['expected_3_sigma'] = int(len(clean_rets) * 0.0027)
    
    return events
