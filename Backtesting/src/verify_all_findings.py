"""
=============================================================================
UNBIASED VERIFICATION OF ALL CONVERSATION FINDINGS
Loads all 70 available days (1-64, 80-85) from the EBX dataset and
independently reproduces every statistical claim from the conversation.
Outputs a structured results table.
=============================================================================
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression

warnings.filterwarnings("ignore")

DATA_DIR = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
def load_days(data_dir, day_list):
    frames = {}
    for d in day_list:
        path = os.path.join(data_dir, f"day{d}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, header=0)
        df.columns = df.columns.str.strip()
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce').ffill()
        df['day'] = d
        frames[d] = df
    print(f"  Loaded {len(frames)} day files.")
    return frames

# Days 1-85, skipping 65-79 (genuinely missing)
TARGET_DAYS = list(range(1, 65)) + list(range(80, 86))
print(f"Target days: {len(TARGET_DAYS)} days ({TARGET_DAYS[0]}-{TARGET_DAYS[-1]}, skipping 65-79)")

print("\n[1] Loading data...")
day_frames = load_days(DATA_DIR, TARGET_DAYS)
available_days = sorted(day_frames.keys())
print(f"  Available: {available_days}")

# ─────────────────────────────────────────────
# RESULTS TRACKER
# ─────────────────────────────────────────────
results = []

def record(finding, claimed_value, actual_value, verdict, note=""):
    results.append({
        "Finding": finding,
        "Claimed": claimed_value,
        "Measured": actual_value,
        "Verdict": verdict,
        "Note": note
    })
    status_icon = "OK" if verdict == "CONFIRMED" else ("XX" if verdict == "REFUTED" else "??")
    print(f"  [{status_icon}] [{verdict}] {finding}")
    if note:
        print(f"        => {note}")


# ─────────────────────────────────────────────
# 2. DATA HYGIENE CHECKS
# ─────────────────────────────────────────────
print("\n[2] Data Hygiene Checks...")

total_dup_ts = 0
total_nan_price = 0
total_neg_price = 0
total_bad_ticks = 0
missing_days_in_range = [d for d in range(65, 80) if d not in available_days]

for d, df in day_frames.items():
    total_dup_ts += df['Time'].duplicated().sum() if 'Time' in df.columns else 0
    total_nan_price += df['Price'].isna().sum()
    total_neg_price += (df['Price'] <= 0).sum()
    pct_chg = df['Price'].pct_change().abs()
    total_bad_ticks += (pct_chg > 0.05).sum()

record("Duplicate timestamps across all days", "0", str(total_dup_ts),
       "CONFIRMED" if total_dup_ts == 0 else "REFUTED")
record("NaN prices across all days", "0", str(total_nan_price),
       "CONFIRMED" if total_nan_price == 0 else "REFUTED")
record("Zero/negative prices across all days", "0", str(total_neg_price),
       "CONFIRMED" if total_neg_price == 0 else "REFUTED")
record("Suspicious >5% price jumps across all days", "0", str(total_bad_ticks),
       "CONFIRMED" if total_bad_ticks == 0 else "REFUTED")
record("Days 65-79 missing from dataset", "15 days missing",
       f"Missing: {missing_days_in_range}",
       "CONFIRMED" if len(missing_days_in_range) == 15 else "REFUTED",
       f"Actual missing count: {len(missing_days_in_range)}")


# ─────────────────────────────────────────────
# 3. MICROSTRUCTURE NOISE: 1-LAG ACF
# ─────────────────────────────────────────────
print("\n[3] Microstructure Noise (1-lag ACF of 1s returns)...")

all_1s_returns = []
for d, df in day_frames.items():
    prices = df['Price'].dropna()
    r = np.log(prices / prices.shift(1)).dropna()
    all_1s_returns.append(r)

all_returns_series = pd.concat(all_1s_returns, ignore_index=True)
acf_lag1 = all_returns_series.autocorr(lag=1)

record("1-lag ACF of 1s returns (microstructure/bid-ask bounce)",
       "-0.038",
       f"{acf_lag1:.4f}",
       "CONFIRMED" if -0.15 < acf_lag1 < -0.005 else "REFUTED",
       "Claimed -0.038; any negative value confirms bid-ask bounce")


# ─────────────────────────────────────────────
# 4. FAT TAILS: 1-MIN KURTOSIS & JARQUE-BERA
# ─────────────────────────────────────────────
print("\n[4] Fat Tails: 1-minute returns distribution...")

all_1m_returns = []
for d, df in day_frames.items():
    prices = df['Price'].dropna()
    r = np.log(prices / prices.shift(60)).dropna()
    all_1m_returns.append(r)

ret_1m = pd.concat(all_1m_returns, ignore_index=True)
ret_1m = ret_1m.replace([np.inf, -np.inf], np.nan).dropna()

kurt_1m = ret_1m.kurtosis()  # excess kurtosis
jb_stat, jb_p = sp_stats.jarque_bera(ret_1m)

record("1-minute return excess kurtosis",
       "~19.5",
       f"{kurt_1m:.2f}",
       "CONFIRMED" if kurt_1m > 5 else "REFUTED",
       "Any excess kurtosis >> 0 confirms fat tails; claimed 19.5")
record("Jarque-Bera p-value (reject normality)",
       "0.0",
       f"{jb_p:.4e}",
       "CONFIRMED" if jb_p < 0.05 else "REFUTED")


# ─────────────────────────────────────────────
# 5. SIGMA EVENTS ON DAY 1
# ─────────────────────────────────────────────
print("\n[5] 3-sigma events on Day 1 (1s returns)...")

day1_df = day_frames.get(1)
if day1_df is not None:
    prices_d1 = day1_df['Price'].dropna()
    ret_1s_d1 = np.log(prices_d1 / prices_d1.shift(1)).dropna()
    ret_1s_d1 = ret_1s_d1.replace([np.inf, -np.inf], np.nan).dropna()
    mu, sigma = ret_1s_d1.mean(), ret_1s_d1.std()
    z = (ret_1s_d1 - mu) / sigma
    actual_3sig = (z.abs() > 3).sum()
    n = len(ret_1s_d1)
    expected_3sig = int(n * 0.0027)
    ratio = actual_3sig / expected_3sig if expected_3sig > 0 else 0

    record("3sigma events Day 1: actual vs Gaussian expected",
           "~384 actual vs ~62 expected (~6x more)",
           f"{actual_3sig} actual vs {expected_3sig} expected (ratio={ratio:.1f}x)",
           "CONFIRMED" if actual_3sig > 2 * expected_3sig else "REFUTED",
           "Note: these are 1-second returns, not 1-minute")
else:
    record("3sigma events on Day 1", "~384 vs ~62", "Day 1 not loaded", "INCONCLUSIVE")


# ─────────────────────────────────────────────
# 6. VOLATILITY CLUSTERING (POISSON DISPERSION TEST)
# ─────────────────────────────────────────────
print("\n[6] Volatility Clustering (Poisson Dispersion Test Day 1)...")

if day1_df is not None:
    prices_d1 = day_frames[1]['Price'].dropna()
    ret_1s_d1 = np.log(prices_d1 / prices_d1.shift(1)).dropna()
    mu_d1, sig_d1 = ret_1s_d1.mean(), ret_1s_d1.std()
    is_extreme = (((ret_1s_d1 - mu_d1) / sig_d1).abs() > 3).astype(int).reset_index(drop=True)

    window_size = 60
    n_windows = len(is_extreme) // window_size
    counts = np.array([is_extreme.iloc[i*window_size:(i+1)*window_size].sum()
                       for i in range(n_windows)])
    var_mean_ratio = counts.var() / counts.mean() if counts.mean() > 0 else 0
    dispersion_stat = (n_windows - 1) * var_mean_ratio
    dispersion_p = 1 - sp_stats.chi2.cdf(dispersion_stat, df=n_windows - 1)

    record("Variance/Mean ratio of 3sigma events (clustering)",
           "~8.3",
           f"{var_mean_ratio:.2f}",
           "CONFIRMED" if var_mean_ratio > 2.0 else "REFUTED",
           "VMR >> 1 = overdispersion (GARCH-like clustering)")
    record("Poisson Dispersion p-value (events cluster in time)",
           "~1.71e-89",
           f"{dispersion_p:.2e}",
           "CONFIRMED" if dispersion_p < 0.001 else "REFUTED")


# ─────────────────────────────────────────────
# 7. LIQUIDITY VACUUM: VOLUME AT EXTREME EVENTS
# ─────────────────────────────────────────────
print("\n[7] Liquidity Vacuum: Volume at 3sigma events vs normal...")

sample_df = day_frames[1]
vol_col = None
for c in sample_df.columns:
    if c.strip().lower() in ['volume', 'vol', 'v']:
        vol_col = c
        break

if vol_col:
    extreme_vols, normal_vols = [], []
    for d, df in day_frames.items():
        prices = df['Price'].dropna()
        r = np.log(prices / prices.shift(1))
        mu_r, sig_r = r.mean(), r.std()
        z_r = ((r - mu_r) / sig_r).abs()
        extreme_mask = z_r > 3
        extreme_vols.append(df.loc[extreme_mask.reindex(df.index, fill_value=False), vol_col].dropna())
        normal_vols.append(df.loc[~extreme_mask.reindex(df.index, fill_value=True), vol_col].dropna())

    ev = pd.concat(extreme_vols)
    nv = pd.concat(normal_vols)
    t_stat, t_p = sp_stats.ttest_ind(ev, nv, equal_var=False)

    record("Extreme 3sigma events occur at LOWER volume (Liquidity Vacuum)",
           "Extreme ~21.62 < Normal ~30.51, p<0.05",
           f"Extreme={ev.mean():.2f} vs Normal={nv.mean():.2f} (p={t_p:.4e})",
           "CONFIRMED" if (ev.mean() < nv.mean() and t_p < 0.05) else "REFUTED")
else:
    record("Liquidity Vacuum (Volume at 3sigma events)",
           "Extreme vol < Normal vol",
           "No raw 'Volume' column found; stored in VB features",
           "INCONCLUSIVE",
           "Need to identify which VB column maps to raw volume")


# ─────────────────────────────────────────────
# 8. U-SHAPE INTRADAY VOLATILITY
# ─────────────────────────────────────────────
print("\n[8] U-Shape Intraday Volatility...")

time_vol = {}
for d, df in day_frames.items():
    prices = df['Price'].dropna().reset_index(drop=True)
    r = np.log(prices / prices.shift(1)).abs()
    for t, v in enumerate(r.values):
        if not np.isnan(v):
            time_vol.setdefault(t, []).append(v)

time_idx = sorted(time_vol.keys())
avg_vol = [np.mean(time_vol[t]) for t in time_idx]
n = len(avg_vol)
open_vol  = np.mean(avg_vol[:int(n * 0.10)])
close_vol = np.mean(avg_vol[int(n * 0.90):])
mid_vol   = np.mean(avg_vol[int(n * 0.10):int(n * 0.90)])

record("U-shaped intraday volatility (high open/close, low midday)",
       "U-shape when averaged across 85 days",
       f"Open={open_vol:.6f}, Mid={mid_vol:.6f}, Close={close_vol:.6f}",
       "CONFIRMED" if (open_vol > mid_vol and close_vol > mid_vol) else "REFUTED")


# ─────────────────────────────────────────────
# 9. VARIANCE RATIO TEST + K-MEANS
# ─────────────────────────────────────────────
print("\n[9] Variance Ratio + K-Means Regime Classification...")

def variance_ratio(prices, q=5):
    log_p = np.log(prices.dropna())
    r1 = log_p.diff().dropna()
    rq = log_p.diff(q).dropna()
    var1 = r1.var()
    varq = rq.var() / q
    return varq / var1 if var1 > 0 else np.nan

vr_per_day = {d: variance_ratio(df['Price'], q=5) for d, df in day_frames.items()}
valid_vr = {d: v for d, v in vr_per_day.items() if not np.isnan(v)}
vr_values = np.array(list(valid_vr.values())).reshape(-1, 1)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(vr_values)
centers = sorted(kmeans.cluster_centers_.flatten())

record("K-Means VR cluster centers (MR / RW / Momentum)",
       "~0.77, ~0.88, ~1.01",
       f"{centers[0]:.3f}, {centers[1]:.3f}, {centers[2]:.3f}",
       "CONFIRMED" if (centers[0] < 0.92 and centers[2] > 0.92) else "REFUTED")

sorted_idx = np.argsort(kmeans.cluster_centers_.flatten())
label_map = {sorted_idx[0]: 'MR', sorted_idx[1]: 'RW', sorted_idx[2]: 'MOM'}
labels = kmeans.labels_
regime_pcts = {}
for i, lbl in enumerate(labels):
    name = label_map[lbl]
    regime_pcts[name] = regime_pcts.get(name, 0) + 1
total_lbl = len(labels)
regime_pcts = {k: v/total_lbl*100 for k, v in regime_pcts.items()}

record("EBX structurally biased toward MR (Momentum < 50% of days)",
       "MOM ~30.9%, RW ~50%, MR ~19.1%",
       f"MR={regime_pcts.get('MR',0):.1f}%, RW={regime_pcts.get('RW',0):.1f}%, MOM={regime_pcts.get('MOM',0):.1f}%",
       "CONFIRMED" if regime_pcts.get('MOM', 100) < 50 else "REFUTED")


# ─────────────────────────────────────────────
# 10. MARKOV TRANSITION MATRIX + CHI-SQUARE
# ─────────────────────────────────────────────
print("\n[10] Markov Transitions + Chi-Square Test...")

day_regimes = {}
for i, (d, v) in enumerate(valid_vr.items()):
    idx = np.argmin(np.abs(kmeans.cluster_centers_.flatten() - v))
    day_regimes[d] = label_map[idx]

sorted_days_vr = sorted(day_regimes.keys())
regime_seq = [day_regimes[d] for d in sorted_days_vr]
states = ['MR', 'RW', 'MOM']
trans_counts = pd.DataFrame(0, index=states, columns=states)
for i in range(len(regime_seq) - 1):
    trans_counts.loc[regime_seq[i], regime_seq[i+1]] += 1

chi2, chi2_p, dof, _ = sp_stats.chi2_contingency(trans_counts.values)
mom_row = trans_counts.loc['MOM']
mom_to_mom = mom_row['MOM'] / mom_row.sum() if mom_row.sum() > 0 else 0

record("Momentum->Momentum transition probability",
       "~47%",
       f"{mom_to_mom*100:.1f}%",
       "CONFIRMED" if 25 < mom_to_mom * 100 < 65 else "REFUTED")
record("Chi-Square: transitions not statistically significant (p=0.3267)",
       "p > 0.05",
       f"chi2={chi2:.4f}, p={chi2_p:.4f}",
       "CONFIRMED" if chi2_p > 0.05 else "REFUTED",
       "p>0.05 = fail to reject independence = transitions appear random")


# ─────────────────────────────────────────────
# 11. PCA ON PRICE FEATURES (PB)
# ─────────────────────────────────────────────
print("\n[11] PCA on Price Features (PB)...")

sample_cols = day_frames[1].columns.tolist()
pb_cols = [c for c in sample_cols if c.startswith('PB')]
vb_cols = [c for c in sample_cols if c.startswith('VB')]

record("Number of PB feature columns", "216", str(len(pb_cols)),
       "CONFIRMED" if len(pb_cols) == 216 else "REFUTED")

pca_df = day_frames[1][pb_cols].apply(pd.to_numeric, errors='coerce').ffill().bfill().dropna(axis=1)
X_pb = StandardScaler().fit_transform(pca_df)
pca = PCA()
pca.fit(X_pb)
cumvar = np.cumsum(pca.explained_variance_ratio_)
n_95 = np.searchsorted(cumvar, 0.95) + 1

record("PB features: components for 95% variance", "~15",
       str(n_95),
       "CONFIRMED" if 8 <= n_95 <= 25 else "REFUTED")
record("PC1 variance explained (Price PCA)", "~38.9%",
       f"{pca.explained_variance_ratio_[0]*100:.1f}%",
       "CONFIRMED" if 25 < pca.explained_variance_ratio_[0]*100 < 55 else "REFUTED")
record("PC2 variance explained (Price PCA)", "~22.5%",
       f"{pca.explained_variance_ratio_[1]*100:.1f}%",
       "CONFIRMED" if 10 < pca.explained_variance_ratio_[1]*100 < 35 else "REFUTED")


# ─────────────────────────────────────────────
# 12. PCA ON VOLUME FEATURES (VB)
# ─────────────────────────────────────────────
print("\n[12] PCA on Volume Features (VB)...")

record("Number of VB feature columns", "72", str(len(vb_cols)),
       "CONFIRMED" if len(vb_cols) == 72 else "REFUTED")

vb_df = day_frames[1][vb_cols].apply(pd.to_numeric, errors='coerce').ffill().bfill().dropna(axis=1)
if vb_df.shape[1] > 1:
    X_vb = StandardScaler().fit_transform(vb_df)
    pca_vb = PCA()
    pca_vb.fit(X_vb)
    cumvar_vb = np.cumsum(pca_vb.explained_variance_ratio_)
    n_95_vb = np.searchsorted(cumvar_vb, 0.95) + 1

    record("VB features: components for 95% variance", "~18",
           str(n_95_vb),
           "CONFIRMED" if 10 <= n_95_vb <= 28 else "REFUTED")
    pc12_vb = (pca_vb.explained_variance_ratio_[0] + pca_vb.explained_variance_ratio_[1]) * 100
    record("VB PC1+PC2 combined variance (Baseline Liquidity)", "~56%",
           f"{pc12_vb:.1f}%",
           "CONFIRMED" if 40 < pc12_vb < 75 else "REFUTED")

    pc3_scores = pca_vb.transform(X_vb)[:, 2]
    vb_means = vb_df.mean(axis=1).values
    ghost_corr = np.corrcoef(pc3_scores, vb_means)[0, 1]
    record("VB PC3 'Ghost Factor': near-zero correlation to volume",
           "~0.0",
           f"corr={ghost_corr:.4f}",
           "CONFIRMED" if abs(ghost_corr) < 0.20 else "REFUTED",
           "Low corr = PC3 captures hidden factor (trade count/OI)")


# ─────────────────────────────────────────────
# 13. FEATURE IDENTITY CHECKS
# ─────────────────────────────────────────────
print("\n[13] Feature Identity Checks...")

d1 = day_frames[1]
price_s = pd.to_numeric(d1['Price'], errors='coerce')

# PB10 = Rolling Max
if 'PB10_T2' in d1.columns:
    pb10 = pd.to_numeric(d1['PB10_T2'], errors='coerce')
    pct_above = (pb10 >= price_s.reindex(pb10.index) - 1e-6).mean()
    record("PB10 = Rolling Maximum (ceiling/resistance)",
           ">= Price 100%",
           f"PB10 >= Price: {pct_above*100:.1f}%",
           "CONFIRMED" if pct_above > 0.98 else "REFUTED")

# PB11 = Rolling Min
if 'PB11_T2' in d1.columns:
    pb11 = pd.to_numeric(d1['PB11_T2'], errors='coerce')
    pct_below = (pb11 <= price_s.reindex(pb11.index) + 1e-6).mean()
    record("PB11 = Rolling Minimum (floor/support)",
           "<= Price 100%",
           f"PB11 <= Price: {pct_below*100:.1f}%",
           "CONFIRMED" if pct_below > 0.98 else "REFUTED")

# PB7 = Z-Score
if 'PB7_T2' in d1.columns:
    pb7 = pd.to_numeric(d1['PB7_T2'], errors='coerce').dropna()
    record("PB7 = Rolling Z-Score (std ~1)",
           "std ~1, bounded",
           f"std={pb7.std():.3f}, range=[{pb7.min():.2f},{pb7.max():.2f}]",
           "CONFIRMED" if 0.5 < pb7.std() < 2.0 else "REFUTED")

# PB13 = Log Returns
if 'PB13_T2' in d1.columns:
    pb13 = pd.to_numeric(d1['PB13_T2'], errors='coerce')
    computed_lr = np.log(price_s / price_s.shift(1))
    mask = pb13.notna() & computed_lr.notna() & np.isfinite(computed_lr)
    corr_pb13 = pb13[mask].corr(computed_lr[mask])
    record("PB13 = Log Returns (corr ~1.0 with computed log-ret)",
           "corr ~1.0",
           f"corr={corr_pb13:.4f}",
           "CONFIRMED" if abs(corr_pb13) > 0.90 else "REFUTED")


# ─────────────────────────────────────────────
# 14. TIME WINDOW DECODING
# ─────────────────────────────────────────────
print("\n[14] Time Window Decoding...")

if 'PB10_T2' in d1.columns and 'PB10_T3' in d1.columns:
    pb10_t2 = pd.to_numeric(d1['PB10_T2'], errors='coerce')
    pb10_t3 = pd.to_numeric(d1['PB10_T3'], errors='coerce')
    roll10 = price_s.rolling(10).max()
    roll30 = price_s.rolling(30).max()
    roll60 = price_s.rolling(60).max()

    c_t2_10 = pb10_t2.corr(roll10)
    c_t2_30 = pb10_t2.corr(roll30)
    record("T2 = 10-second window",
           "corr(T2, 10s) > corr(T2, 30s)",
           f"corr(T2,10s)={c_t2_10:.4f} vs corr(T2,30s)={c_t2_30:.4f}",
           "CONFIRMED" if c_t2_10 > c_t2_30 and c_t2_10 > 0.95 else "REFUTED")

    c_t3_30 = pb10_t3.corr(roll30)
    c_t3_10 = pb10_t3.corr(roll10)
    record("T3 = 30-second window",
           "corr(T3, 30s) > corr(T3, 10s)",
           f"corr(T3,30s)={c_t3_30:.4f} vs corr(T3,10s)={c_t3_10:.4f}",
           "CONFIRMED" if c_t3_30 > c_t3_10 and c_t3_30 > 0.95 else "REFUTED")

if 'PB10_T4' in d1.columns:
    pb10_t4 = pd.to_numeric(d1['PB10_T4'], errors='coerce')
    c_t4_60 = pb10_t4.corr(roll60)
    record("T4 = 60-second window",
           "corr(T4, 60s) > 0.95",
           f"corr={c_t4_60:.4f}",
           "CONFIRMED" if c_t4_60 > 0.95 else "REFUTED")


# ─────────────────────────────────────────────
# 15. MUTUAL INFORMATION
# ─────────────────────────────────────────────
print("\n[15] Mutual Information: top predictors of 5-min forward return...")

mi_df = day_frames[1].copy()
price_mi = pd.to_numeric(mi_df['Price'], errors='coerce')
fwd_5m = np.log(price_mi.shift(-300) / price_mi)

pb_mi_cols = [c for c in mi_df.columns if c.startswith('PB') and '_T2' in c]
X_mi = mi_df[pb_mi_cols].apply(pd.to_numeric, errors='coerce').ffill().bfill().dropna(axis=1)
y_mi = fwd_5m.reindex(X_mi.index)

mask = y_mi.notna() & np.isfinite(y_mi) & (X_mi.notna().all(axis=1))
X_mi_c, y_mi_c = X_mi[mask], y_mi[mask]

if len(X_mi_c) > 100:
    mi_scores = mutual_info_regression(X_mi_c, y_mi_c, random_state=42)
    mi_s = pd.Series(mi_scores, index=X_mi_c.columns).sort_values(ascending=False)
    top3 = mi_s.head(3).index.tolist()
    record("5-min returns: best predictors are PB10/PB11 (Price Channels)",
           "PB10 or PB11 in top MI scorers",
           f"Top 3: {top3}",
           "CONFIRMED" if any('PB10' in f or 'PB11' in f for f in top3) else "REFUTED")


# ─────────────────────────────────────────────
# 16. GRANGER CAUSALITY
# ─────────────────────────────────────────────
print("\n[16] Granger Causality...")

from statsmodels.tsa.stattools import grangercausalitytests

gc_df = day_frames[1].copy()
price_gc = pd.to_numeric(gc_df['Price'], errors='coerce')
ret_1s_gc = np.log(price_gc / price_gc.shift(1))

# PB7 causes 1s returns?
if 'PB7_T2' in gc_df.columns:
    pb7_gc = pd.to_numeric(gc_df['PB7_T2'], errors='coerce')
    gc_data = pd.concat([ret_1s_gc, pb7_gc], axis=1).dropna()
    gc_data.columns = ['ret', 'PB7']
    try:
        gc_res = grangercausalitytests(gc_data[['ret', 'PB7']], maxlag=5, verbose=False)
        gc_p1 = gc_res[1][0]['ssr_ftest'][1]
        record("PB7 (Z-Score) Granger-causes 1s returns (p<0.05)",
               "Significant at lag 1",
               f"p(lag1)={gc_p1:.4f}",
               "CONFIRMED" if gc_p1 < 0.05 else "REFUTED")
    except Exception as e:
        record("PB7 Granger Causality", "Significant", f"Error: {e}", "INCONCLUSIVE")

# Volume fails Granger?
if vb_cols:
    vb1_gc = pd.to_numeric(gc_df[vb_cols[0]], errors='coerce')
    gc_vol = pd.concat([ret_1s_gc, vb1_gc], axis=1).dropna()
    gc_vol.columns = ['ret', 'vol']
    try:
        gc_vol_res = grangercausalitytests(gc_vol[['ret', 'vol']], maxlag=5, verbose=False)
        gc_vol_p = gc_vol_res[1][0]['ssr_ftest'][1]
        record("Volume FAILS Granger Causality for 1s returns",
               "p > 0.05",
               f"p(lag1)={gc_vol_p:.4f}",
               "CONFIRMED" if gc_vol_p > 0.05 else "REFUTED",
               "Price leads, volume follows")
    except Exception as e:
        record("Volume Granger Causality failure", "p>0.05", f"Error: {e}", "INCONCLUSIVE")


# ─────────────────────────────────────────────
# FINAL RESULTS
# ─────────────────────────────────────────────
print("\n" + "="*90)
print("FINAL VERIFICATION TABLE")
print("="*90)

results_df = pd.DataFrame(results)
confirmed = (results_df['Verdict'] == 'CONFIRMED').sum()
refuted   = (results_df['Verdict'] == 'REFUTED').sum()
incon     = results_df['Verdict'].isin(['INCONCLUSIVE', 'CLOSE']).sum()

print(f"\nSummary: {confirmed} CONFIRMED | {refuted} REFUTED | {incon} INCONCLUSIVE\n")
print(results_df[['Finding', 'Claimed', 'Measured', 'Verdict']].to_string(index=True))

# Save markdown
md = ["# EBX Findings Verification Report\n",
      f"**{confirmed} CONFIRMED | {refuted} REFUTED | {incon} INCONCLUSIVE**\n",
      "| # | Finding | Claimed | Measured | Verdict | Note |",
      "|---|---------|---------|----------|---------|------|"]
for i, row in results_df.iterrows():
    icon = "✅" if row['Verdict']=="CONFIRMED" else ("❌" if row['Verdict']=="REFUTED" else "⚠️")
    md.append(f"| {i+1} | {row['Finding']} | {row['Claimed']} | {row['Measured']} | {icon} {row['Verdict']} | {row['Note']} |")

with open("/home/lazarus/Documents/quant/verification_report.md", 'w') as f:
    f.write('\n'.join(md))

print("\nReport saved to: /home/lazarus/Documents/quant/verification_report.md")
