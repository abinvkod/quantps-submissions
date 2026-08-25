import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from numba import njit
import matplotlib as mpl

sys.path.append("/home/lazarus/Documents/quant")
from stage2.data_split import get_train_val_split
from stage2.regime import IntradayRegimeIdentifier

# --- PLOTTING STYLE ---
plt.style.use('dark_background')
mpl.rcParams['axes.facecolor'] = 'black'
mpl.rcParams['figure.facecolor'] = 'black'
mpl.rcParams['grid.color'] = '#333333'
mpl.rcParams['text.color'] = '#00FF00'
mpl.rcParams['axes.labelcolor'] = '#00FF00'
mpl.rcParams['xtick.color'] = '#00FF00'
mpl.rcParams['ytick.color'] = '#00FF00'

@njit
def simulate_path_10pct(
    open_arr, high_arr, low_arr, close_arr, vr_arr, ema_arr, bb_upper_arr, bb_lower_arr,
    maker_cost=0.00010, init_capital=10000.0, risk_pct=0.10
):
    equity = init_capital
    n = len(close_arr)
    pos = 0 # 1=Long, -1=Short
    ep = 0.0
    entry_idx = 0
    pending_side = 0
    pending_p = 0.0
    pending_eng = 0 # 1=A, 2=B
    active_eng = 0
    active_qty = 0.0
    
    pnls = []
    equities = [init_capital]
    
    for i in range(20, n):
        # 1. Manage Open Position
        if pos != 0:
            held = i - entry_idx
            exit_p = 0.0
            tp_bps = 60.0 if active_eng == 1 else 25.0
            sl_bps = 40.0 if active_eng == 1 else 25.0
            max_hold = 10 if active_eng == 1 else 4
            
            if pos == 1:
                if (low_arr[i] - ep)/ep * 10000.0 <= -sl_bps:
                    exit_p = ep * (1.0 - sl_bps/10000.0)
                elif (high_arr[i] - ep)/ep * 10000.0 >= tp_bps:
                    exit_p = ep * (1.0 + tp_bps/10000.0)
                elif held >= max_hold or i == n - 1:
                    exit_p = close_arr[i]
            else:
                if (ep - high_arr[i])/ep * 10000.0 <= -sl_bps:
                    exit_p = ep * (1.0 + sl_bps/10000.0)
                elif (ep - low_arr[i])/ep * 10000.0 >= tp_bps:
                    exit_p = ep * (1.0 - tp_bps/10000.0)
                elif held >= max_hold or i == n - 1:
                    exit_p = close_arr[i]
                    
            if exit_p > 0.0:
                gross = (exit_p - ep)/ep if pos == 1 else (ep - exit_p)/ep
                net = gross - (maker_cost * 2.0)
                
                trade_pnl = active_qty * ep * net
                pnls.append(trade_pnl)
                equity += trade_pnl
                equities.append(equity)
                pos = 0
                active_eng = 0
                
        # 2. Check Pending Limits
        if pos == 0 and pending_side != 0:
            fill_p = 0.0
            if pending_side == 1 and low_arr[i] <= pending_p:
                fill_p = min(open_arr[i], pending_p)
            elif pending_side == -1 and high_arr[i] >= pending_p:
                fill_p = max(open_arr[i], pending_p)
                
            if fill_p > 0.0 and equity > 0.0:
                pos = pending_side
                ep = fill_p
                entry_idx = i
                active_eng = pending_eng
                
                sl_bps = 40.0 if active_eng == 1 else 25.0
                risk_amt = equity * risk_pct
                pos_size_usd = risk_amt / (sl_bps / 10000.0)
                active_qty = pos_size_usd / ep
                
            pending_side = 0
            pending_eng = 0
            
        # 3. New Signals
        if pos == 0 and pending_side == 0 and i < n - 2:
            vr = vr_arr[i]
            if vr > 1.05:
                # Engine A (Momentum)
                if close_arr[i] > ema_arr[i] and ema_arr[i] < close_arr[i]:
                    pending_side = 1
                    pending_p = ema_arr[i]
                    pending_eng = 1
                elif close_arr[i] < ema_arr[i] and ema_arr[i] > close_arr[i]:
                    pending_side = -1
                    pending_p = ema_arr[i]
                    pending_eng = 1
            elif vr < 0.95:
                # Engine B (Mean Reversion)
                if close_arr[i] < bb_lower_arr[i]:
                    pending_side = 1
                    pending_p = bb_lower_arr[i]
                    pending_eng = 2
                elif close_arr[i] > bb_upper_arr[i]:
                    pending_side = -1
                    pending_p = bb_upper_arr[i]
                    pending_eng = 2
                    
    tot_pnl = equity - init_capital
    return pnls, tot_pnl, equities

def run_simulation():
    print("Loading OOS Data for Monte Carlo...")
    _, val_files = get_train_val_split()
    regime_engine = IntradayRegimeIdentifier()
    
    all_bars = []
    for day, fpath in val_files:
        df = pd.read_csv(fpath)
        df.columns = df.columns.str.strip()
        df = regime_engine.classify_regimes(df)
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce').ffill()
        df['td'] = pd.to_timedelta(df['Time'])
        df = df.set_index('td')
        
        bars = df['Price'].resample('15min').ohlc()
        bars['VR_5m'] = df['VR_5m'].resample('15min').last() if 'VR_5m' in df.columns else 1.0
        bars = bars.dropna().reset_index(drop=True)
        all_bars.append(bars)
        
    actual_oos = pd.concat(all_bars, ignore_index=True)
    
    actual_oos['ret'] = actual_oos['close'] / actual_oos['close'].shift(1)
    actual_oos['h_r'] = actual_oos['high'] / actual_oos['close']
    actual_oos['l_r'] = actual_oos['low'] / actual_oos['close']
    actual_oos['o_r'] = actual_oos['open'] / actual_oos['close'].shift(1)
    actual_oos = actual_oos.dropna()
    
    features = actual_oos[['ret', 'h_r', 'l_r', 'o_r', 'VR_5m']].values
    
    n_sims = 5000
    block_size = 13 # 1 full day of 15m bars
    n_blocks = len(features) // block_size
    
    print(f"Running {n_sims} Monte Carlo Simulations ($10k Capital, 10% Risk)...")
    
    sim_pnls = []
    sim_sharpes = []
    sim_winrates = []
    sim_profit_factors = []
    sim_sortinos = []
    sim_maxdds = []
    
    initial_price = actual_oos['close'].iloc[0]
    
    for sim in tqdm(range(n_sims)):
        block_indices = np.random.choice(n_blocks, size=n_blocks, replace=True)
        bootstrapped_features = np.vstack([features[b*block_size : (b+1)*block_size] for b in block_indices])
        
        ret_arr = bootstrapped_features[:, 0]
        h_r_arr = bootstrapped_features[:, 1]
        l_r_arr = bootstrapped_features[:, 2]
        o_r_arr = bootstrapped_features[:, 3]
        vr_arr = bootstrapped_features[:, 4]
        
        close_arr = initial_price * np.cumprod(ret_arr)
        prev_close_arr = np.roll(close_arr, 1)
        prev_close_arr[0] = initial_price
        
        open_arr = prev_close_arr * o_r_arr
        high_arr = close_arr * h_r_arr
        low_arr = close_arr * l_r_arr
        
        df_sim = pd.DataFrame({'close': close_arr})
        ema_arr = df_sim['close'].ewm(span=20).mean().values
        
        bb_mean = df_sim['close'].rolling(10).mean().bfill().values
        bb_std = df_sim['close'].rolling(10).std().bfill().values
        bb_upper = bb_mean + 2.0 * bb_std
        bb_lower = bb_mean - 2.0 * bb_std
        
        trade_pnls, tot_pnl, eq_curve = simulate_path_10pct(
            open_arr, high_arr, low_arr, close_arr, vr_arr, ema_arr, bb_upper, bb_lower,
            init_capital=10000.0, risk_pct=0.10
        )
        
        sim_pnls.append(tot_pnl)
        
        if len(trade_pnls) > 0:
            pnl_arr = np.array(trade_pnls)
            wins = np.sum(pnl_arr > 0)
            wr = wins / len(pnl_arr)
            
            g_prof = np.sum(pnl_arr[pnl_arr > 0])
            g_loss = np.abs(np.sum(pnl_arr[pnl_arr <= 0]))
            pf = g_prof / g_loss if g_loss > 0 else (g_prof if g_prof > 0 else 1.0)
            
            m_pnl = np.mean(pnl_arr)
            s_pnl = np.std(pnl_arr) if len(pnl_arr) > 1 else 0
            sharpe = (m_pnl / s_pnl * np.sqrt(252)) if s_pnl > 0 else 0
            
            d_std = np.std(pnl_arr[pnl_arr < 0]) if np.sum(pnl_arr < 0) > 1 else 0
            sortino = (m_pnl / d_std * np.sqrt(252)) if d_std > 0 else sharpe
            
            eq_arr = np.array(eq_curve)
            max_dd = np.min(eq_arr - np.maximum.accumulate(eq_arr))
            
            sim_winrates.append(wr)
            sim_profit_factors.append(pf)
            sim_sharpes.append(sharpe)
            sim_sortinos.append(sortino)
            sim_maxdds.append(max_dd)
            
    sim_pnls = np.array(sim_pnls)
    actual_pnl = 4229.87 # Actual OOS PnL with 10k cap & 10% risk
    
    p_value = np.mean(sim_pnls >= actual_pnl)
    
    print("\n" + "="*50)
    print("MONTE CARLO TEST ($10k Capital, 10% Risk Compounding)")
    print("="*50)
    print(f"Actual Strategy PnL : ${actual_pnl:.2f}")
    print(f"Mean Synthetic PnL  : ${np.mean(sim_pnls):.2f}")
    print(f"Median Synthetic PnL: ${np.median(sim_pnls):.2f}")
    print(f"P-Value             : {p_value:.4f}")
    print(f"Avg Win Rate        : {np.mean(sim_winrates)*100:.2f}%")
    print(f"Avg Profit Factor   : {np.mean(sim_profit_factors):.2f}")
    print(f"Avg Sharpe Ratio    : {np.mean(sim_sharpes):.2f}")
    print(f"Avg Sortino Ratio   : {np.mean(sim_sortinos):.2f}")
    print(f"Avg Max Drawdown    : ${np.mean(sim_maxdds):.2f}")
    
    # Generate Neon Green Dark Theme Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Histogram of simulated PnLs
    n_bins = 60
    counts, bins, patches = ax.hist(sim_pnls, bins=n_bins, color='#00FF00', alpha=0.6, edgecolor='#003300', label='Permuted Realities (N=5000)')
    
    # Overlay lines
    ax.axvline(actual_pnl, color='#FF00FF', linestyle='dashed', linewidth=3, label=f'Actual Strategy PnL (+${actual_pnl:,.2f})')
    ax.axvline(np.mean(sim_pnls), color='#00FFFF', linestyle='solid', linewidth=2, label=f'Mean Random PnL (+${np.mean(sim_pnls):,.2f})')
    
    ax.set_title('Monte Carlo Permutation Test (5,000 Simulations | $10k Starting Capital, 10% Risk)', color='#00FF00', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Net Total PnL ($)', color='#00FF00', fontsize=12)
    ax.set_ylabel('Frequency', color='#00FF00', fontsize=12)
    
    # Text Annotation Box
    textstr = '\n'.join((
        f'Simulations: {n_sims:,}',
        f'Actual PnL: +${actual_pnl:,.2f} (+42.3%)',
        f'Mean Random: +${np.mean(sim_pnls):,.2f}',
        f'P-Value: {p_value:.4f}',
        f'Avg Win Rate: {np.mean(sim_winrates)*100:.1f}%',
        f'Avg Sharpe: {np.mean(sim_sharpes):.2f}'
    ))
    props = dict(boxstyle='round,pad=0.6', facecolor='#111111', edgecolor='#00FF00', alpha=0.9)
    ax.text(0.03, 0.95, textstr, transform=ax.transAxes, fontsize=11, color='#00FF00', verticalalignment='top', bbox=props)
    
    ax.legend(facecolor='#111111', edgecolor='#00FF00', labelcolor='#00FF00', loc='upper right')
    plt.tight_layout()
    
    plot_path = "/home/lazarus/Documents/quant/stage2/strategy17_dual_engine/monte_carlo.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Saved plot to {plot_path}")
    
    # Also save summary stats
    with open("/home/lazarus/Documents/quant/stage2/strategy17_dual_engine/mc_stats.txt", "w") as f:
        f.write(f"actual_pnl: {actual_pnl}\n")
        f.write(f"mean_pnl: {np.mean(sim_pnls)}\n")
        f.write(f"p_value: {p_value}\n")
        f.write(f"avg_winrate: {np.mean(sim_winrates)*100}\n")
        f.write(f"avg_profit_factor: {np.mean(sim_profit_factors)}\n")
        f.write(f"avg_sharpe: {np.mean(sim_sharpes)}\n")
        f.write(f"avg_sortino: {np.mean(sim_sortinos)}\n")
        f.write(f"avg_max_dd: {np.mean(sim_maxdds)}\n")

if __name__ == "__main__":
    run_simulation()
