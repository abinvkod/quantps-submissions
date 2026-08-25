import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import xgboost as xgb

sys.path.append("/home/lazarus/Documents/quant")
from stage2.config import BacktestConfig
from stage2.data_split import get_train_val_split
from stage2.regime import IntradayRegimeIdentifier

class DynamicDualEngineBacktester:
    def __init__(self, cfg: BacktestConfig = BacktestConfig()):
        self.cfg = cfg
        self.k = 15 # 15-minute timeframe
        self.regime_engine = IntradayRegimeIdentifier()
        
        # Engine A Parameters (Momentum)
        self.eng_A_tp = 60.0
        self.eng_A_sl = 40.0
        self.eng_A_hold = 10
        self.b_A = self.eng_A_tp / self.eng_A_sl # Payout ratio
        
        # Engine B Parameters (Mean Reversion)
        self.eng_B_tp = 25.0
        self.eng_B_sl = 25.0
        self.eng_B_hold = 4
        self.b_B = self.eng_B_tp / self.eng_B_sl # Payout ratio
        
        # XGBoost Models
        self.xgb_threshold = 0.51
        self.model_A = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
        self.model_B = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
        
        # Position Sizing & Costs
        self.initial_capital = 100000.0
        self.kelly_multiplier = 0.25 # Quarter-Kelly for safety
        self.maker_cost_per_side = 0.00010   # 1.0 bps
        
        self.out_dir = "/home/lazarus/Documents/quant/stage2/strategy17_dual_engine"

    def resample_and_extract_features(self, df_1s: pd.DataFrame) -> pd.DataFrame:
        df = df_1s.copy()
        df = df.drop_duplicates(subset=['Time'])
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce').ffill()
        df['td'] = pd.to_timedelta(df['Time'])
        df = df.set_index('td')
        
        bars = df['Price'].resample(f'{self.k}min').ohlc()
        bars['VR_5m'] = df['VR_5m'].resample(f'{self.k}min').last() if 'VR_5m' in df.columns else 1.0
        bars['Time'] = df['Time'].resample(f'{self.k}min').last().values
        bars = bars.dropna(subset=['close']).reset_index(drop=True)
        
        bars['ema_trend'] = bars['close'].ewm(span=20).mean()
        
        bb_window = 10
        bars['bb_mean'] = bars['close'].rolling(bb_window).mean()
        bars['bb_std'] = bars['close'].rolling(bb_window).std()
        bars['bb_lower'] = bars['bb_mean'] - 2 * bars['bb_std']
        bars['bb_upper'] = bars['bb_mean'] + 2 * bars['bb_std']
        
        bars['velocity_bps'] = bars['close'].pct_change() * 10000.0
        bars['acceleration_bps'] = bars['velocity_bps'].diff()
        
        delta = bars['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        bars['rsi'] = (100 - (100 / (1 + rs))).fillna(50)
        bars['z_score'] = ((bars['close'] - bars['bb_mean']) / bars['bb_std'].replace(0, np.nan)).fillna(0)
        
        t_td = pd.to_timedelta(bars['Time'])
        bars['sec_from_open'] = (t_td - t_td.iloc[0]).dt.total_seconds()
        
        return bars

    def train_models(self, train_files: List[Tuple[int, str]]):
        print("--- Generating Labels & Training AI Models ---")
        cands_A = []
        cands_B = []
        
        for day_num, fpath in train_files:
            df = pd.read_csv(fpath)
            df.columns = df.columns.str.strip()
            df_class = self.regime_engine.classify_regimes(df)
            bars = self.resample_and_extract_features(df_class)
            
            # Engine A Labels
            for i in range(10, len(bars) - self.eng_A_hold - 1):
                curr = bars.iloc[i]
                if curr['VR_5m'] <= 1.05: continue
                side = 0
                if curr['close'] > curr['ema_trend'] and curr['ema_trend'] < curr['close']: side = 1
                elif curr['close'] < curr['ema_trend'] and curr['ema_trend'] > curr['close']: side = -1
                if side == 0: continue
                
                nxt = bars.iloc[i+1]
                filled = False
                ep = 0.0
                if side == 1 and nxt['low'] <= curr['ema_trend']:
                    filled = True; ep = min(nxt['open'], curr['ema_trend'])
                elif side == -1 and nxt['high'] >= curr['ema_trend']:
                    filled = True; ep = max(nxt['open'], curr['ema_trend'])
                if not filled: continue
                
                y = 0
                for h in range(1, self.eng_A_hold + 1):
                    fbar = bars.iloc[i + 1 + h]
                    if side == 1:
                        if (fbar['low']-ep)/ep*10000.0 <= -self.eng_A_sl: y=0; break
                        if (fbar['high']-ep)/ep*10000.0 >= self.eng_A_tp: y=1; break
                    else:
                        if (ep-fbar['high'])/ep*10000.0 <= -self.eng_A_sl: y=0; break
                        if (ep-fbar['low'])/ep*10000.0 >= self.eng_A_tp: y=1; break
                
                cands_A.append({'VR_5m': curr['VR_5m'], 'velocity_bps': curr['velocity_bps'], 'acceleration_bps': curr['acceleration_bps'], 'rsi': curr['rsi'], 'z_score': curr['z_score'], 'sec_from_open': curr['sec_from_open'], 'label': y})

            # Engine B Labels
            for i in range(10, len(bars) - self.eng_B_hold - 1):
                curr = bars.iloc[i]
                if curr['VR_5m'] >= 0.95: continue
                side = 0
                if curr['close'] < curr['bb_lower']: side = 1
                elif curr['close'] > curr['bb_upper']: side = -1
                if side == 0: continue
                
                nxt = bars.iloc[i+1]
                filled = False
                ep = 0.0
                if side == 1 and nxt['low'] <= curr['bb_lower']:
                    filled = True; ep = min(nxt['open'], curr['bb_lower'])
                elif side == -1 and nxt['high'] >= curr['bb_upper']:
                    filled = True; ep = max(nxt['open'], curr['bb_upper'])
                if not filled: continue
                
                y = 0
                for h in range(1, self.eng_B_hold + 1):
                    fbar = bars.iloc[i + 1 + h]
                    if side == 1:
                        if (fbar['low']-ep)/ep*10000.0 <= -self.eng_B_sl: y=0; break
                        if (fbar['high']-ep)/ep*10000.0 >= self.eng_B_tp: y=1; break
                    else:
                        if (ep-fbar['high'])/ep*10000.0 <= -self.eng_B_sl: y=0; break
                        if (ep-fbar['low'])/ep*10000.0 >= self.eng_B_tp: y=1; break
                
                cands_B.append({'VR_5m': curr['VR_5m'], 'velocity_bps': curr['velocity_bps'], 'acceleration_bps': curr['acceleration_bps'], 'rsi': curr['rsi'], 'z_score': curr['z_score'], 'sec_from_open': curr['sec_from_open'], 'label': y})

        features = ['VR_5m', 'velocity_bps', 'acceleration_bps', 'rsi', 'z_score', 'sec_from_open']
        df_A = pd.DataFrame(cands_A)
        if not df_A.empty: self.model_A.fit(df_A[features], df_A['label'])
        
        df_B = pd.DataFrame(cands_B)
        if not df_B.empty: self.model_B.fit(df_B[features], df_B['label'])
        print(f"Models trained. A Setups: {len(df_A)}, B Setups: {len(df_B)}")

    def calculate_kelly_size(self, prob_win: float, engine: str, equity: float) -> float:
        p = prob_win
        b = self.b_A if engine == 'A' else self.b_B
        sl = self.eng_A_sl if engine == 'A' else self.eng_B_sl
        
        # Continuous Kelly Criterion: f* = p - (1-p)/b
        kelly_fraction = p - ((1 - p) / b)
        if kelly_fraction <= 0: return 0.0
        
        adj_fraction = kelly_fraction * self.kelly_multiplier
        
        # Capital to risk
        capital_to_risk = equity * adj_fraction
        
        # Position size = capital_to_risk / SL_percentage
        position_size_usd = capital_to_risk / (sl / 10000.0)
        
        # Max exposure = 100% of account (no leverage for this challenge)
        return min(position_size_usd, equity)

    def run_backtest(self, files: List[Tuple[int, str]]) -> pd.DataFrame:
        trades = []
        features = ['VR_5m', 'velocity_bps', 'acceleration_bps', 'rsi', 'z_score', 'sec_from_open']
        equity = self.initial_capital
        
        for day_num, fpath in files:
            df = pd.read_csv(fpath)
            df.columns = df.columns.str.strip()
            df_class = self.regime_engine.classify_regimes(df)
            bars = self.resample_and_extract_features(df_class)
            if len(bars) < 20: continue
            
            position = 0
            entry_price = 0.0
            entry_idx = 0
            active_engine = ""
            active_qty = 0.0
            pending_limit = None
            
            for i in range(10, len(bars)):
                curr = bars.iloc[i]
                
                # 1. Manage Open Position
                if position != 0:
                    b_held = i - entry_idx
                    exit_p = 0.0
                    tp = self.eng_A_tp if active_engine == "A" else self.eng_B_tp
                    sl = self.eng_A_sl if active_engine == "A" else self.eng_B_sl
                    t_max = self.eng_A_hold if active_engine == "A" else self.eng_B_hold
                    
                    if position == 1:
                        m_l = (curr['low'] - entry_price)/entry_price * 10000.0
                        m_g = (curr['high'] - entry_price)/entry_price * 10000.0
                        if m_l <= -sl: exit_p = entry_price * (1 - sl/10000.0)
                        elif m_g >= tp: exit_p = entry_price * (1 + tp/10000.0)
                        elif b_held >= t_max or i == len(bars)-1: exit_p = curr['close']
                    elif position == -1:
                        m_l = (entry_price - curr['high'])/entry_price * 10000.0
                        m_g = (entry_price - curr['low'])/entry_price * 10000.0
                        if m_l <= -sl: exit_p = entry_price * (1 + sl/10000.0)
                        elif m_g >= tp: exit_p = entry_price * (1 - tp/10000.0)
                        elif b_held >= t_max or i == len(bars)-1: exit_p = curr['close']
                            
                    if exit_p > 0:
                        gross = (exit_p - entry_price)/entry_price if position == 1 else (entry_price - exit_p)/entry_price
                        net = gross - (self.maker_cost_per_side * 2)
                        
                        pnl = active_qty * entry_price * net
                        equity += pnl # Dynamic Compounding
                        
                        # Timestamp formatted strictly as YYYY-MM-DD HH:MM:SS for CSV
                        ts_str = f"2026-01-{day_num:02d} " + str(bars.iloc[entry_idx]['Time'])
                        
                        trades.append({
                            'timestamp': ts_str,
                            'side': 'LONG' if position == 1 else 'SHORT',
                            'entry_price': round(entry_price, 2),
                            'exit_price': round(exit_p, 2),
                            'quantity': round(active_qty, 4),
                            'pnl': round(pnl, 2),
                            'pnl_pct': round(net * 100.0, 4),
                            'engine': active_engine,
                            'equity_curve': round(equity, 2)
                        })
                        position = 0
                
                # 2. Fill Limits
                if position == 0 and pending_limit is not None:
                    side = pending_limit['side']
                    lim_p = pending_limit['price']
                    eng = pending_limit['engine']
                    prob = pending_limit['prob']
                    
                    fill_p = 0.0
                    if side == 1 and curr['low'] <= lim_p: fill_p = min(curr['open'], lim_p)
                    elif side == -1 and curr['high'] >= lim_p: fill_p = max(curr['open'], lim_p)
                    
                    if fill_p > 0:
                        pos_size_usd = self.calculate_kelly_size(prob, eng, equity)
                        if pos_size_usd > 0:
                            position = side
                            entry_price = fill_p
                            entry_idx = i
                            active_engine = eng
                            active_qty = pos_size_usd / fill_p
                    pending_limit = None
                    
                # 3. Signals
                if position == 0 and pending_limit is None and i < len(bars) - 2:
                    vr = curr['VR_5m']
                    x_vec = pd.DataFrame([curr])[features]
                    
                    if vr > 1.05:
                        if curr['close'] > curr['ema_trend'] and curr['ema_trend'] < curr['close']:
                            p = self.model_A.predict_proba(x_vec)[0, 1]
                            if p > self.xgb_threshold:
                                pending_limit = {'side': 1, 'price': curr['ema_trend'], 'engine': 'A', 'prob': p}
                        elif curr['close'] < curr['ema_trend'] and curr['ema_trend'] > curr['close']:
                            p = self.model_A.predict_proba(x_vec)[0, 1]
                            if p > self.xgb_threshold:
                                pending_limit = {'side': -1, 'price': curr['ema_trend'], 'engine': 'A', 'prob': p}
                                
                    elif vr < 0.95:
                        if curr['close'] < curr['bb_lower']:
                            p = self.model_B.predict_proba(x_vec)[0, 1]
                            if p > self.xgb_threshold:
                                pending_limit = {'side': 1, 'price': curr['bb_lower'], 'engine': 'B', 'prob': p}
                        elif curr['close'] > curr['bb_upper']:
                            p = self.model_B.predict_proba(x_vec)[0, 1]
                            if p > self.xgb_threshold:
                                pending_limit = {'side': -1, 'price': curr['bb_upper'], 'engine': 'B', 'prob': p}
                                
        return pd.DataFrame(trades)

if __name__ == '__main__':
    train_files, val_files = get_train_val_split()
    tester = DynamicDualEngineBacktester()
    tester.train_models(train_files)
    
    print("\n--- Executing OOS Backtest with Kelly Sizing ---")
    df_oos = tester.run_backtest(val_files)
    
    # 1. Output strict trade_log.csv required by rubric
    log_cols = ['timestamp', 'side', 'entry_price', 'exit_price', 'quantity', 'pnl', 'pnl_pct']
    df_log = df_oos[log_cols]
    df_log.to_csv(os.path.join(tester.out_dir, "trade_log.csv"), index=False)
    
    # 2. Performance Metrics Calculation
    pnl = df_oos['pnl']
    wins = df_oos[df_oos['pnl'] > 0]
    wr = len(wins) / len(df_oos) * 100.0
    
    mean_pnl = pnl.mean()
    std_pnl = pnl.std()
    sharpe = (mean_pnl / std_pnl * np.sqrt(252)) if std_pnl != 0 else 0
    
    downside = df_oos[df_oos['pnl'] < 0]['pnl']
    sortino = (mean_pnl / downside.std() * np.sqrt(252)) if not downside.empty and downside.std() != 0 else sharpe
    
    equity = df_oos['equity_curve']
    max_dd = (equity - equity.cummax()).min()
    turnover = df_oos['entry_price'] * df_oos['quantity']
    avg_turnover = turnover.mean()
    
    print("\n=== FINAL OOS METRICS (WITH KELLY SIZING) ===")
    print(f"Total Trades : {len(df_oos)}")
    print(f"Win Rate     : {wr:.2f}%")
    print(f"Total PnL    : ${pnl.sum():.2f}")
    print(f"Avg PnL      : ${mean_pnl:.2f}")
    print(f"Sharpe Ratio : {sharpe:.4f}")
    print(f"Sortino Ratio: {sortino:.4f}")
    print(f"Max Drawdown : ${max_dd:.2f}")
    print(f"Avg Turnover : ${avg_turnover:.2f} per trade")
