import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.append("/home/lazarus/Documents/quant")
from stage2.config import BacktestConfig
from stage2.data_split import get_train_val_split
from stage2.regime import IntradayRegimeIdentifier

class DualEngineBacktester:
    def __init__(self, cfg: BacktestConfig = BacktestConfig()):
        self.cfg = cfg
        self.k = 15 # 15-minute timeframe
        self.regime_engine = IntradayRegimeIdentifier()
        
        # Engine A Parameters (Momentum Dip-Buying)
        self.eng_A_tp = 60.0
        self.eng_A_sl = 40.0
        self.eng_A_hold = 10
        
        # Engine B Parameters (XGBoost Mean Reversion)
        self.eng_B_tp = 25.0
        self.eng_B_sl = 25.0
        self.eng_B_hold = 4
        self.xgb_threshold = 0.55
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric='logloss', scale_pos_weight=1.5
        )
        
        self.maker_cost_per_side = 0.00010   # 1.0 bps per side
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
        
        # Engine A Features
        bars['ema_trend'] = bars['close'].ewm(span=20).mean()
        
        # Engine B Features & ML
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

    def train_engine_b(self, train_files: List[Tuple[int, str]]):
        print("--- Training Engine B (XGBoost) on IS Data ---")
        cands = []
        for day_num, fpath in train_files:
            df = pd.read_csv(fpath)
            df.columns = df.columns.str.strip()
            df_class = self.regime_engine.classify_regimes(df)
            bars = self.resample_and_extract_features(df_class)
            
            max_idx = len(bars) - self.eng_B_hold - 1
            for i in range(10, max_idx):
                curr = bars.iloc[i]
                if curr['VR_5m'] >= 0.95:
                    continue
                
                side = 0
                lim = 0.0
                if curr['close'] < curr['bb_lower']:
                    side = 1; lim = curr['bb_lower']
                elif curr['close'] > curr['bb_upper']:
                    side = -1; lim = curr['bb_upper']
                    
                if side == 0: continue
                
                nxt = bars.iloc[i+1]
                filled = False
                ep = 0.0
                if side == 1 and nxt['low'] <= lim:
                    filled = True; ep = min(nxt['open'], lim)
                elif side == -1 and nxt['high'] >= lim:
                    filled = True; ep = max(nxt['open'], lim)
                    
                if not filled: continue
                
                y = 0
                for h in range(1, self.eng_B_hold + 1):
                    fbar = bars.iloc[i + 1 + h]
                    if side == 1:
                        if (fbar['low'] - ep)/ep * 10000.0 <= -self.eng_B_sl:
                            y = 0; break
                        if (fbar['high'] - ep)/ep * 10000.0 >= self.eng_B_tp:
                            y = 1; break
                    else:
                        if (ep - fbar['high'])/ep * 10000.0 <= -self.eng_B_sl:
                            y = 0; break
                        if (ep - fbar['low'])/ep * 10000.0 >= self.eng_B_tp:
                            y = 1; break
                            
                cands.append({
                    'VR_5m': curr['VR_5m'], 'velocity_bps': curr['velocity_bps'],
                    'acceleration_bps': curr['acceleration_bps'], 'rsi': curr['rsi'],
                    'z_score': curr['z_score'], 'sec_from_open': curr['sec_from_open'],
                    'label': y
                })
                
        df_c = pd.DataFrame(cands)
        if not df_c.empty:
            X = df_c[['VR_5m', 'velocity_bps', 'acceleration_bps', 'rsi', 'z_score', 'sec_from_open']]
            y = df_c['label']
            self.xgb_model.fit(X, y)
            print(f"Engine B Trained. IS Setups: {len(df_c)} | Base WR: {y.mean()*100:.1f}%")
        else:
            print("Warning: No Engine B setups found in IS data.")

    def run_backtest(self, files: List[Tuple[int, str]], is_oos: bool = False) -> pd.DataFrame:
        trades = []
        features = ['VR_5m', 'velocity_bps', 'acceleration_bps', 'rsi', 'z_score', 'sec_from_open']
        equity = 10000.0
        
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
            pending_limit = None
            active_qty = 0.0
            
            for i in range(10, len(bars)):
                curr = bars.iloc[i]
                
                # 1. Manage Open Position
                if position != 0:
                    b_held = i - entry_idx
                    exit_p = 0.0
                    reason = ""
                    
                    tp = self.eng_A_tp if active_engine == "A" else self.eng_B_tp
                    sl = self.eng_A_sl if active_engine == "A" else self.eng_B_sl
                    t_max = self.eng_A_hold if active_engine == "A" else self.eng_B_hold
                    
                    if position == 1:
                        m_l = (curr['low'] - entry_price)/entry_price * 10000.0
                        m_g = (curr['high'] - entry_price)/entry_price * 10000.0
                        if m_l <= -sl:
                            exit_p = entry_price * (1 - sl/10000.0); reason = "SL"
                        elif m_g >= tp:
                            exit_p = entry_price * (1 + tp/10000.0); reason = "TP"
                        elif b_held >= t_max or i == len(bars)-1:
                            exit_p = curr['close']; reason = "TIME"
                            
                    elif position == -1:
                        m_l = (entry_price - curr['high'])/entry_price * 10000.0
                        m_g = (entry_price - curr['low'])/entry_price * 10000.0
                        if m_l <= -sl:
                            exit_p = entry_price * (1 + sl/10000.0); reason = "SL"
                        elif m_g >= tp:
                            exit_p = entry_price * (1 - tp/10000.0); reason = "TP"
                        elif b_held >= t_max or i == len(bars)-1:
                            exit_p = curr['close']; reason = "TIME"
                            
                    if exit_p > 0:
                        gross = (exit_p - entry_price)/entry_price if position == 1 else (entry_price - exit_p)/entry_price
                        net = gross - (self.maker_cost_per_side * 2)
                        
                        sl_bps = self.eng_A_sl if active_engine == 'A' else self.eng_B_sl
                        risk_amount = equity * 0.10
                        pos_size_usd = risk_amount / (sl_bps / 10000.0)
                        qty = pos_size_usd / entry_price
                        pnl = qty * entry_price * net
                        equity += pnl
                        
                        trades.append({
                            'day': day_num, 'engine': active_engine, 'entry_time': bars.iloc[entry_idx]['Time'],
                            'exit_time': curr['Time'], 'side': 'LONG' if position == 1 else 'SHORT',
                            'entry_price': entry_price, 'exit_price': exit_p, 'pnl': pnl,
                            'bars_held': b_held, 'reason': reason
                        })
                        position = 0
                        active_engine = ""
                
                # 2. Check pending limit orders
                if position == 0 and pending_limit is not None:
                    side = pending_limit['side']
                    lim_p = pending_limit['price']
                    eng = pending_limit['engine']
                    
                    if side == 1 and curr['low'] <= lim_p:
                        position = 1; entry_price = min(curr['open'], lim_p); entry_idx = i; active_engine = eng
                    elif side == -1 and curr['high'] >= lim_p:
                        position = -1; entry_price = max(curr['open'], lim_p); entry_idx = i; active_engine = eng
                    pending_limit = None
                    
                # 3. Generate New Signals
                if position == 0 and pending_limit is None and i < len(bars) - 2:
                    vr = curr['VR_5m']
                    
                    # ENGINE A: MOMENTUM
                    if vr > 1.05:
                        if curr['close'] > curr['ema_trend']:
                            if curr['ema_trend'] < curr['close']:
                                pending_limit = {'side': 1, 'price': curr['ema_trend'], 'engine': 'A'}
                        elif curr['close'] < curr['ema_trend']:
                            if curr['ema_trend'] > curr['close']:
                                pending_limit = {'side': -1, 'price': curr['ema_trend'], 'engine': 'A'}
                                
                    # ENGINE B: MEAN REVERSION + XGBOOST
                    elif vr < 0.95:
                        x_vec = pd.DataFrame([curr])[features]
                        
                        if curr['close'] < curr['bb_lower']:
                            prob = self.xgb_model.predict_proba(x_vec)[0, 1]
                            if prob > self.xgb_threshold:
                                pending_limit = {'side': 1, 'price': curr['bb_lower'], 'engine': 'B'}
                        elif curr['close'] > curr['bb_upper']:
                            prob = self.xgb_model.predict_proba(x_vec)[0, 1]
                            if prob > self.xgb_threshold:
                                pending_limit = {'side': -1, 'price': curr['bb_upper'], 'engine': 'B'}
                                
        return pd.DataFrame(trades)

    def compute_metrics(self, trade_df: pd.DataFrame) -> Dict:
        if trade_df.empty: return {}
        pnl = trade_df['pnl']
        wins = trade_df[trade_df['pnl'] > 0]
        losses = trade_df[trade_df['pnl'] <= 0]
        
        wr = len(wins) / len(trade_df) * 100.0
        g_prof = wins['pnl'].sum() if not wins.empty else 0.0
        g_loss = abs(losses['pnl'].sum()) if not losses.empty else 1.0
        
        return {
            'total_trades': len(trade_df),
            'win_rate': wr,
            'total_pnl': pnl.sum(),
            'profit_factor': g_prof / g_loss
        }

if __name__ == '__main__':
    train_files, val_files = get_train_val_split()
    tester = DualEngineBacktester()
    
    tester.train_engine_b(train_files)
    
    print("\n--- Running IS Dual Engine (Days 1-49) ---")
    df_is = tester.run_backtest(train_files)
    
    print("\n--- Running OOS Dual Engine (Days 50-85) ---")
    df_oos = tester.run_backtest(val_files, is_oos=True)
    
    os.makedirs(tester.out_dir, exist_ok=True)
    df_oos.to_csv(os.path.join(tester.out_dir, "oos_trades.csv"), index=False)
    
    with open(os.path.join(tester.out_dir, "metrics.txt"), "w") as f:
        f.write("=== DUAL ENGINE OOS RESULTS ===\n\n")
        
        f.write("[GLOBAL PERFORMANCE]\n")
        g_met = tester.compute_metrics(df_oos)
        for k, v in g_met.items(): f.write(f"{k}: {v}\n")
            
        f.write("\n[ENGINE A (MOMENTUM DIP-BUYING)]\n")
        a_df = df_oos[df_oos['engine'] == 'A']
        a_met = tester.compute_metrics(a_df)
        for k, v in a_met.items(): f.write(f"{k}: {v}\n")
            
        f.write("\n[ENGINE B (XGBOOST MEAN REVERSION)]\n")
        b_df = df_oos[df_oos['engine'] == 'B']
        b_met = tester.compute_metrics(b_df)
        for k, v in b_met.items(): f.write(f"{k}: {v}\n")
        
    print("\nDONE! Check metrics.txt")
