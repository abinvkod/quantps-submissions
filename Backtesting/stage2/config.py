"""
STAGE 2: STRATEGY & BACKTEST CONFIGURATION
===========================================
Defines realistic institutional friction, portfolio parameters,
and enforces a strictly causal 1-Minute fixed rebalancing frequency.
"""

class BacktestConfig:
    # --- 1. Portfolio & Risk Limits ---
    STARTING_CAPITAL: float = 100_000.0     # $100,000 baseline cash
    MAX_POSITION_PCT: float = 0.20          # Max 20% of capital allocated to single trade ($20,000)
    MAX_LEVERAGE: float = 1.0               # Cash only (no borrowed margin debt)
    
    # --- 2. Fixed Rebalancing Cadence ---
    TIMEFRAME_SECONDS: int = 60             # 1-Minute fixed rebalancing intervals (60s)
    EXECUTION_LAG_SECONDS: int = 1          # Signal computed at Bar T Close -> Fill at Bar T+1 Open (t + 1s)
    
    # --- 3. Friction & Microstructure Costs (Decimals) ---
    FEE_PER_SIDE_BPS: float = 1.5           # Direct exchange & broker commission (0.00015)
    HALF_SPREAD_BPS: float = 2.0            # Bid-Ask bounce penalty (0.00020)
    SLIPPAGE_BASE_BPS: float = 2.5          # Average liquidity vacuum slippage (0.00025)
    
    # All-In Cost per Side: 6.0 bps (0.00060) -> Round-Trip Cost: 12.0 bps (0.00120)
    FEE_RATE: float = 0.00015          # 1.5 bps
    HALF_SPREAD_RATE: float = 0.00020  # 2.0 bps
    SLIPPAGE_RATE: float = 0.00025     # 2.5 bps
    COST_PER_SIDE: float = 0.00060     # 6.0 bps per side (12.0 bps round-trip)
    
    # --- 4. Intraday Session Management ---
    SESSION_START: str = "00:05:00"         # Warmup first 5 minutes for rolling indicator stabilization
    FORCE_FLATTEN_TIME: str = "06:20:00"    # Liquidate all open positions 9 minutes before close

    # --- 5. Anti-Whipsaw Safeguards ---
    MIN_HOLDING_BARS: int = 2               # Minimum holding period: 2 minutes (prevents churning)
    PENETRATION_BUFFER_BPS: float = 3.0     # Must penetrate channel by 3 bps (0.0003) to trigger breakout

if __name__ == '__main__':
    cfg = BacktestConfig()
    print("=== BACKTEST CONFIGURATION INITIALIZED ===")
    print(f"Fixed Rebalancing Cadence: {cfg.TIMEFRAME_SECONDS}s (1-Minute Bars)")
    print(f"Total Friction per Trade:  {cfg.COST_PER_SIDE * 2 * 10000:.1f} bps (Round-Trip)")
    print(f"Max Capital Allocation:    ${cfg.STARTING_CAPITAL * cfg.MAX_POSITION_PCT:,.2f}")
    print(f"Execution Timing:          Signal @ Close -> Fill @ Open (Lag: {cfg.EXECUTION_LAG_SECONDS}s)")
