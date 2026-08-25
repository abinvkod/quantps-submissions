# Strategy 15: Detailed Execution Architecture Flowchart

This diagram maps the exact tick-by-tick mathematical logic, signal generation, and order execution constraints of the **15-Minute Momentum Dip-Buying Strategy**.

```mermaid
graph TD
    %% Styling
    classDef data fill:#2c3e50,stroke:#34495e,stroke-width:2px,color:white;
    classDef filter fill:#d35400,stroke:#e67e22,stroke-width:2px,color:white;
    classDef action fill:#27ae60,stroke:#2ecc71,stroke-width:2px,color:white;
    classDef exit fill:#c0392b,stroke:#e74c3c,stroke-width:2px,color:white;
    classDef wait fill:#7f8c8d,stroke:#95a5a6,stroke-width:2px,color:white;
    classDef state fill:#8e44ad,stroke:#9b59b6,stroke-width:2px,color:white;

    %% Data Ingestion Phase
    A[Ingest Raw 1-Second Price Data]:::data --> B[Compute 1s Log Returns]:::data
    B --> C[Calculate 5-Min Rolling Variance Ratio<br/>VR_5m = Var 5-lag / 5 * Var 1-lag]:::data
    C --> D[Resample to 15-Minute Base Candles<br/>OHLC & End-of-Period VR_5m]:::data
    
    %% Indicator Phase
    D --> E[Calculate 20-Period Exponential Moving Average<br/>EMA_20 on 15m Close]:::data
    
    %% Trade State Checking
    E --> F{Is there an Open Position?}:::filter
    
    %% --- OPEN POSITION MANAGEMENT ---
    F -- YES --> G[Evaluate Exit Brackets<br/>Intrabar High/Low check]:::filter
    G --> H{Which threshold<br/>is hit first?}:::filter
    
    H -- Price moves against us<br/>by 40.0 bps --> I[STOP LOSS TRIGGERED<br/>Exit at Entry ± 40 bps]:::exit
    H -- Price moves in our favor<br/>by 60.0 bps --> J[TAKE PROFIT TRIGGERED<br/>Exit at Entry ± 60 bps]:::action
    H -- 10 Bars Pass 2.5 Hours<br/>or End of Day --> K[TIME/SESSION TRIGGERED<br/>Exit at current Close]:::exit
    H -- None hit --> L[Hold Position<br/>Wait for next bar]:::wait
    
    %% --- NO OPEN POSITION (SEEK ENTRY) ---
    F -- NO --> M{Is VR_5m > 1.05?}:::filter
    M -- No<br/>Mean Reverting/Random --> N[Do Not Trade<br/>Market lacks structural momentum]:::wait
    
    M -- Yes<br/>Momentum Confirmed --> O{Compare Current 15m Close<br/>against EMA_20}:::filter
    
    %% UPTREND LOGIC
    O -- Close > EMA_20<br/>UPTREND --> P{Is EMA_20 < Current Close?}:::filter
    P -- Yes<br/>Passive Order Possible --> Q[Place BUY LIMIT Order<br/>Price = EMA_20]:::action
    P -- No --> R[Pass: EMA is above price,<br/>Limit would cross spread]:::wait
    
    %% DOWNTREND LOGIC
    O -- Close < EMA_20<br/>DOWNTREND --> S{Is EMA_20 > Current Close?}:::filter
    S -- Yes<br/>Passive Order Possible --> T[Place SELL LIMIT Order<br/>Price = EMA_20]:::action
    S -- No --> U[Pass: EMA is below price,<br/>Limit would cross spread]:::wait
    
    %% ORDER EXECUTION
    Q --> V{Does the next bar's Low<br/>drop below the Buy Limit?}:::filter
    T --> W{Does the next bar's High<br/>rally above the Sell Limit?}:::filter
    
    V -- Yes --> X[LONG FILLED at EMA_20<br/>Pay 2.0 bps Maker Fee]:::state
    V -- No --> Y[Order Expires Unfilled]:::wait
    
    W -- Yes --> Z[SHORT FILLED at EMA_20<br/>Pay 2.0 bps Maker Fee]:::state
    W -- No --> Y
    
    X --> G
    Z --> G
```

### Detailed Logic Gates Explained

1. **The Structural Trigger (`VR_5m > 1.05`)**: 
   Before any direction is considered, the underlying 1-second ticks must mathematically prove that the market is in a structural momentum state (Variance Ratio > 1). This filters out chop.
2. **The Trend Alignment (`Close vs EMA_20`)**:
   Once momentum is confirmed, we look at the 15-minute close. If it is above the 20-period moving average, we only look for Longs. If it is below, we only look for Shorts.
3. **The "Passive-Only" Limit Gate**:
   We never place market orders to enter. If we want to go Long, we place a Buy Limit exactly at the moving average line. *Crucially, we only place this order if the moving average is strictly below the current price.* This ensures the order rests on the book and provides liquidity, securing the **2.0 bps Maker fee** instead of the punishing 12.0 bps Taker fee.
4. **The Transient Pullback Fill**:
   The trade only triggers if the price *pulls back* into the moving average during the next candle. If the trend runs away without pulling back, the order expires safely.
5. **The Asymmetric Exit Bracket**:
   The moment a fill occurs, the system brackets the trade. We risk exactly 40.0 bps (Stop Loss) to make 60.0 bps (Take Profit). Because we entered on a pullback in a confirmed momentum regime, the asset statistically favors resuming the trend to hit the 60 bps target. If the trend stalls, a 10-bar (2.5 hour) time exit liquidates the trade.
