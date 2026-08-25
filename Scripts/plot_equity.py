import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import datetime

# --- SET UP PLOTTING STYLE ---
plt.style.use('dark_background')
mpl.rcParams['axes.facecolor'] = 'black'
mpl.rcParams['figure.facecolor'] = 'black'
mpl.rcParams['grid.color'] = '#333333'
mpl.rcParams['text.color'] = '#00FF00'
mpl.rcParams['axes.labelcolor'] = '#00FF00'
mpl.rcParams['xtick.color'] = '#00FF00'
mpl.rcParams['ytick.color'] = '#00FF00'

# Read trade_log
df = pd.read_csv('trade_log.csv')

# Parse timestamp, just use index for now since timestamp format is "Day_X HH:MM:SS"
# We can create a simple cumulative PnL plot
df['Cumulative PnL'] = df['pnl'].cumsum()
df['Equity'] = 10000.0 + df['Cumulative PnL']
df['Trade Number'] = range(1, len(df) + 1)

plt.figure(figsize=(10, 5))
plt.plot(df['Trade Number'], df['Equity'], color='#00FF00', marker='o', linestyle='-', linewidth=2, markersize=6)
plt.axhline(10000.0, color='#FF00FF', linestyle='--', linewidth=1.5, label='Initial Capital ($10,000)')

# Add title and labels
plt.title('Out-of-Sample Equity Curve (Days 50-85) - 10% Risk Sizing', color='#00FF00', fontsize=14, pad=15)
plt.xlabel('Trade Number', color='#00FF00', fontsize=12)
plt.ylabel('Account Equity ($)', color='#00FF00', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(facecolor='#111111', edgecolor='#00FF00', labelcolor='#00FF00')
plt.tight_layout()

plt.savefig('equity_curve.png', dpi=300)
print("Saved equity_curve.png")
