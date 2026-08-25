import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from ingestion import load_and_clean_day

def plot_regimes():
    file_path = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7/day1.csv"
    print("Loading Day 1 data for Regime Analysis...")
    df = load_and_clean_day(file_path)
    
    # Parse time to create 30-minute chunks
    df['TimeDelta'] = pd.to_timedelta(df['Time'])
    df['Seconds'] = df['TimeDelta'].dt.total_seconds()
    
    # 30 minutes = 1800 seconds
    chunk_size = 1800
    df['Chunk'] = (df['Seconds'] // chunk_size).astype(int)
    
    # Log prices for variance calculation
    df['LogPrice'] = np.log(df['Price'])
    
    # We will compare 1-second variance to 60-second variance (q=60)
    q = 60 
    
    chunk_results = {}
    
    for chunk_id, group in df.groupby('Chunk'):
        if len(group) < 300: # Skip if the chunk doesn't have enough data
            continue
            
        # 1-second returns
        ret_1 = group['LogPrice'].diff().dropna()
        
        # 60-second returns
        ret_q = group['LogPrice'].diff(periods=q).dropna()
        
        if len(ret_1) < 2 or len(ret_q) < 2:
            continue
            
        var_1 = ret_1.var()
        var_q = ret_q.var()
        
        if var_1 == 0:
            continue
            
        # The Variance Ratio formula
        vr = var_q / (q * var_1)
        
        # Classify based on the VR score
        if vr < 0.90:
            regime = 'Mean Reverting'
            color = 'red'
        elif vr > 1.10:
            regime = 'Momentum'
            color = 'blue'
        else:
            regime = 'Random Walk'
            color = 'green'
            
        chunk_results[chunk_id] = {
            'start_sec': group['Seconds'].min(),
            'end_sec': group['Seconds'].max(),
            'vr': vr,
            'regime': regime,
            'color': color
        }
        print(f"Chunk {chunk_id} (mins {chunk_id*30}-{(chunk_id+1)*30}): VR = {vr:.2f} -> {regime}")

    # --- Plotting ---
    plt.figure(figsize=(15, 7))
    
    # Plot the raw price line
    plt.plot(df['Seconds'], df['Price'], color='black', linewidth=1.5, label='EBX Price')
    
    # Color the backgrounds
    for res in chunk_results.values():
        plt.axvspan(res['start_sec'], res['end_sec'], color=res['color'], alpha=0.3)
        
    # Format X-axis to show HH:MM
    def format_func(value, tick_number):
        hours = int(value // 3600)
        minutes = int((value % 3600) // 60)
        return f"{hours:02d}:{minutes:02d}"
        
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(format_func))
    
    plt.title('Intraday Regime Classification (30-Minute Windows) via Variance Ratio', fontsize=16, fontweight='bold')
    plt.xlabel('Time of Day (HH:MM)', fontsize=12)
    plt.ylabel('Price', fontsize=12)
    
    # Custom Legend
    red_patch = mpatches.Patch(color='red', alpha=0.3, label='Mean Reverting (VR < 0.9)')
    blue_patch = mpatches.Patch(color='blue', alpha=0.3, label='Momentum / Trending (VR > 1.1)')
    green_patch = mpatches.Patch(color='green', alpha=0.3, label='Random Walk (0.9 < VR < 1.1)')
    plt.legend(handles=[red_patch, blue_patch, green_patch], loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
    
    plt.grid(True, alpha=0.2)
    
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'regime_analysis.png')
    plt.savefig(save_path, bbox_inches='tight')
    print(f"\nSaved plot to {save_path}")

if __name__ == "__main__":
    plot_regimes()
