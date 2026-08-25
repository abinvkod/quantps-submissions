import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from ingestion import load_and_clean_day, get_target_files

def plot_average_u_shape():
    data_dir = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"
    files = get_target_files(data_dir, max_day=85)
    
    print(f"Aggregating volatility across {len(files)} days. This may take a couple of minutes...")
    
    aggregated_vol = pd.Series(dtype=float)
    counts = pd.Series(dtype=int)
    
    for i, f in enumerate(files):
        if i % 10 == 0:
            print(f"Processed {i}/{len(files)} files...")
        df = load_and_clean_day(f)
        
        # Calculate 1-second log returns
        # Using .copy() to avoid DataFrame fragmentation warnings
        df_clean = df.copy() 
        df_clean['returns'] = np.log(df_clean['Price'] / df_clean['Price'].shift(1))
        
        # Calculate 5-minute (300 seconds) rolling volatility
        df_clean['vol'] = df_clean['returns'].rolling(window=300).std() * 10000
        
        # Use exact 'Time' string as index to perfectly align every day's timestamps
        vol_series = df_clean.set_index('Time')['vol'].dropna()
        
        if aggregated_vol.empty:
            aggregated_vol = vol_series
            counts = pd.Series(1, index=vol_series.index)
        else:
            aggregated_vol = aggregated_vol.add(vol_series, fill_value=0)
            counts = counts.add(pd.Series(1, index=vol_series.index), fill_value=0)
            
    print(f"Processed {len(files)}/{len(files)} files. Calculating final averages...")
    
    # Calculate the mean volatility for each specific second of the trading day
    avg_vol = aggregated_vol / counts
    
    # Sort chronologically by timestamp
    avg_vol = avg_vol.sort_index()
    
    # Apply a light smoothing (60-second rolling mean) to the final average curve 
    # to filter out microscopic noise and make it look like a textbook chart
    smoothed_avg_vol = avg_vol.rolling(window=60, min_periods=1).mean()
    
    # --- Plotting ---
    plt.figure(figsize=(12, 8))
    
    x_axis = np.arange(len(smoothed_avg_vol))
    
    plt.plot(x_axis, smoothed_avg_vol.values, color='indigo', linewidth=3, label='85-Day Average Volatility')
    
    plt.title('The Textbook U-Shape: Averaged Intraday Volatility (85 Days)', fontsize=16, fontweight='bold')
    plt.xlabel('Time of Day', fontsize=12)
    plt.ylabel('Average 5-Minute Rolling Volatility (Basis Points)', fontsize=12)
    
    # Setup x-axis ticks to show actual HH:MM:SS timestamps
    num_ticks = 6
    tick_indices = np.linspace(0, len(x_axis) - 1, num_ticks, dtype=int)
    tick_labels = [smoothed_avg_vol.index[i] for i in tick_indices]
    plt.xticks(tick_indices, tick_labels)
    
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1))
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'avg_uanalysis.png')
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Successfully saved smoothed average plot to {save_path}")

if __name__ == "__main__":
    plot_average_u_shape()
