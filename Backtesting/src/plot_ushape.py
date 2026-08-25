import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from ingestion import load_and_clean_day, get_target_files

def plot_u_shape():
    data_dir = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"
    files = get_target_files(data_dir, max_day=85)
    
    # Pick 5 random days
    random.seed(42) # For reproducibility
    sample_files = random.sample(files, 5)
    
    # Ensure plots directory exists
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    for f in sample_files:
        day_name = os.path.basename(f).replace('.csv', '')
        print(f"Processing {day_name}...")
        df = load_and_clean_day(f)
        
        # Calculate 1-second log returns
        df['returns'] = np.log(df['Price'] / df['Price'].shift(1))
        
        # Calculate 5-minute (300 seconds) rolling volatility (standard deviation)
        # We multiply by 10000 to scale it up for readability (basis points)
        rolling_vol = df['returns'].rolling(window=300).std() * 10000
        
        # To make the x-axis uniform, we just use a percentage of the trading day
        # since some days might be slightly shorter.
        x_axis = np.linspace(0, 100, len(rolling_vol))
        
        # Plot the smoothed volatility to clearly show the U-shape
        plt.plot(x_axis, rolling_vol, label=f'{day_name}', alpha=0.7, linewidth=1.5)

    plt.title('Intraday Volatility Seasonality (The "U-Shape") Across 5 Random Days', fontsize=14)
    plt.xlabel('Time of Day (% of Trading Session elapsed)', fontsize=12)
    plt.ylabel('5-Minute Rolling Volatility (Basis Points)', fontsize=12)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5)
    plt.grid(True, alpha=0.3)
    
    # Add annotations for Open and Close
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    plt.text(1, plt.ylim()[1]*0.9, 'Market Open\n(High Vol)', color='red')
    
    plt.axvline(x=100, color='red', linestyle='--', alpha=0.5)
    plt.text(88, plt.ylim()[1]*0.9, 'Market Close\n(High Vol)', color='red')
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', 'uanalysis.png')
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Successfully saved plot to {save_path}")

if __name__ == "__main__":
    plot_u_shape()
