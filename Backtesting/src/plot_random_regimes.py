import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import random
from ingestion import load_and_clean_day, get_target_files

def plot_random_regimes(num_days=5):
    data_dir = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"
    files = get_target_files(data_dir, max_day=85)
    
    random.seed(42)
    sample_files = random.sample(files, num_days)
    
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'plots'), exist_ok=True)
    
    for f in sample_files:
        day_name = os.path.basename(f).replace('.csv', '')
        print(f"\nAnalyzing {day_name}...")
        
        # Load data safely avoiding fragmentation
        df_raw = load_and_clean_day(f)
        df = df_raw[['Time', 'Price']].copy()
        
        df['TimeDelta'] = pd.to_timedelta(df['Time'])
        df['Seconds'] = df['TimeDelta'].dt.total_seconds()
        
        chunk_size = 1800 # 30 minutes
        df['Chunk'] = (df['Seconds'] // chunk_size).astype(int)
        df['LogPrice'] = np.log(df['Price'])
        
        q = 60 # 60-second variance vs 1-second variance
        chunk_results = {}
        
        for chunk_id, group in df.groupby('Chunk'):
            if len(group) < 300:
                continue
                
            ret_1 = group['LogPrice'].diff().dropna()
            ret_q = group['LogPrice'].diff(periods=q).dropna()
            
            if len(ret_1) < 2 or len(ret_q) < 2:
                continue
                
            var_1 = ret_1.var()
            var_q = ret_q.var()
            
            if var_1 == 0:
                continue
                
            vr = var_q / (q * var_1)
            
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
            print(f"  Chunk {chunk_id}: VR = {vr:.2f} -> {regime}")

        # Plotting
        plt.figure(figsize=(15, 7))
        plt.plot(df['Seconds'], df['Price'], color='black', linewidth=1.5, label='EBX Price')
        
        for res in chunk_results.values():
            plt.axvspan(res['start_sec'], res['end_sec'], color=res['color'], alpha=0.3)
            
        def format_func(value, tick_number):
            hours = int(value // 3600)
            minutes = int((value % 3600) // 60)
            return f"{hours:02d}:{minutes:02d}"
            
        plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(format_func))
        plt.title(f'Intraday Regime Classification - {day_name.capitalize()}', fontsize=16, fontweight='bold')
        plt.xlabel('Time of Day', fontsize=12)
        plt.ylabel('Price', fontsize=12)
        
        red_patch = mpatches.Patch(color='red', alpha=0.3, label='Mean Reverting (VR < 0.9)')
        blue_patch = mpatches.Patch(color='blue', alpha=0.3, label='Momentum (VR > 1.1)')
        green_patch = mpatches.Patch(color='green', alpha=0.3, label='Random Walk (0.9 < VR < 1.1)')
        plt.legend(handles=[red_patch, blue_patch, green_patch], loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
        
        plt.grid(True, alpha=0.2)
        
        save_path = os.path.join(os.path.dirname(__file__), '..', 'plots', f'regime_analysis_{day_name}.png')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close() # Close figure to free memory
        print(f"Saved {save_path}")

if __name__ == "__main__":
    plot_random_regimes()
