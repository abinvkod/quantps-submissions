import os
import pandas as pd
import numpy as np
import glob
from typing import Dict, List, Tuple

def get_target_files(data_dir: str, max_day: int = 85) -> List[str]:
    """
    Finds the files corresponding to Day 1 through Day 85.
    (Assuming files contain the day number in their name, e.g., 'day_1.csv')
    """
    # Grab all csv or parquet files
    all_files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.parquet"))
    target_files = []
    
    for f in all_files:
        # A simple heuristic to extract day number from filename. 
        # This might need adjustment once we see the exact file naming convention.
        base = os.path.basename(f)
        numbers = [int(s) for s in base if s.isdigit()]
        if numbers:
            # Assuming the numbers in the filename denote the day
            # e.g., 'ebx_day_42.csv' -> 42
            num_str = ''.join([s for s in base if s.isdigit()])
            if num_str:
                day = int(num_str)
                if 1 <= day <= max_day:
                    target_files.append(f)
                    
    # Sort files naturally
    target_files.sort(key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
    return target_files

def check_data_hygiene(df: pd.DataFrame, file_name: str) -> Dict:
    """
    Performs sanity checks on a single day's dataframe.
    Expects columns: 'Time', 'Price' (among others).
    """
    report = {
        'file_name': os.path.basename(file_name),
        'row_count': len(df),
        'missing_timestamps': 0,
        'duplicate_timestamps': 0,
        'zero_negative_prices': 0,
        'nan_prices': 0,
        'flat_lines': 0,
        'bad_ticks': 0
    }
    
    if 'Time' not in df.columns or 'Price' not in df.columns:
        return report

    # 1. Duplicate Timestamps
    report['duplicate_timestamps'] = df['Time'].duplicated().sum()

    # 2. Missing Timestamps (Assuming 1-second sampling)
    # Convert HH:MM:SS to a pandas timedelta to easily find gaps
    time_series = pd.to_timedelta(df['Time'])
    time_diffs = time_series.diff().dt.total_seconds()
    
    # A gap of > 1 second implies missing timestamps
    report['missing_timestamps'] = (time_diffs > 1).sum()

    # 3. NaNs and Zero/Negative Prices
    report['nan_prices'] = df['Price'].isna().sum()
    report['zero_negative_prices'] = (df['Price'] <= 0).sum()

    # 4. Flat-lined Stretches (e.g., price doesn't change for > 300 consecutive seconds)
    # We can measure this by finding streaks of 0 price diffs
    price_diffs = df['Price'].diff()
    # Create groups of consecutive identical prices
    streak_groups = (price_diffs != 0).cumsum()
    streak_counts = streak_groups.value_counts()
    # Let's define a flatline as 5 minutes (300 seconds) of no price change
    report['flat_lines'] = (streak_counts > 300).sum()

    # 5. Bad Ticks (extreme price jumps)
    # E.g., a single second jump of > 5% is highly suspicious in normal equity markets
    pct_change = df['Price'].pct_change().abs()
    report['bad_ticks'] = (pct_change > 0.05).sum()

    return report

def load_and_clean_day(file_path: str) -> pd.DataFrame:
    """
    Loads a daily file and applies the decided cleaning policy.
    """
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_parquet(file_path)
        
    # Forward-fill prices to prevent look-ahead bias
    if 'Price' in df.columns:
        df['Price'] = df['Price'].ffill()
        
    # Optional: Set Time as index
    # df['Time'] = pd.to_timedelta(df['Time'])
    # df.set_index('Time', inplace=True)
    
    return df

def run_hygiene_report(data_dir: str):
    """
    Runs the hygiene pipeline across all target files and prints a summary.
    """
    files = get_target_files(data_dir)
    print(f"Found {len(files)} files to process (Days 1-85).")
    
    all_reports = []
    
    for f in files:
        df = load_and_clean_day(f)
        report = check_data_hygiene(df, f)
        all_reports.append(report)
        
    report_df = pd.DataFrame(all_reports)
    
    print("\n--- HYGIENE REPORT SUMMARY ---")
    print(f"Total Rows Analyzed: {report_df['row_count'].sum():,}")
    print(f"Total Duplicate Timestamps: {report_df['duplicate_timestamps'].sum():,}")
    print(f"Total Missing Timestamps (Gaps > 1s): {report_df['missing_timestamps'].sum():,}")
    print(f"Total NaN Prices: {report_df['nan_prices'].sum():,}")
    print(f"Total Zero/Negative Prices: {report_df['zero_negative_prices'].sum():,}")
    print(f"Total Flat-lined Stretches (>5m): {report_df['flat_lines'].sum():,}")
    print(f"Total Suspicious Ticks (>5% jump): {report_df['bad_ticks'].sum():,}")
    
    return report_df

if __name__ == "__main__":
    # Test path (we will point this to the downloaded Kaggle data later)
    test_dir = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"
    run_hygiene_report(test_dir)
