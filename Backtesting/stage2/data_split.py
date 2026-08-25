"""
STAGE 2: CHRONOLOGICAL TRAIN / VALIDATION SPLIT
================================================
Strictly enforces temporal causality (zero look-ahead bias).
- Available days: 70 total (Days 1-64 and 80-85, skipping 65-79)
- Train / In-Sample (IS): First 70% of chronological sessions (Days 1 to 49 -> 49 days)
- Validation / Out-of-Sample (OOS): Last 30% of chronological sessions (Days 50 to 85 -> 21 days)
"""

import os
import glob
import pandas as pd

DATA_DIR = "/media/lazarus/New Volume/kaggle_cache/datasets/hawkwild/ebx-20-days/versions/7"

def get_train_val_split(data_dir=DATA_DIR, train_pct=0.70):
    # Find all target files up to Day 85
    all_files = glob.glob(os.path.join(data_dir, "*.csv"))
    valid_files = []
    
    for f in all_files:
        base = os.path.basename(f)
        num_str = ''.join(filter(str.isdigit, base))
        if num_str:
            d = int(num_str)
            # Strictly between Day 1 and Day 85
            if 1 <= d <= 85:
                valid_files.append((d, f))
                
    # Sort strictly chronologically by calendar day
    valid_files.sort(key=lambda x: x[0])
    
    total_days = len(valid_files)
    split_idx = int(total_days * train_pct)
    
    train_files = valid_files[:split_idx]
    val_files = valid_files[split_idx:]
    
    train_day_nums = [x[0] for x in train_files]
    val_day_nums = [x[0] for x in val_files]
    
    print("=== CHRONOLOGICAL DATA SPLIT SUMMARY ===")
    print(f"Total Available Sessions: {total_days} days (skipping missing Days 65-79)")
    print(f"\n[IN-SAMPLE / TRAIN SET] ({len(train_day_nums)} days, {len(train_day_nums)/total_days*100:.1f}%):")
    print(f"  Day Range: Day {train_day_nums[0]} to Day {train_day_nums[-1]}")
    print(f"  Day List:  {train_day_nums}")
    
    print(f"\n[OUT-OF-SAMPLE / VALIDATION SET] ({len(val_day_nums)} days, {len(val_day_nums)/total_days*100:.1f}%):")
    print(f"  Day Range: Day {val_day_nums[0]} to Day {val_day_nums[-1]}")
    print(f"  Day List:  {val_day_nums}")
    
    # Assert zero leakage
    assert max(train_day_nums) < min(val_day_nums), "FATAL: Temporal leak detected between train and val sets!"
    print("\n[VERIFICATION PASS] Zero temporal leakage: All training days strictly precede validation days.")
    
    return train_files, val_files

if __name__ == '__main__':
    get_train_val_split()
