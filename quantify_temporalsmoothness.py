import pandas as pd
import glob
import os
import numpy as np

# Folder containing the CSVs
csv_folder = "/vol/bitbucket/nc624/sam/segment-anything/outputs/segmentedMasksFrames_TemporalSmoothness"

# List of videos you want to process
video_list = [
    "0X10A28877E97DF540",
    "0X1012703CDC1436FE",
    "0X105B9EF57DE45DCB",
    "0X102CFB07F752AAE6",
    "0X100CF05D141FF143"
]

results = []

for video in video_list:
    csv_path = os.path.join(csv_folder, f"{video}_mask_area.csv")
    if not os.path.exists(csv_path):
        print(f"CSV not found for {video}, skipping")
        continue
    
    df = pd.read_csv(csv_path)
    mask_areas = df['MaskArea'].values
    
    # Compute frame-to-frame differences
    delta_area = np.abs(np.diff(mask_areas))
    
    mean_delta = np.mean(delta_area)
    std_delta = np.std(delta_area)
    
    results.append({
        "Video": video,
        "MeanDeltaArea": mean_delta,
        "StdDeltaArea": std_delta
    })

# Convert to DataFrame for easy printing or saving
results_df = pd.DataFrame(results)
print(results_df)
