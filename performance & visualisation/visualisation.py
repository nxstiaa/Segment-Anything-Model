import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Load data from CSV files
original_data = pd.read_csv("/vol/bitbucket/nc624/sam/segment-anything/outputs/PerformanceSummary_original.csv")
preprocessed_data = pd.read_csv("/vol/bitbucket/nc624/sam/segment-anything/outputs/PerformanceSummary_preprocessed.csv")

# Plot settings
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
metrics = ["DICE", "Hausdorff95"]
phases = ["Diastole", "Systole", "Overall"]
x = np.arange(len(phases))
width = 0.35

for i, metric in enumerate(metrics):
    ax = axs[i]
    ori = original_data[original_data["Metric"] == metric]
    pre = preprocessed_data[preprocessed_data["Metric"] == metric]

    ax.bar(x - width/2, ori["Mean"], width, yerr=ori["Std"], label='Original', capsize=5)
    ax.bar(x + width/2, pre["Mean"], width, yerr=pre["Std"], label='Preprocessed', capsize=5)

    ax.set_title(f"{metric} Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(phases)
    ax.set_ylabel("Mean ± Std")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("metric_comparison.png", dpi=300)
