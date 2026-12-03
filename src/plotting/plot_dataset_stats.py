import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# Data from the CircuitBench100 test-set statistics (data/circuitbench100/)
data = {
    'Category': [
        'Amplifiers', 'Filters', 'Power Electronics', 'Logic & Digital', 
        'Oscillators', 'Biasing & References', 'Basic Components', 
        'Modeling & Equivalent', 'Sensors & Opto', 'System/Control', 'RF/Lines'
    ],
    'Count': [
        24, 11, 6, 5, 3, 12, 18, 13, 3, 2, 3
    ]
}

df = pd.DataFrame(data)
# Sort by count for better visualization
df = df.sort_values('Count', ascending=True)

# Set ICML-friendly style
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    plt.style.use('seaborn-paper')

# Font settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'lines.linewidth': 2
})

fig, ax = plt.subplots(figsize=(8, 5))
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# Horizontal Bar Plot
bars = ax.barh(df['Category'], df['Count'], color='tab:blue', edgecolor='black', alpha=0.8)

# Add value labels
for bar in bars:
    width = bar.get_width()
    ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, 
            str(int(width)), 
            ha='left', va='center', fontweight='bold')

ax.set_xlabel('Number of Circuits')
# ax.set_ylabel('Circuit Category') # distinct enough without label
ax.set_xlim(0, 30) # Add some space for labels
ax.grid(True, axis='x', linestyle='--', alpha=0.3)

plt.tight_layout()

# Save
output_dir = 'paper/icml2026/figures/dataset_stats'
os.makedirs(output_dir, exist_ok=True)

output_path_pdf = os.path.join(output_dir, 'dataset_distribution.pdf')
plt.savefig(output_path_pdf, format='pdf', dpi=300, bbox_inches='tight')

output_path_png = os.path.join(output_dir, 'dataset_distribution.png')
plt.savefig(output_path_png, format='png', dpi=300, bbox_inches='tight')

# Save Data
csv_path = os.path.join(output_dir, 'dataset_stats.csv')
df.to_csv(csv_path, index=False)
print(f"Data saved to {csv_path}")

print(f"Plots saved to {output_dir}")
