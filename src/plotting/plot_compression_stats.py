
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# Data extracted from the user Image
data = {
    'Vocab Size': [94, 128, 256, 512, 1024, 4096, 5139],
    'Total Tokens': [2435, 2229, 2037, 1858, 1721, 1529, 1493],  # Kept for CSV export
    'Compression Ratio': [1.94, 2.11, 2.31, 2.54, 2.74, 3.08, 3.16]
}

df = pd.DataFrame(data)

# Set ICML-friendly style
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    plt.style.use('seaborn-paper')

# Font settings (Helvetica/Arial, sizes 12/14)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'lines.linewidth': 2,
    'lines.markersize': 8
})

fig, ax1 = plt.subplots(figsize=(6, 4))
ax1.set_facecolor('white')
fig.patch.set_facecolor('white')

# Plot Compression Ratio only (Single Axis)
color = 'tab:blue' 
ax1.set_xlabel('Vocabulary Size')
ax1.set_ylabel('Compression Ratio', color='black') # Axis label black for standard single plot

# Plotting
line1 = ax1.plot(df['Vocab Size'], df['Compression Ratio'], marker='o', color=color, label='Compression Ratio', linestyle='-')



ax1.tick_params(axis='y', labelcolor='black')
ax1.set_xscale('log')
ax1.set_xticks(df['Vocab Size'])
ax1.set_xticklabels(df['Vocab Size'], rotation=45) # Rotate labels to prevent overlap
ax1.set_ylim(bottom=0) # Start y-axis from 0
ax1.grid(True, which='major', linestyle='--', alpha=0.3, color='black')

# Legend
ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='black', framealpha=1)

# Layout adjustments
plt.tight_layout()

# Save paths
output_dir = 'paper/icml2026/figures/compression_stats'
os.makedirs(output_dir, exist_ok=True)

# Save Plot
output_path_pdf = os.path.join(output_dir, 'compression_stats_plot.pdf')
plt.savefig(output_path_pdf, format='pdf', dpi=300, bbox_inches='tight')
output_path_png = os.path.join(output_dir, 'compression_stats_plot.png')
plt.savefig(output_path_png, format='png', dpi=300, bbox_inches='tight')

# Save Data (includes Total Tokens)
data_path = os.path.join(output_dir, 'compression_stats_data.csv')
df.to_csv(data_path, index=False)
print(f"Data saved to {data_path}")

print(f"Plots saved to {output_dir}")
