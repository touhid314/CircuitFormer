
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# Data extracted from the user Image
data = {
    'Vocab Size': [94, 128, 256, 512, 1024],
    'Success Rate (%)': [70, 71, 73, 83, 72],
    'Validity Rate (%)': [99, 100, 100, 100, 100]
}

df = pd.DataFrame(data)

# Set ICML-friendly style
# Using a clean style, compatible with 'seaborn-v0_8-paper' or similar if available, 
# otherwise manual distinct styling.
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    plt.style.use('seaborn-paper')

# Increase font sizes slightly for readability in a two-column format
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial'], # Fallback to Arial if Helvetica not found
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'lines.linewidth': 2,
    'lines.markersize': 8
})

fig, ax1 = plt.subplots(figsize=(6, 4)) # Typical width for single column figure in double column paper

# Plot Success Rate
color = 'tab:blue'
ax1.set_xlabel('Vocabulary Size')
ax1.set_ylabel('Success Rate (%)', color=color)
line1 = ax1.plot(df['Vocab Size'], df['Success Rate (%)'], marker='o', color=color, label='Success Rate', linestyle='-')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_xscale('log')
ax1.set_xticks(df['Vocab Size'])
ax1.set_xticklabels(df['Vocab Size'])
ax1.set_ylim(60, 90) # Adjust ylim to show variation clearly

# Plot Validity Rate on a secondary axis
color2 = 'tab:green'
ax2 = ax1.twinx()
ax2.set_ylabel('Validity Rate (%)', color=color2, fontsize=14)
line2 = ax2.plot(df['Vocab Size'], df['Validity Rate (%)'], marker='^', color=color2, label='Validity Rate', linestyle='--')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(95, 101) # Zoom in for validity logic

# Set lines to be dark and visible (>= 0.5 points, we use 2.0)
# Ensure no gray background
ax1.set_facecolor('white')
fig.patch.set_facecolor('white')

# Combine legends
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='lower right', frameon=True, facecolor='white', edgecolor='black', framealpha=1)

# Do not include a title inside the figure
# plt.title('Performance vs. Vocabulary Size') 
plt.grid(True, which='major', linestyle='--', alpha=0.3, color='black') # Light distinct grid
plt.tight_layout()

# Save
# Save
output_dir = 'paper/icml2026/figures/vocab_performance'
os.makedirs(output_dir, exist_ok=True)

# Save Plot
output_path = os.path.join(output_dir, 'vocab_performance_plot.pdf')
plt.savefig(output_path, format='pdf', dpi=300, bbox_inches='tight')
output_path_png = os.path.join(output_dir, 'vocab_performance_plot.png')
plt.savefig(output_path_png, format='png', dpi=300, bbox_inches='tight')

# Save Data
data_path = os.path.join(output_dir, 'vocab_performance_data.csv')
df.to_csv(data_path, index=False)
print(f"Data saved to {data_path}")

print(f"Plots saved to {output_dir}")

print(f"Plots saved to {output_dir}")
