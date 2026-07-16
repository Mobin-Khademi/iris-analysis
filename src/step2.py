import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# read the dataset
df = pd.read_csv("../data/iris.data", header=None, names=["sl", "sw", "pl", "pw", "class"])


counts = df["class"].value_counts()

# bar plots

plt.figure(figsize = (8,7))
plt.bar(counts.index, counts.values, color = ['blue' , 'green' , 'red'] , align = 'center')
plt.title("counts of species")
plt.xlabel("species")
plt.ylabel("count")
plt.savefig('../dist/barplot_species_counts.png', dpi=300, bbox_inches='tight')
plt.show()


# box plot

setosa_sw = df[df['class'] == 'Iris-setosa']['sw']
versicolor_sw = df[df['class'] == 'Iris-versicolor']['sw']
virginica_sw = df[df['class'] == 'Iris-virginica']['sw']

plt.figure(figsize=(10, 6))
plt.boxplot([setosa_sw, versicolor_sw, virginica_sw],
            labels=['Setosa', 'Versicolor', 'Virginica'])
plt.title('Comparison of Sepal Width Across Iris Species')
plt.ylabel('Sepal Width (cm)')
plt.grid(True, alpha=0.3)
plt.savefig('../dist/boxplot_sepal_width.png', dpi=300, bbox_inches='tight')
plt.show()

setosa_pl = df[df['class'] == 'Iris-setosa']['pl']
versicolor_pl = df[df['class'] == 'Iris-versicolor']['pl']
virginica_pl = df[df['class'] == 'Iris-virginica']['pl']

plt.figure(figsize=(10, 6))
plt.boxplot([setosa_pl, versicolor_pl, virginica_pl],
            labels=['Setosa', 'Versicolor', 'Virginica'])
plt.title('Comparison of petal length Across Iris Species')
plt.ylabel('petal length (cm)')
plt.grid(True, alpha=0.3)
plt.savefig('../dist/boxplot_petal_length.png', dpi=300, bbox_inches='tight')
plt.show()

# Histograms
plt.figure(figsize=(8, 5))
plt.hist(df['sw'], bins=20, alpha=0.7, edgecolor='black')
plt.title('Histogram of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.savefig('../dist/histogram_sepal_width.png', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(df['pl'], bins=20, alpha=0.7, edgecolor='black',color='red')
plt.title('Histogram of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.savefig('../dist/histogram_petal_length.png', dpi=300, bbox_inches='tight')
plt.show()


# q plot

plt.figure(figsize=(10, 6))

for species, color in [('Iris-setosa', 'blue'), ('Iris-versicolor', 'green'), ('Iris-virginica', 'red')]:
    data = df[df['class'] == species]['pl']
    quantiles = np.linspace(0, 1, len(data))
    plt.plot(quantiles, np.sort(data), color=color, linewidth=2, label=species)

plt.xlabel('Quantile')
plt.ylabel('Petal Length (cm)')
plt.title('Quantile Plot - Petal Length by Species')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/qqplot_petal_length.png', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(10, 6))

for species, color in [('Iris-setosa', 'blue'), ('Iris-versicolor', 'green'), ('Iris-virginica', 'red')]:
    data = df[df['class'] == species]['sw']
    quantiles = np.linspace(0, 1, len(data))
    plt.plot(quantiles, np.sort(data), color=color, linewidth=2, label=species)

plt.xlabel('Quantile')
plt.ylabel('Sepal Width (cm)')
plt.title('Quantile Plot - Sepal Width by Species')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/qqplot_sepal_width.png', dpi=300, bbox_inches='tight')
plt.show()

# Scatter Plots

# Settings
colors = {'Iris-setosa': 'blue', 'Iris-versicolor': 'green', 'Iris-virginica': 'red'}
species_list = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
species_names = ['Setosa', 'Versicolor', 'Virginica']

# ============================================
# Plot 1: sl vs sw
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['sl'], data['sw'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('sl')
plt.ylabel('sw')
plt.title('sl vs sw')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_sl_vs_sw.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================
# Plot 2: sl vs pl
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['sl'], data['pl'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('sl')
plt.ylabel('pl')
plt.title('sl vs pl')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_sl_vs_pl.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================
# Plot 3: sl vs pw
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['sl'], data['pw'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('sl')
plt.ylabel('pw')
plt.title('sl vs pw')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_sl_vs_pw.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================
# Plot 4: sw vs pl
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['sw'], data['pl'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('sw')
plt.ylabel('pl')
plt.title('sw vs pl')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_sw_vs_pl.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================
# Plot 5: sw vs pw
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['sw'], data['pw'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('sw')
plt.ylabel('pw')
plt.title('sw vs pw')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_sw_vs_pw.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================
# Plot 6: pl vs pw
# ============================================
plt.figure(figsize=(8, 6))
for s in species_list:
    data = df[df['class'] == s]
    plt.scatter(data['pl'], data['pw'], color=colors[s], label=s.split('-')[1], alpha=0.7)
plt.xlabel('pl')
plt.ylabel('pw')
plt.title('pl vs pw')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('../dist/scatter_pl_vs_pw.png', dpi=300, bbox_inches='tight')
plt.show()



#########3
plt.figure(figsize=(12, 7))
# For each species
for species in species_list:
    # Petal length data for this species
    data = df[df['class'] == species]['pl'].dropna()


    kde = stats.gaussian_kde(data, bw_method='scott')  # bw_method: bandwidth (smoothing parameter)

    # Create range for plotting
    x_range = np.linspace(0, 8, 500)  # petal length range from 0 to 8 cm

    # Calculate PDF values at each point
    pdf_values = kde(x_range)

    # Plot PDF curve
    plt.plot(x_range, pdf_values, color=colors[species],
             linewidth=3, label=f'{species_names[species_list.index(species)]} (n={len(data)})')

    # Fill under the curve with transparency
    plt.fill_between(x_range, pdf_values, alpha=0.2, color=colors[species])

# Guideline for important points
plt.axvline(x=2.5, color='gray', linestyle='--', alpha=0.7, label='Decision boundaries')
plt.axvline(x=5.0, color='gray', linestyle='--', alpha=0.7)

plt.xlabel('Petal Length (cm)', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.title('Probability Density Function (PDF) - Petal Length by Species', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 8)
plt.ylim(0, 1.2)

# Add text labels
plt.text(0.5, 1.1, 'Setosa', fontsize=10, color='blue', fontweight='bold')
plt.text(2.8, 0.8, 'Versicolor', fontsize=10, color='green', fontweight='bold')
plt.text(5.2, 0.6, 'Virginica', fontsize=10, color='red', fontweight='bold')

plt.tight_layout()
plt.savefig('../dist/pdf_petal_length_species.png', dpi=300, bbox_inches='tight')
plt.show()