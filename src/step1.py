import pandas as pd
from scipy.stats import median_abs_deviation

# Read the dataset
df = pd.read_csv("../data/iris.data", header=None, names=["sl", "sw", "pl", "pw", "class"])

# Split the dataset
setosa = df.iloc[:50]
versicolor = df.iloc[50:100]
virginica = df.iloc[100:]

table = []

# Populate the table for each species
for batch_name, batch in [("Setosa", setosa),
                          ("Versicolor", versicolor),
                          ("Virginica", virginica)]:
    # Calculate statistics for this species
    row = {
        'label': batch_name,
        'missing': batch['sw'].isnull().sum(),          # Count of missing values
        'min': batch['sw'].min(),                       # Minimum value
        'q1': batch['sw'].quantile(0.25),               # First quartile (25th percentile)
        'med': batch['sw'].median(),                    # Median (50th percentile)
        'q3': batch['sw'].quantile(0.75),               # Third quartile (75th percentile)
        'p95': batch['sw'].quantile(0.95),              # 95th percentile
        'max': batch['sw'].max(),                       # Maximum value
        'mean': batch['sw'].mean(),                     # Arithmetic mean
        'range': batch['sw'].max() - batch['sw'].min(), # Range (max - min)
        'iqr': batch['sw'].quantile(0.75) - batch['sw'].quantile(0.25),  # Interquartile range
        'std': batch['sw'].std(ddof=1),                 # Sample standard deviation (n-1)
        'std_pop': batch['sw'].std(ddof=0),             # Population standard deviation (n)
        'mad': median_abs_deviation(batch['sw'])        # Median absolute deviation
    }

    table.append(row)

# Convert to DataFrame
result_table = pd.DataFrame(table)

# Save to CSV file
result_table.to_csv('statistics.csv', index=False)