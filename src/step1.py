import pandas as pd
from scipy.stats import median_abs_deviation


#خواندن فایل
df = pd.read_csv("../data/iris.data",header=None,names=["sl","sw","pl","pw","class"])

#جدا سازی
setosa = df.iloc[:50]
versicolor = df.iloc[50:100]
virginica = df.iloc[100:]


table = []

# 4. پر کردن جدول برای هر دسته
for batch_name, batch in [("Setosa", setosa),
                          ("Versicolor", versicolor),
                          ("Virginica", virginica)]:
    # محاسبه آمارها برای این دسته
    row = {
        'label': batch_name,
        'missing': batch['sw'].isnull().sum(),
        'min': batch['sw'].min(),
        'q1': batch['sw'].quantile(0.25),
        'med': batch['sw'].median(),
        'q3': batch['sw'].quantile(0.75),
        'p95': batch['sw'].quantile(0.95),
        'max': batch['sw'].max(),
        'mean': batch['sw'].mean(),
        'range': batch['sw'].max() - batch['sw'].min(),
        'iqr': batch['sw'].quantile(0.75) - batch['sw'].quantile(0.25),
        'std': batch['sw'].std(ddof=1),
        'std_pop': batch['sw'].std(ddof=0),
        'mad': median_abs_deviation(batch['sw'])
    }

    table.append(row)

# تبدیل به DataFrame
result_table = pd.DataFrame(table)

# 7. ذخیره در CSV
result_table.to_csv('statistics.csv',index=False)