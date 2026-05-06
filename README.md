# Python

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler, StandardScaler, Normalizer

df= pd.read_csv('all_seasons.csv')
df.isnull().sum()
df.isnull().mean()*100
df = df[df.columns[df.isnull().mean() < 0.4]]
for col in df.columns:
    if df[col].dtype == 'object':
        df.fillna({col: df[col].mode()[0]}, inplace=True)
    else:
        df.fillna({col: df[col].median()}, inplace=True)

df.duplicated().sum()
df.shape
df = df.drop_duplicates()

num_cols = df.select_dtypes(include='number').columns
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])
print(df[num_cols].min())
print(df[num_cols].max())

plt.figure(figsize=(15, 10))
sns.heatmap(df[num_cols].corr(), annot=True)
plt.show()
# Histogram
df.hist(figsize=(10, 8))
plt.show()

# Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(data=df)
plt.xticks(rotation=90)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()







