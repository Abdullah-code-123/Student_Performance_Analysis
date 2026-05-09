import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# TASK 2 - DESCRIPTIVE STATISTICS


df = pd.read_csv("data/StudentsPerformance.csv")

print("*"*50)
print("DATASET INFO")
print("*"*50)
print(df.shape)
print(df.head())

cols = ['math score', 'reading score', 'writing score']

print("\n" + "="*50)
print("MEAN, MEDIAN, MODE, STD, MIN, MAX")
print("="*50)
for col in cols:
    print(f"\n--- {col} ---")
    print(f"Mean:   {df[col].mean():.2f}")
    print(f"Median: {df[col].median():.2f}")
    print(f"Mode:   {df[col].mode()[0]}")
    print(f"Std:    {df[col].std():.2f}")
    print(f"Min:    {df[col].min()}")
    print(f"Max:    {df[col].max()}")

print("\n" + "="*50)
print("MEAN VS MEDIAN COMPARISON")
print("="*50)
print(df[cols].agg(['mean', 'median']))

print("\n" + "="*50)
print("GROUPBY GENDER")
print("="*50)
print(df.groupby('gender')[cols].mean().round(2))

print("\n" + "="*50)
print("GROUPBY PARENTAL EDUCATION")
print("="*50)
print(df.groupby('parental level of education')[cols].mean().round(2))

# TASK 3 - DATA CLEANING

print("\n" + "="*50)
print("TASK 3 - CREATING MESSY DATASET")
print("="*50)
messy = df.copy()
np.random.seed(42)
for col in cols:
    messy.loc[messy.sample(frac=0.05).index, col] = np.nan
messy = pd.concat([messy, messy.sample(20)], ignore_index=True)
messy.loc[messy.sample(5).index, 'math score'] = 200
messy.to_csv("data/messy_students.csv", index=False)
print("Messy dataset created! Shape:", messy.shape)

print("\n" + "="*50)
print("MESSY DATA PROBLEMS")
print("="*50)
print("Missing values:\n", messy.isnull().sum())
print("\nDuplicates:", messy.duplicated().sum())
print("\nOutliers (math > 100):\n", messy[messy['math score'] > 100])

print("\n" + "="*50)
print("CLEANING STEPS")
print("="*50)
df_clean = messy.copy()
for col in cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
print("Missing values fixed!")
df_clean.drop_duplicates(inplace=True)
print("Duplicates removed!")
for col in cols:
    df_clean[col] = df_clean[col].clip(upper=100)
print("Outliers fixed!")
df_clean.to_csv("data/cleaned_students.csv", index=False)

print("\n" + "="*50)
print("BEFORE VS AFTER")
print("="*50)
print(f"BEFORE - Shape: {messy.shape} | Missing: {messy.isnull().sum().sum()} | Dupes: {messy.duplicated().sum()}")
print(f"AFTER  - Shape: {df_clean.shape} | Missing: {df_clean.isnull().sum().sum()} | Dupes: {df_clean.duplicated().sum()}")

# TASK 4 - EDA & CORRELATION

print("\n" + "="*50)
print("TASK 4 - EDA GROUPBY ANALYSIS")
print("="*50)
df = pd.read_csv("data/cleaned_students.csv")

print("\nBy Gender:")
print(df.groupby('gender')[cols].mean().round(2))

print("\nBy Race/Ethnicity:")
print(df.groupby('race/ethnicity')[cols].mean().round(2))

print("\nBy Parental Education:")
print(df.groupby('parental level of education')[cols].mean().round(2))

print("\nBy Test Preparation:")
print(df.groupby('test preparation course')[cols].mean().round(2))

print("\n" + "="*50)
print("CORRELATION MATRIX")
print("="*50)
print(df[cols].corr().round(2))

# ============================================================
# TASK 5 - DATA VISUALIZATION
# ============================================================

df = pd.read_csv("data/cleaned_students.csv")

# Plot 1 - Histogram with KDE
plt.figure(figsize=(8,5))
sns.histplot(df['math score'], kde=True, color='steelblue')
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.grid(True)
plt.savefig("plot1_histogram.png")
plt.show()
print("Plot 1 saved!")

# Plot 2 - Boxplot by gender
plt.figure(figsize=(8,5))
sns.boxplot(x='gender', y='math score', data=df, palette='Set2')
plt.title("Math Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Math Score")
plt.grid(True)
plt.savefig("plot2_boxplot.png")
plt.show()
print("Plot 2 saved!")

# Plot 3 - Scatter plot
plt.figure(figsize=(8,5))
sns.scatterplot(x='reading score', y='writing score', hue='gender', data=df, alpha=0.6)
plt.title("Reading vs Writing Score by Gender")
plt.xlabel("Reading Score")
plt.ylabel("Writing Score")
plt.grid(True)
plt.savefig("plot3_scatter.png")
plt.show()
print("Plot 3 saved!")

# Plot 4 - Bar chart
avg = df.groupby('parental level of education')['math score'].mean().sort_values()
plt.figure(figsize=(10,5))
avg.plot(kind='bar', color='coral')
plt.title("Avg Math Score by Parental Education")
plt.xlabel("Parental Education")
plt.ylabel("Average Math Score")
plt.xticks(rotation=45, ha='right')
plt.grid(True)
plt.savefig("plot4_barchart.png")
plt.show()
print("Plot 4 saved!")

# Plot 5 - Combined 2x2
fig, axes = plt.subplots(2, 2, figsize=(14,10))
fig.suptitle("Student Performance Dashboard", fontsize=16)

sns.histplot(df['math score'], kde=True, ax=axes[0,0], color='steelblue')
axes[0,0].set_title("Math Score Distribution")
axes[0,0].grid(True)

sns.boxplot(x='gender', y='math score', data=df, ax=axes[0,1], palette='Set2')
axes[0,1].set_title("Math Score by Gender")
axes[0,1].grid(True)

sns.scatterplot(x='reading score', y='writing score', hue='gender', data=df, ax=axes[1,0], alpha=0.5)
axes[1,0].set_title("Reading vs Writing Score")
axes[1,0].grid(True)

avg.plot(kind='bar', ax=axes[1,1], color='coral')
axes[1,1].set_title("Avg Math by Parental Education")
axes[1,1].set_xticklabels(axes[1,1].get_xticklabels(), rotation=45, ha='right')
axes[1,1].grid(True)

plt.tight_layout()
plt.savefig("best_visualization.png", dpi=150)
plt.show()
print("Combined plot saved!")