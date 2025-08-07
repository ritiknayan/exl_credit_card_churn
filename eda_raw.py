import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load raw data
df = pd.read_csv('exl_credit_card_churn_data.csv')

# Create directory to store EDA plots
eda_dir = 'eda_raw'
os.makedirs(eda_dir, exist_ok=True)

sns.set_theme(style="whitegrid")

# ========== Missing Value Heatmap ==========
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title('Missing Values Heatmap')
plt.tight_layout()
plt.savefig(f'{eda_dir}/missing_values_heatmap.png')
plt.close()

# ========== Missing Value Count Bar Chart ==========
missing_counts = df.isnull().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)

if not missing_counts.empty:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=missing_counts.values, y=missing_counts.index, palette='magma')
    plt.title('Missing Value Count per Column')
    plt.xlabel('Missing Count')
    plt.ylabel('Column')
    plt.tight_layout()
    plt.savefig(f'{eda_dir}/missing_value_counts.png')
    plt.close()


# ==========  Value Counts for Categorical Columns ==========
cat_cols = ['Gender', 'HasCrCard', 'IsActiveMember', 'CardType']
for col in cat_cols:
    if col in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x=col, data=df, order=df[col].astype(str).value_counts().index, palette='Set2')
        plt.title(f'Value Counts for {col}')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{eda_dir}/countplot_{col.lower()}.png')
        plt.close()

# ========== 6. Invalid Entry Checks ==========

# Gender Validation
if 'Gender' in df.columns:
    gender_counts = df['Gender'].astype(str).str.strip().value_counts()
    gender_counts.plot(kind='bar', color='orange', figsize=(6, 4))
    plt.title('Gender Distribution (Check for invalid entries)')
    plt.xlabel('Gender')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{eda_dir}/gender_validation.png')
    plt.close()

# Churn Validation
if 'Churn' in df.columns:
    plt.figure(figsize=(6, 4))
    df['Churn'].astype(str).value_counts().plot(kind='bar', color='teal')
    plt.title('Churn Value Distribution (Valid: 0/1)')
    plt.xlabel('Churn Value')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{eda_dir}/churn_validation.png')
    plt.close()



print(f"\nRaw Data EDA complete. All plots saved to: '{eda_dir}' folder.")
