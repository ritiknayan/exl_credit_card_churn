import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('cleaned_exl_credit_card_churn_data.csv')

# Create directory for EDA plots
eda_dir = 'eda'
os.makedirs(eda_dir, exist_ok=True)

# Set seaborn style
sns.set_theme(style="whitegrid")

# Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Age'], bins=30, kde=True, color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig(f'{eda_dir}/age_distribution.png')
plt.close()

# Tenure Distribution
if 'Tenure' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Tenure', data=df, palette='Set2')
    plt.title('Tenure Distribution')
    plt.xlabel('Tenure (Years)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{eda_dir}/tenure_distribution.png')
    plt.close()

# Card Type Analysis
if 'CardType' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(x='CardType', data=df, order=df['CardType'].value_counts().index, palette='pastel')
    plt.title('Card Type Distribution')
    plt.xlabel('Card Type')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'{eda_dir}/card_type_distribution.png')
    plt.close()

# Churn Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df, palette='coolwarm')
plt.title('Churn vs Non-Churn Count')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.xticks([0, 1], ['No', 'Yes'])
plt.tight_layout()
plt.savefig(f'{eda_dir}/churn_count.png')
plt.close()

# Correlation Matrix
plt.figure(figsize=(12, 10))
corr = df.select_dtypes(include=['float64', 'int64']).corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', square=True)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig(f'{eda_dir}/correlation_matrix.png')
plt.close()



# Relationship between Age and Churn
plt.figure(figsize=(8, 5))
sns.violinplot(x='Churn', y='Age', data=df, palette='Set3', inner='quartile')
plt.title('Age Distribution by Churn')
plt.xlabel('Churn')
plt.ylabel('Age')
plt.tight_layout()
plt.savefig(f'{eda_dir}/age_vs_churn_violin.png')
plt.close()





print(f"EDA complete. All plots saved in the '{eda_dir}' folder.")
