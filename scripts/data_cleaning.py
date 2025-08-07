import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('exl_credit_card_churn_data.csv')

print("Shape before cleaning:",df.shape)


# Standardize categorical columns
df['Gender'] = df['Gender'].astype(str).str.strip().str.title()
df['HasCrCard'] = df['HasCrCard'].astype(str).str.strip().str.lower()
df['IsActiveMember'] = df['IsActiveMember'].astype(str).str.strip().str.lower()

# Map 'Yes'/'No' and '1'/'0' strings to binary
yes_no_map = {'yes': 1, 'no': 0, '1': 1, '0': 0}
df['HasCrCard'] = df['HasCrCard'].map(yes_no_map)
df['IsActiveMember'] = df['IsActiveMember'].map(yes_no_map)

# 3. Filter valid Gender values
df = df[df['Gender'].isin(['Male', 'Female'])]

# 4. Handle Age: convert, filter out invalid ranges
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df = df[df['Age'].between(18, 100)]

# 5. Clean Balance column
df['Balance'] = pd.to_numeric(df['Balance'], errors='coerce')
df = df[df['Balance'] >= 0]

# 6. Clean EstimatedSalary column
df['EstimatedSalary'] = pd.to_numeric(df['EstimatedSalary'], errors='coerce')
df = df[df['EstimatedSalary'] > 0]

# 7. Clean Churn column
df['Churn'] = df['Churn'].astype(str).str.strip()
df = df[df['Churn'].isin(['0', '1'])]
df['Churn'] = df['Churn'].astype(int)

# 8. Drop any remaining missing values
df.dropna(inplace=True)

# 9. Convert columns to integer type
int_columns = ['Age', 'Tenure', 'NumOfProducts', 'HasCrCard', 'IsActiveMember']
for col in int_columns:
    if col in df.columns:
        df[col] = df[col].astype(int)

# 10. Save the cleaned data
df.to_csv('cleaned_exl_credit_card_churn_data.csv', index=False)
print('Data cleaned and saved as cleaned_exl_credit_card_churn_data.csv')


