import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load the dataset
input_file = 'outlier_handled_exl_credit_card_churn_data.csv'
df = pd.read_csv(input_file)

# Feature Engineering 

# Gender Encoding
if 'Gender' in df.columns:
    df['GenderEncoded'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Balance to Salary Ratio
df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)

# Has Balance (binary)
df['HasBalance'] = (df['Balance'] > 0).astype(int)

# Tenure to Age Ratio
df['TenureAgeRatio'] = df['Tenure'] / (df['Age'] + 1)

#  MinMax Scaling 
scaler = MinMaxScaler()
scale_cols = ['Age', 'Tenure', 'Balance', 'EstimatedSalary']

# Fit and transform scaling columns in-place
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# Save the final dataset 

output_file = 'engineered_exl_credit_card_churn_data.csv'
df.to_csv(output_file, index=False)

print(f"Feature engineering complete. Full dataset with engineered features saved to: {output_file}")
