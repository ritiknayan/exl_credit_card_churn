import pandas as pd

# Load the cleaned dataset
df = pd.read_csv('cleaned_exl_credit_card_churn_data.csv')

# Define columns for outlier handling
columns_to_check = ['Age', 'Tenure', 'Balance', 'EstimatedSalary']

# Function to apply IQR filtering
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower_bound) & (dataframe[column] <= upper_bound)]

# Apply IQR outlier filtering for each column
for col in columns_to_check:
    if col in df.columns:
        df = remove_outliers_iqr(df, col)

# Save the result to a new CSV file
output_file = 'outlier_handled_exl_credit_card_churn_data.csv'
df.to_csv(output_file, index=False)

print(f"Outliers removed using IQR method for columns {columns_to_check}")
print(f"File saved as: {output_file}")
