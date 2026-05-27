import pandas as pd
import joblib

# Load dataset (FIX: .xls is actually CSV here)
df = pd.read_csv('D:/fraud_detection_project/dataset/cleaned_fraud.xls')

print("Dataset Shape:", df.shape)
print(df.head())

# Drop unnecessary columns (safe check)
df.drop(columns=['nameOrig', 'nameDest'], errors='ignore', inplace=True)

# Check null values
print("Null values:\n", df.isnull().sum())

# Fill missing values (safe method)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert categorical → numeric
if 'type' in df.columns:
    df = pd.get_dummies(df, columns=['type'], drop_first=True)

# Define features and target
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# 🔥 IMPORTANT FIX: Save column order (THIS FIXES YOUR ERROR)
joblib.dump(X.columns, 'model_columns.pkl')

# Save processed data
X.to_csv('X.csv', index=False)
y.to_csv('y.csv', index=False)

print("Preprocessing Done ✅")
print("Columns saved for model alignment ✅")