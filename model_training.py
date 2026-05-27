import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import joblib

# Load processed data
X = pd.read_csv('X.csv')
y = pd.read_csv('y.csv')

print("Data Loaded ✅")

# 🔥 IMPORTANT FIX: align columns (prevents 7 vs 11 error)
model_columns = joblib.load('model_columns.pkl')
X = X.reindex(columns=model_columns, fill_value=0)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data Split Done ✅")

# Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

# Train model
model.fit(X_train, y_train.values.ravel())

print("Model Trained ✅")

# Prediction
y_pred = model.predict(X_test)

# Save predictions
pd.DataFrame(y_test).to_csv('y_test.csv', index=False)
pd.DataFrame(y_pred).to_csv('y_pred.csv', index=False)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model Saved as model.pkl ✅")