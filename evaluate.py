import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load actual and predicted values
y_test = pd.read_csv('y_test.csv')
y_pred = pd.read_csv('y_pred.csv')

# Convert to 1D array (important fix)
y_test = y_test.values.ravel()
y_pred = y_pred.values.ravel()

# 🔥 OPTIONAL CLEAN FIX (avoid shape issues)
y_test = pd.Series(y_test)
y_pred = pd.Series(y_pred)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))