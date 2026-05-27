from flask import Flask, render_template, request
import pickle
import numpy as np
import os
import pandas as pd
import joblib

app = Flask(__name__)

# ---------------- MODEL LOAD ---------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '../model.pkl')
COLUMNS_PATH = os.path.join(BASE_DIR, '../model_columns.pkl')

try:
    model = pickle.load(open(MODEL_PATH, 'rb'))
    model_columns = joblib.load(COLUMNS_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Model loading failed:", e)
    model = None
    model_columns = None


# ---------------- ROUTES ---------------- #

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict')
def predict():
    return render_template('predict.html')


@app.route('/submit', methods=['POST'])
def submit():
    try:
        if model is None:
            return "Model not loaded properly ❌"

        # ---------------- INPUT ---------------- #
        step = float(request.form['step'])
        amount = float(request.form['amount'])
        oldbalanceOrg = float(request.form['oldbalanceOrg'])
        newbalanceOrig = float(request.form['newbalanceOrig'])
        oldbalanceDest = float(request.form['oldbalanceDest'])
        newbalanceDest = float(request.form['newbalanceDest'])
        type_val = request.form['type']

        # ---------------- CREATE RAW INPUT DF ---------------- #
        input_dict = {
            "step": step,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "type": type_val
        }

        input_df = pd.DataFrame([input_dict])

        # ---------------- ONE HOT ENCODING (SAME AS TRAINING) ---------------- #
        input_df = pd.get_dummies(input_df)

        # ---------------- ALIGN COLUMNS (MOST IMPORTANT FIX 🔥) ---------------- #
        input_df = input_df.reindex(columns=model_columns, fill_value=0)

        # ---------------- PREDICTION ---------------- #
        prediction = model.predict(input_df)

        result = (
            "Fraud Transaction ❌"
            if prediction[0] == 1
            else "Safe Transaction ✅"
        )

        return render_template('submit.html', prediction=result)

    except Exception as e:
        return f"Error occurred ❌: {str(e)}"


# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    app.run(debug=True)