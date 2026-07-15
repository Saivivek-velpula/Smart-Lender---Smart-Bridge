import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Determine the absolute directory containing app.py to locate artifacts correctly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "rdf.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scale.pkl")

# Lazy loading variables for model and scaler
model = None
scaler = None

def load_artifacts():
    global model, scaler
    if model is None or scaler is None:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(
                "Model files (rdf.pkl or scale.pkl) are missing. "
                "Please run train_model.py in the Training folder first to generate them."
            )
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/submit', methods=['POST'])
def submit():
    try:
        # Load artifacts if not already loaded
        load_artifacts()

        # Retrieve form data and convert to appropriate format
        gender_raw = request.form.get('Gender')
        married_raw = request.form.get('Married')
        dependents_raw = request.form.get('Dependents')
        education_raw = request.form.get('Education')
        self_employed_raw = request.form.get('Self_Employed')
        
        applicant_income = float(request.form.get('ApplicantIncome', 0))
        coapplicant_income = float(request.form.get('CoapplicantIncome', 0))
        loan_amount = float(request.form.get('LoanAmount', 0))
        loan_amount_term = float(request.form.get('Loan_Amount_Term', 360))
        
        credit_history_raw = request.form.get('Credit_History')
        property_area_raw = request.form.get('Property_Area')

        # Mapping dictionaries (matching train_model.py exactly)
        gender_map = {'Male': 1, 'Female': 0}
        married_map = {'Yes': 1, 'No': 0}
        dependents_map = {'0': 0, '1': 1, '2': 2, '3+': 3}
        education_map = {'Graduate': 1, 'Not Graduate': 0}
        self_employed_map = {'Yes': 1, 'No': 0}
        credit_history_map = {'1.0': 1.0, '0.0': 0.0}
        property_area_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}

        # Apply mapping
        gender = gender_map.get(gender_raw, 1) # default male
        married = married_map.get(married_raw, 1) # default yes
        dependents = dependents_map.get(dependents_raw, 0)
        education = education_map.get(education_raw, 1) # default graduate
        self_employed = self_employed_map.get(self_employed_raw, 0) # default no
        credit_history = credit_history_map.get(credit_history_raw, 1.0)
        property_area = property_area_map.get(property_area_raw, 1) # default semiurban

        # Create DataFrame matching scaler columns
        feature_names = [
            'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
            'Credit_History', 'Property_Area'
        ]
        
        input_data = pd.DataFrame([[
            gender, married, dependents, education, self_employed,
            applicant_income, coapplicant_income, loan_amount, loan_amount_term,
            credit_history, property_area
        ]], columns=feature_names)

        # Scale features
        scaled_data_arr = scaler.transform(input_data)
        scaled_data = pd.DataFrame(scaled_data_arr, columns=feature_names)

        # Predict
        prediction = model.predict(scaled_data)[0]
        
        # Display human-readable result
        result = "Approved" if prediction == 1 else "Rejected"
        
        # Gather inputs for rendering on submit.html (useful for user confirmation)
        input_summary = {
            "Gender": gender_raw,
            "Married": married_raw,
            "Dependents": dependents_raw,
            "Education": education_raw,
            "Self_Employed": self_employed_raw,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": "Good" if credit_history_raw == "1.0" else "Bad",
            "Property_Area": property_area_raw
        }

        return render_template('submit.html', prediction=result, inputs=input_summary)

    except Exception as e:
        error_msg = f"Error during prediction: {str(e)}"
        return render_template('submit.html', error=error_msg)

if __name__ == '__main__':
    # Initialize/warm-up artifacts loading on startup
    try:
        load_artifacts()
        print("Model and scaler loaded successfully on startup.")
    except Exception as e:
        print(f"Warning on startup loading: {e}")
        
    app.run(debug=True)
