import os
import pickle
import pandas as pd

def test_predictions():
    # Paths
    flask_dir = os.path.join("..", "Flask")
    model_path = os.path.join(flask_dir, "rdf.pkl")
    scaler_path = os.path.join(flask_dir, "scale.pkl")

    print("Verifying artifacts existence...")
    assert os.path.exists(model_path), "rdf.pkl is missing!"
    assert os.path.exists(scaler_path), "scale.pkl is missing!"
    print("Artifacts found.")

    # Load artifacts
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print("Model and Scaler loaded successfully.")

    # Column names must match training order
    feature_names = [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
        'Credit_History', 'Property_Area'
    ]

    # Case 1: High creditworthiness profile (Should predict Approved - 1)
    # Married Graduate, $6000 + $2500 Income, $150k Loan, Good Credit History, Semiurban Property
    case1_data = pd.DataFrame([[
        1, 1, 1, 1, 0,  # Male, Yes, 1, Graduate, No
        6000, 2500, 150, 360, # Income, Co-income, Loan, Term
        1.0, 1 # Good Credit, Semiurban
    ]], columns=feature_names)
    
    scaled_case1_arr = scaler.transform(case1_data)
    scaled_case1 = pd.DataFrame(scaled_case1_arr, columns=feature_names)
    pred1 = model.predict(scaled_case1)[0]
    print(f"Case 1 Prediction (Strong Credit Profile): {pred1} ({'Approved' if pred1 == 1 else 'Rejected'})")

    # Case 2: Low creditworthiness profile (Should predict Rejected - 0)
    # Unmarried Non-Graduate, $2000 Income, $350k Loan (unrealistic), Bad Credit History, Rural Property
    case2_data = pd.DataFrame([[
        1, 0, 0, 0, 1,  # Male, No, 0, Not Graduate, Yes
        2000, 0, 350, 360, # Income, Co-income, Loan, Term
        0.0, 0 # Bad Credit, Rural
    ]], columns=feature_names)
    
    scaled_case2_arr = scaler.transform(case2_data)
    scaled_case2 = pd.DataFrame(scaled_case2_arr, columns=feature_names)
    pred2 = model.predict(scaled_case2)[0]
    print(f"Case 2 Prediction (Weak Credit Profile): {pred2} ({'Approved' if pred2 == 1 else 'Rejected'})")

    print("\nVerification Test Completed successfully!")

if __name__ == "__main__":
    test_predictions()
