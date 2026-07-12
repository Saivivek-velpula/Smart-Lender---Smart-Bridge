import os
import pandas as pd
import numpy as np
import urllib.request

def retrieve_or_generate_dataset():
    dataset_dir = os.path.join("..", "Dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    csv_path = os.path.join(dataset_dir, "loan_prediction.csv")

    # List of raw URLs to try downloading from
    urls = [
        "https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv",
        "https://raw.githubusercontent.com/aditya-vijaykumar/Loan-Prediction-Dataset/master/train.csv",
        "https://raw.githubusercontent.com/prasant-singh/Loan-Prediction-Dataset/master/train.csv"
    ]

    download_success = False
    for url in urls:
        print(f"Attempting to download dataset from: {url}")
        try:
            # Use urllib to download to avoid external dependency issues
            urllib.request.urlretrieve(url, csv_path)
            # Verify the file is not empty and is a valid CSV
            df = pd.read_csv(csv_path)
            if len(df) > 100 and "Loan_Status" in df.columns:
                print(f"Successfully downloaded and verified dataset from {url}")
                download_success = True
                break
        except Exception as e:
            print(f"Failed to download from {url}. Error: {e}")
            if os.path.exists(csv_path):
                os.remove(csv_path)

    if not download_success:
        print("Generating realistic synthetic dataset locally...")
        np.random.seed(42)
        n_samples = 614

        # Generate Loan_IDs
        loan_ids = [f"LP{i:06d}" for i in range(1002, 1002 + n_samples)]

        # Generate variables with similar distributions to the actual dataset
        genders = np.random.choice(["Male", "Female", np.nan], size=n_samples, p=[0.79, 0.19, 0.02])
        married = np.random.choice(["Yes", "No", np.nan], size=n_samples, p=[0.64, 0.35, 0.01])
        dependents = np.random.choice(["0", "1", "2", "3+", np.nan], size=n_samples, p=[0.57, 0.16, 0.16, 0.09, 0.02])
        education = np.random.choice(["Graduate", "Not Graduate"], size=n_samples, p=[0.78, 0.22])
        self_employed = np.random.choice(["Yes", "No", np.nan], size=n_samples, p=[0.13, 0.82, 0.05])

        # Skewed Income distributions (lognormal)
        # Scale parameters to match mean ~5400, median ~3800
        applicant_income = np.random.lognormal(mean=8.2, sigma=0.6, size=n_samples).astype(int)
        
        # CoapplicantIncome: ~45% have 0 coapplicant income, rest is lognormal
        has_coapplicant = np.random.choice([0, 1], size=n_samples, p=[0.45, 0.55])
        coapplicant_income = np.zeros(n_samples)
        coapplicant_income_values = np.random.lognormal(mean=7.5, sigma=0.5, size=n_samples)
        coapplicant_income[has_coapplicant == 1] = coapplicant_income_values[has_coapplicant == 1]
        coapplicant_income = coapplicant_income.astype(int)

        # LoanAmount: lognormal, mean ~146, median ~128 (thousands)
        # We will add some missing values (~3.5%)
        loan_amount = np.random.lognormal(mean=4.8, sigma=0.45, size=n_samples).astype(int)
        loan_amount = np.where(np.random.rand(n_samples) < 0.035, np.nan, loan_amount)

        # Loan_Amount_Term: standard terms with 360 being ~85%
        term_options = [12.0, 36.0, 60.0, 84.0, 120.0, 180.0, 240.0, 300.0, 360.0, 480.0, np.nan]
        term_probs = [0.002, 0.003, 0.003, 0.006, 0.005, 0.07, 0.006, 0.006, 0.85, 0.029, 0.02]
        loan_amount_term = np.random.choice(term_options, size=n_samples, p=term_probs)

        # Credit_History: 1.0 (~84%), 0.0 (~16%), with ~8% missing
        credit_history = np.random.choice([1.0, 0.0, np.nan], size=n_samples, p=[0.77, 0.15, 0.08])

        # Property_Area: Rural/Semiurban/Urban
        property_area = np.random.choice(["Rural", "Semiurban", "Urban"], size=n_samples, p=[0.29, 0.38, 0.33])

        # Generate Loan_Status (highly dependent on Credit_History)
        # In actual dataset:
        # P(Y | Credit_History=1.0) ~ 0.79
        # P(Y | Credit_History=0.0) ~ 0.08
        # P(Y | Credit_History=NaN) ~ 0.70
        loan_status = []
        for i in range(n_samples):
            ch = credit_history[i]
            inc = applicant_income[i] + coapplicant_income[i]
            amt = loan_amount[i] if not np.isnan(loan_amount[i]) else 146
            
            # Simple rule-based approval simulation with random noise
            # credit history is the major driver
            if ch == 1.0:
                p_approve = 0.85
                # decrease if income-to-loan ratio is bad
                if inc / amt < 15:
                    p_approve -= 0.15
            elif ch == 0.0:
                p_approve = 0.05
            else: # Missing credit history
                p_approve = 0.70
                if inc / amt < 15:
                    p_approve -= 0.20
            
            status = "Y" if np.random.rand() < p_approve else "N"
            loan_status.append(status)

        df = pd.DataFrame({
            "Loan_ID": loan_ids,
            "Gender": genders,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
            "Loan_Status": loan_status
        })

        df.to_csv(csv_path, index=False)
        print(f"Synthetic dataset of {n_samples} samples generated at: {csv_path}")

if __name__ == "__main__":
    retrieve_or_generate_dataset()
