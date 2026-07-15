# Smart Lender - Applicant Credit Approval Prediction

Smart Lender is an end-to-end machine learning web application that automates the credit underwriting and loan evaluation process. By evaluating applicant demographic, occupational, and financial data, the system predicts whether a loan application should be approved or rejected.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Dataset Description & Features](#dataset-description--features)
3. [System Architecture](#system-architecture)
4. [Entity Relationship (ER) Diagram](#entity-relationship-er-diagram)
5. [Project Workflow & Epics](#project-workflow--epics)
6. [Model Training & Performance](#model-training--performance)
7. [Flask Web Application](#flask-web-application)
8. [Installation & How to Run](#installation--how-to-run)
9. [Expected Outputs & Verification](#expected-outputs--verification)
10. [Troubleshooting Guidelines](#troubleshooting-guidelines)
11. [Conclusion & Future Enhancements](#conclusion--future-enhancements)

---

## Problem Statement
Traditional bank loan approval processes are manual, paper-intensive, inconsistent, and highly prone to human bias. Applicants often face long waiting times for assessments, and financial institutions incur significant operational costs. 

**Smart Lender** addresses this challenge by employing predictive analytics. By training machine learning classifiers on historical loan application data, the system helps credit officers make faster, data-driven, and highly consistent lending decisions, minimizing credit defaults and human error.

---

## Dataset Description & Features
The project is trained on the classic **Loan Prediction Dataset** (containing 614 rows). The system evaluates the following features:

| Feature Name | Type | Description | Values / Encoding |
| :--- | :--- | :--- | :--- |
| **Loan_ID** | Categorical | Unique Identifier for each applicant | String (e.g., LP001002) |
| **Gender** | Categorical | Gender of the applicant | Male (1), Female (0) |
| **Married** | Categorical | Marital status of the applicant | Yes (1), No (0) |
| **Dependents** | Categorical | Number of dependents of the applicant | 0, 1, 2, 3+ (3) |
| **Education** | Categorical | Educational qualifications | Graduate (1), Not Graduate (0) |
| **Self_Employed** | Categorical | Whether the applicant is self-employed | Yes (1), No (0) |
| **ApplicantIncome** | Continuous | Monthly income of the primary applicant | Numerical (USD) |
| **CoapplicantIncome**| Continuous | Monthly income of the co-applicant | Numerical (USD) |
| **LoanAmount** | Continuous | Loan amount requested | Numerical (USD, in Thousands) |
| **Loan_Amount_Term** | Continuous | Repayment period term | Numerical (Months, e.g., 360) |
| **Credit_History** | Categorical | Credit history status (highly predictive) | Good (1.0), Bad (0.0) |
| **Property_Area** | Categorical | Geographic location classification | Rural (0), Semiurban (1), Urban (2) |
| **Loan_Status** | Categorical | Approval prediction (Target Variable) | Y (1), N (0) |

---

## System Architecture
Smart Lender is designed using a clean, modular **Three-Tier Architecture**:

1. **User Interface (UI) Layer (Presentation Tier)**:
   - Built using responsive HTML5 pages styled with a professional banking-themed CSS (`style.css`).
   - Enables users to view system details, input applicant data via a structured form, and view real-time prediction reports.
2. **Backend/API Layer (Application Tier)**:
   - Powered by Flask (`app.py`), which exposes routes for rendering HTML, parsing POST request payloads, mapping text selections to correct numeric encodings, scaling numerical inputs, and routing inputs to the machine learning model.
3. **AI/ML Service Layer (Data/Analytics Tier)**:
   - Comprises the trained machine learning model (`rdf.pkl`) and the pre-fitted StandardScaler (`scale.pkl`).
   - Features a model training pipeline (`train_model.py`) that implements data cleaning, imputation, class balancing (SMOTE), training, and cross-validation comparisons.

---

## Entity Relationship (ER) Diagram

### ER Diagram Visual (Mermaid)
```mermaid
erDiagram
    USER ||--o{ LOAN_APPLICATION : "submits"
    APPLICANT_PROFILE ||--|| LOAN_APPLICATION : "linked_to"
    CREDIT_HISTORY ||--|| LOAN_APPLICATION : "assessed_by"
    LOAN_APPLICATION ||--|| PREDICTION_RESULT : "produces"
    MODEL ||--o{ PREDICTION_RESULT : "generates"

    USER {
        int user_id PK
        string name
        string role "Credit Officer / Applicant"
        string email
    }

    APPLICANT_PROFILE {
        int profile_id PK
        int user_id FK
        string gender
        string married
        string dependents
        string education
        string self_employed
    }

    CREDIT_HISTORY {
        int credit_history_id PK
        int user_id FK
        float credit_history_score "0.0 or 1.0"
        int active_loans_count
    }

    LOAN_APPLICATION {
        int application_id PK
        int profile_id FK
        float applicant_income
        float coapplicant_income
        float loan_amount
        float loan_amount_term
        string property_area
    }

    MODEL {
        int model_id PK
        string model_name "Random Forest Classifier"
        string version
        float train_accuracy
        float test_accuracy
    }

    PREDICTION_RESULT {
        int prediction_id PK
        int application_id FK
        int model_id FK
        string prediction_status "Approved / Rejected"
        float confidence_score
        datetime generated_at
    }
```

### Relationship Rules
- **User to Loan Applications (1:N)**: A Credit Officer or Applicant can submit/manage multiple loan applications over time.
- **Applicant Profile to Loan Application (1:1)**: Each loan application is linked to one specific applicant profile containing personal details.
- **Credit History to Loan Application (1:1)**: Every application relies on one consolidated credit history score record during analysis.
- **Loan Application to Prediction Result (1:1)**: Each loan evaluation request produces exactly one credit decision outcome (Approved or Rejected).
- **Model to Prediction Result (1:N)**: The same trained ML model (e.g. Random Forest version 1.0) is used to generate multiple prediction results.

---

## Project Workflow & Epics

- **Epic 1: Data Collection & Architecture Design**
  - Download historical loan prediction data, creating local fallback simulation scripts (`get_dataset.py`) to generate data if offline.
  - Define directory structure, architecture specifications, and software requirements.
- **Epic 2: Visualizing & Analyzing the Data (EDA)**
  - Implement univariate visualizations (distributions of income, terms, and loan amounts; count plots for demographics).
  - Implement bivariate studies (categorical distributions against target values) and multivariate visualizations (swarmplots and correlation heatmaps).
- **Epic 3: Data Preprocessing**
  - Impute missing numerical features with the median, and categorical columns with the mode.
  - Map categorical texts to numeric labels.
  - Balance classes (Approved vs. Rejected) using SMOTE.
  - Apply standard scaling to inputs and save the configuration to `scale.pkl`.
- **Epic 4: Model Building & Evaluation**
  - Train Decision Tree, Random Forest, K-Nearest Neighbors, and Gradient Boosting/XGBoost models.
  - Run 5-fold cross-validation and print confusion matrices and classification reports.
  - Save the best classifier (Random Forest) to `rdf.pkl` in the Flask folder.
- **Epic 5: Application Building**
  - Develop Flask routing handlers, HTML templates, and custom CSS styling for the interface.
  - Implement dynamic form-handling, input scaling, and prediction output mapping.
- **Epic 6: Run & Verification**
  - End-to-end integration tests, documenting commands and error troubleshooting strategies.

---

## Model Training & Performance
The model pipeline was trained using a balanced dataset (via SMOTE) and evaluated on 4 classifiers. The comparison results are as follows:

| Model Name | Test Accuracy | 5-Fold CV Mean | Status |
| :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | 81.00% | 83.54% | Highest Accuracy |
| **Random Forest** | 79.93% | 80.53% | Selected & Exported (`rdf.pkl`) |
| **Decision Tree** | 77.42% | 79.12% | Evaluated |
| **K-Nearest Neighbors** | 70.25% | 72.74% | Evaluated |

*Note: While XGBoost achieved slightly higher raw accuracy, Random Forest has been exported as `rdf.pkl` to fulfill the standard configuration requirements. It achieves strong, generalizable performance without overfitting (80.5% CV score).*

---

## Flask Web Application
The application includes three templates:
1. `home.html`: Welcomes users, introduces the machine learning criteria, and links to the form.
2. `predict.html`: Collects applicant properties. Categorical inputs use clean dropdown selectors, and numeric features use bounded validation number inputs.
3. `submit.html`: Displays whether the credit decision is "Loan will be Approved" (emerald green badge) or "Loan will not be Approved" (coral red badge), along with a summary of the processed features.

---

## Installation & How to Run

### Step 1: Clone and Navigate to Project Root
Ensure you are in the directory containing `requirements.txt`.
```bash
cd SmartLender
```

### Step 2: Set up Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download and Train the ML Model
Before running the server, make sure you download the dataset and train the model to output `rdf.pkl` and `scale.pkl` to the Flask directory.
```bash
# 1. Download/Generate the CSV
cd Training
python get_dataset.py

# 2. Run the preprocessing, training, and export pipeline
python train_model.py
```

### Step 5: Start the Flask Server
Navigate to the `Flask/` directory and run `app.py`.
```bash
cd ../Flask
python app.py
```
Open your browser and navigate to the localhost link printed in your terminal:
`http://127.0.0.1:5000/`

---

## Expected Outputs & Verification

- **Case 1: Approval Profile**
  - **Inputs**: Graduate, Married, 1 Dependent, Self Employed: No, Applicant Income: $6000, Coapplicant Income: $2500, Loan Amount: $150 (thousands), Term: 360, Credit History: Good (1.0), Property Area: Semiurban.
  - **Expected Output**: **`Loan will be Approved`**
- **Case 2: Rejection Profile**
  - **Inputs**: Not Graduate, Not Married, 0 Dependents, Self Employed: Yes, Applicant Income: $2000, Coapplicant Income: $0, Loan Amount: $350 (thousands), Term: 360, Credit History: Bad (0.0), Property Area: Rural.
  - **Expected Output**: **`Loan will not be Approved`**

---

## Troubleshooting Guidelines

- **Missing Dataset (`FileNotFoundError`)**:
  - *Cause*: The script could not read the CSV file.
  - *Fix*: Run `python get_dataset.py` inside the `Training/` directory first. This will attempt to download the raw dataset or generate a synthetic one if you are offline.
- **Model Files Missing on Startup**:
  - *Cause*: You did not execute the training script, so `rdf.pkl` and `scale.pkl` do not exist in the `Flask/` folder.
  - *Fix*: Navigate to `Training/` and run `python train_model.py`.
- **Package Installation Failures**:
  - *Cause*: Pre-compiled binaries for packages like `xgboost` are missing on Windows.
  - *Fix*: Ensure you have Microsoft Visual C++ Build Tools installed, or use a precompiled wheel. If `xgboost` continues to fail, remove it from `requirements.txt`; `train_model.py` is configured with a dynamic fallback to scikit-learn's `GradientBoostingClassifier` if `xgboost` is unavailable.

---

## Conclusion & Future Enhancements
**Smart Lender** demonstrates how machine learning can successfully support faster, more accurate, and objective loan assessments. The developed pipeline covers data collection, EDA, missing value handling, categorical encoding, class balancing with SMOTE, StandardScaler scaling, multi-model evaluation, and Flask deployment.

### Future Improvements
1. **Real-time Credit Score Validation**: Integrate third-party API services (e.g. Experian, Equifax) to validate credit histories.
2. **Advanced Ensemble Methods**: Implement voting classifiers or stack ensemble models for increased precision.
3. **Model Explainability**: Integrate SHAP (SHapley Additive exPlanations) or LIME in the report view to explain *why* a loan was approved or rejected.
4. **Database Integration**: Connect Flask routes to a production SQL database (e.g., PostgreSQL) to persist applicants' profiles and credit histories for auditing.
