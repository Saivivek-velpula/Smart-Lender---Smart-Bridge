import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

# Try importing XGBoost, otherwise fallback to Gradient Boosting
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

def load_data():
    dataset_path = os.path.join("..", "Dataset", "loan_prediction.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please run get_dataset.py first.")
    
    df = pd.read_csv(dataset_path)
    print("--- Dataset Information ---")
    print(f"Shape: {df.shape}")
    print(df.info())
    print("\n--- Missing Values Count ---")
    print(df.isnull().sum())
    print("\n--- Target Class Value Counts ---")
    print(df['Loan_Status'].value_counts())
    return df

def preprocess_data(df):
    df_clean = df.copy()
    
    # Drop Loan_ID as it's just an identifier
    if 'Loan_ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Loan_ID'])

    # Fill missing values
    # Categorical columns: fill with mode
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Credit_History', 'Property_Area']
    for col in cat_cols:
        mode_val = df_clean[col].mode()[0]
        df_clean[col] = df_clean[col].fillna(mode_val)
        print(f"Filled missing in '{col}' with mode: {mode_val}")

    # Numerical columns: fill with median
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
    for col in num_cols:
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)
        print(f"Filled missing in '{col}' with median: {median_val}")

    # Explicit Mapping Dictionary for Categorical features
    mappings = {
        'Gender': {'Male': 1, 'Female': 0},
        'Married': {'Yes': 1, 'No': 0},
        'Dependents': {'0': 0, '1': 1, '2': 2, '3+': 3},
        'Education': {'Graduate': 1, 'Not Graduate': 0},
        'Self_Employed': {'Yes': 1, 'No': 0},
        'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
        'Loan_Status': {'Y': 1, 'N': 0}
    }

    # Apply mappings
    for col, mapping in mappings.items():
        if col in df_clean.columns:
            # Ensure any string columns are mapped correctly
            df_clean[col] = df_clean[col].map(mapping)

    # Cast Credit_History to float/int
    df_clean['Credit_History'] = df_clean['Credit_History'].astype(float)
    df_clean['Loan_Amount_Term'] = df_clean['Loan_Amount_Term'].astype(float)

    print("\nMissing values after imputation:")
    print(df_clean.isnull().sum())
    
    return df_clean

def balance_and_scale(df_clean):
    # Separate features and target
    X = df_clean.drop(columns=['Loan_Status'])
    y = df_clean['Loan_Status']

    print("\n--- Class Distribution Before SMOTE ---")
    print(y.value_counts())

    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    print("\n--- Class Distribution After SMOTE ---")
    print(y_res.value_counts())

    # Apply StandardScaler to X_res
    scaler = StandardScaler()
    X_scaled_arr = scaler.fit_transform(X_res)
    X_scaled = pd.DataFrame(X_scaled_arr, columns=X.columns)

    # Save scale.pkl in Flask directory
    flask_dir = os.path.join("..", "Flask")
    os.makedirs(flask_dir, exist_ok=True)
    scaler_path = os.path.join(flask_dir, "scale.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved successfully to: {scaler_path}")

    return X_scaled, y_res

# Model evaluation functions
def evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    print(f"\n==================== {model_name} ====================")
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Testing Accuracy: {test_acc:.4f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))
    
    # Cross Validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"5-Fold Cross-Validation Accuracy (on Train): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    
    return model, test_acc, cv_scores.mean()

def decisionTree(X_train, X_test, y_train, y_test):
    dt = DecisionTreeClassifier(random_state=42, max_depth=5)
    return evaluate_model(dt, "Decision Tree", X_train, X_test, y_train, y_test)

def randomForest(X_train, X_test, y_train, y_test):
    rf = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=7)
    return evaluate_model(rf, "Random Forest", X_train, X_test, y_train, y_test)

def KNN(X_train, X_test, y_train, y_test):
    knn = KNeighborsClassifier(n_neighbors=5)
    return evaluate_model(knn, "K-Nearest Neighbors (KNN)", X_train, X_test, y_train, y_test)

def XGB(X_train, X_test, y_train, y_test):
    if HAS_XGB:
        xgb_clf = XGBClassifier(random_state=42, n_estimators=100, max_depth=5, use_label_encoder=False, eval_metric='logloss')
        name = "XGBoost Classifier"
    else:
        xgb_clf = GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=5)
        name = "Gradient Boosting Classifier (scikit-learn)"
    return evaluate_model(xgb_clf, name, X_train, X_test, y_train, y_test)

def main():
    # Load and preprocess
    df = load_data()
    df_clean = preprocess_data(df)
    X_scaled, y_res = balance_and_scale(df_clean)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_res, test_size=0.33, random_state=42
    )
    print(f"\nTraining set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")

    # Train all 4 models
    dt_model, dt_acc, dt_cv = decisionTree(X_train, X_test, y_train, y_test)
    rf_model, rf_acc, rf_cv = randomForest(X_train, X_test, y_train, y_test)
    knn_model, knn_acc, knn_cv = KNN(X_train, X_test, y_train, y_test)
    xgb_model, xgb_acc, xgb_cv = XGB(X_train, X_test, y_train, y_test)

    # Compare models
    models_info = {
        "Decision Tree": (dt_model, dt_acc, dt_cv),
        "Random Forest": (rf_model, rf_acc, rf_cv),
        "KNN": (knn_model, knn_acc, knn_cv),
        "XGBoost/GB": (xgb_model, xgb_acc, xgb_cv)
    }

    print("\n==================== Model Comparison Summary ====================")
    for name, (model, acc, cv_score) in models_info.items():
        print(f"{name:25s} | Test Accuracy: {acc:.4f} | 5-Fold CV Mean: {cv_score:.4f}")

    # Select and save best model
    # Random Forest is specified as the model to save as rdf.pkl.
    # We will save the Random Forest model specifically as requested.
    best_model_name = "Random Forest"
    best_model = rf_model
    
    flask_dir = os.path.join("..", "Flask")
    model_path = os.path.join(flask_dir, "rdf.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"\nBest Model ({best_model_name}) saved successfully to: {model_path}")

if __name__ == "__main__":
    main()
