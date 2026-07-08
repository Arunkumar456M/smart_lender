"""
generate_dataset.py
-------------------
Generates a realistic synthetic loan-applicant dataset that mirrors the
classic "Loan Prediction" dataset structure described in the Smart Lender
project brief (gender, marital status, education, employment, income,
loan amount, loan term, credit history, property area -> loan status).

Run:  python generate_dataset.py
Output: loan_data.csv (in the same folder)
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1200

genders = np.random.choice(["Male", "Female"], size=N, p=[0.78, 0.22])
married = np.random.choice(["Yes", "No"], size=N, p=[0.65, 0.35])
dependents = np.random.choice(["0", "1", "2", "3+"], size=N, p=[0.55, 0.18, 0.17, 0.10])
education = np.random.choice(["Graduate", "Not Graduate"], size=N, p=[0.78, 0.22])
self_employed = np.random.choice(["Yes", "No"], size=N, p=[0.14, 0.86])
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=N, p=[0.38, 0.38, 0.24])

# Income correlated with education/employment
base_income = np.where(education == "Graduate", 5800, 3600)
self_emp_adjust = np.where(self_employed == "Yes", np.random.normal(400, 1800, N), 0)
applicant_income = np.clip(
    base_income + np.random.normal(0, 2200, N) + self_emp_adjust, 1000, 45000
).round(0)

coapplicant_income = np.where(
    married == "Yes",
    np.clip(np.random.normal(1800, 1600, N), 0, 15000),
    0
).round(0)

loan_amount = np.clip(
    (applicant_income + coapplicant_income) * np.random.uniform(0.02, 0.09, N),
    9, 700
).round(0)

loan_term_choices = [360, 180, 120, 84, 60, 36, 12]
loan_term_probs = [0.72, 0.10, 0.06, 0.05, 0.03, 0.02, 0.02]
loan_amount_term = np.random.choice(loan_term_choices, size=N, p=loan_term_probs)

credit_history = np.random.choice([1.0, 0.0], size=N, p=[0.84, 0.16])

# --- Introduce some realistic missingness (as in the original dataset) ---
def introduce_nans(arr, frac):
    arr = arr.astype(object)
    idx = np.random.choice(len(arr), size=int(len(arr) * frac), replace=False)
    arr[idx] = np.nan
    return arr

genders = introduce_nans(genders, 0.02)
married = introduce_nans(married, 0.005)
dependents = introduce_nans(dependents, 0.025)
self_employed = introduce_nans(self_employed, 0.05)
loan_amount_f = introduce_nans(loan_amount.astype(object), 0.035)
loan_amount_term_f = introduce_nans(loan_amount_term.astype(object), 0.02)
credit_history_f = introduce_nans(credit_history.astype(object), 0.08)

# --- Determine loan status via a logistic-style rule + noise (ground truth signal) ---
def to_float(x, default):
    return default if (isinstance(x, float) and np.isnan(x)) else float(x)

score = np.zeros(N)
for i in range(N):
    ch = to_float(credit_history_f[i], 1.0)
    la = to_float(loan_amount_f[i], loan_amount[i])
    lt = to_float(loan_amount_term_f[i], loan_amount_term[i])
    total_income = applicant_income[i] + coapplicant_income[i]
    s = 0.0
    s += 3.2 * ch - 0.9          # credit history dominates
    s += 0.00035 * total_income  # income helps
    s -= 0.012 * la              # bigger loans are riskier
    s += 0.15 if education[i] == "Graduate" else -0.15
    s += 0.1 if property_area[i] == "Semiurban" else 0
    s -= 0.1 if property_area[i] == "Rural" else 0
    s += np.random.normal(0, 0.9)  # noise
    score[i] = s

prob_approved = 1 / (1 + np.exp(-score))
loan_status = np.where(prob_approved > 0.5, "Y", "N")

loan_id = [f"LP{str(i).zfill(6)}" for i in range(1, N + 1)]

df = pd.DataFrame({
    "Loan_ID": loan_id,
    "Gender": genders,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income.astype(int),
    "CoapplicantIncome": coapplicant_income.astype(int),
    "LoanAmount": loan_amount_f,
    "Loan_Amount_Term": loan_amount_term_f,
    "Credit_History": credit_history_f,
    "Property_Area": property_area,
    "Loan_Status": loan_status,
})

out_path = "loan_data.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Loan_Status"].value_counts(normalize=True))
