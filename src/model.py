from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telecom_customers.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

NUMERIC = ["tenure_months", "monthly_charges"]
CATEGORICAL = ["internet", "contract", "payment"]
BINARY = ["senior", "partner", "dependents", "online_security", "tech_support", "streaming_tv", "paperless"]
FEATURES = NUMERIC + CATEGORICAL + BINARY
TARGET = "churned"

INTERNET = ["DSL", "Fiber optic", "No"]
CONTRACT = ["Month-to-month", "One year", "Two year"]
PAYMENT = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]

# Bands on the estimated probability (about 27% of customers in the data leave).
LOW_CUT, HIGH_CUT = 0.15, 0.45


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def preprocessor(scale=True):
    return ColumnTransformer([("num", StandardScaler() if scale else "passthrough", NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                              ("bin", "passthrough", BINARY)])


def build_model(estimator=None, scale=True):
    est = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1) if estimator is None else estimator
    return Pipeline([("prep", preprocessor(scale)), ("model", est)])


def risk_band(p):
    return "lower" if p < LOW_CUT else "higher" if p >= HIGH_CUT else "moderate"


def predict_churn(model, customer):
    return float(model.predict_proba(pd.DataFrame([customer])[FEATURES])[0, 1])
