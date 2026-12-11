"""
prediction.py
=============
STAGES 8 + 11: Customer risk prediction and Power BI exports.

Main ideas
----------
* predict_proba() gives the CHURN PROBABILITY (0 to 1) for a customer.
* The probability is converted into a risk category with two configurable thresholds:
      probability <  LOW_THRESHOLD   -> Low
      probability <  HIGH_THRESHOLD  -> Medium
      otherwise                      -> High
* For the table of ALL customers we use "out-of-fold" predictions
  (cross_val_predict). Each customer is scored by a model that did NOT see that
  customer during training. Without this, a model would score its own training
  customers unrealistically well (over-confident probabilities).

How to run
----------
    python src/prediction.py
creates the files inside the powerbi/ folder.
"""

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from data_cleaning import PROJECT_ROOT, load_clean_data, split_features_target
from recommendations import recommendations_as_text
from train_model import MODELS_DIR, RANDOM_STATE

POWERBI_DIR = PROJECT_ROOT / "powerbi"

# ---- configurable risk thresholds (you can change these!) -------------------
LOW_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.60
RISK_ORDER = ["Low", "Medium", "High"]


def categorize_risk(probability: float, low: float = LOW_THRESHOLD,
                    high: float = HIGH_THRESHOLD) -> str:
    """Convert one churn probability into Low / Medium / High."""
    if probability < low:
        return "Low"
    if probability < high:
        return "Medium"
    return "High"


def load_model(name: str = "best_model.joblib"):
    """Load the trained pipeline saved by train_model.py."""
    path = MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run:  python src/train_model.py")
    return joblib.load(path)


def predict_customer(model, customer: dict, low: float = LOW_THRESHOLD,
                     high: float = HIGH_THRESHOLD) -> dict:
    """Predict churn probability + risk for ONE customer given as a dictionary."""
    row = pd.DataFrame([customer])                       # one-row table
    probability = float(model.predict_proba(row)[0, 1])  # column 1 = probability of churn
    return {"probability": probability, "risk": categorize_risk(probability, low, high)}


def score_all_customers(df: pd.DataFrame, model, low: float = LOW_THRESHOLD,
                        high: float = HIGH_THRESHOLD) -> pd.DataFrame:
    """Add ChurnProbability, RiskCategory and Recommendations to every customer."""
    X, y = split_features_target(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # clone() = fresh unfitted copy of the pipeline, trained 5 times on 4/5 of the data
    proba = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]

    out = df.copy()
    out["ChurnFlag"] = y
    out["ChurnProbability"] = proba.round(4)
    out["RiskCategory"] = [categorize_risk(p, low, high) for p in proba]
    out["TenureGroup"] = pd.cut(out["tenure"], bins=[-1, 12, 24, 48, 60, 72],
                                labels=["0-12", "13-24", "25-48", "49-60", "61-72"]).astype(str)
    out["Recommendations"] = out.apply(lambda r: recommendations_as_text(r), axis=1)
    return out


def build_kpi_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Business KPI table (one row per KPI)."""
    high = scored[scored["RiskCategory"] == "High"]
    kpis = {
        "Total Customers": len(scored),
        "Churned Customers": int(scored["ChurnFlag"].sum()),
        "Churn Rate (%)": round(scored["ChurnFlag"].mean() * 100, 2),
        "High-Risk Customers": len(high),
        "Medium-Risk Customers": int((scored["RiskCategory"] == "Medium").sum()),
        "Low-Risk Customers": int((scored["RiskCategory"] == "Low").sum()),
        "Average Monthly Charges ($)": round(scored["MonthlyCharges"].mean(), 2),
        "Average Tenure (months)": round(scored["tenure"].mean(), 1),
        "Monthly Revenue of High-Risk Customers ($)": round(high["MonthlyCharges"].sum(), 2),
    }
    return pd.DataFrame({"KPI": list(kpis), "Value": list(kpis.values())})


def build_segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Churn rate per category for key columns, in one long table (easy for Power BI)."""
    rows = []
    for col in ["Contract", "PaymentMethod", "InternetService", "TechSupport",
                "gender", "TenureGroup", "SeniorCitizen"]:
        grouped = scored.groupby(col)["ChurnFlag"].agg(["count", "sum", "mean"]).reset_index()
        for _, r in grouped.iterrows():
            rows.append({"Dimension": col, "Category": str(r[col]), "Customers": int(r["count"]),
                         "ChurnedCustomers": int(r["sum"]),
                         "ChurnRatePercent": round(r["mean"] * 100, 2)})
    return pd.DataFrame(rows)


def export_for_powerbi(low: float = LOW_THRESHOLD, high: float = HIGH_THRESHOLD) -> pd.DataFrame:
    """Create all CSV files for Power BI in the powerbi/ folder."""
    POWERBI_DIR.mkdir(exist_ok=True)
    scored = score_all_customers(load_clean_data(), load_model(), low, high)

    scored.to_csv(POWERBI_DIR / "customer_predictions.csv", index=False)
    build_kpi_summary(scored).to_csv(POWERBI_DIR / "kpi_summary.csv", index=False)
    build_segment_summary(scored).to_csv(POWERBI_DIR / "churn_by_segment.csv", index=False)
    (scored.groupby("RiskCategory").agg(Customers=("customerID", "count"),
                                        AvgChurnProbability=("ChurnProbability", "mean"),
                                        MonthlyRevenue=("MonthlyCharges", "sum"))
     .reindex(RISK_ORDER).round(3).reset_index()
     .to_csv(POWERBI_DIR / "risk_summary.csv", index=False))
    print(f"Power BI files written to {POWERBI_DIR}:")
    for f in sorted(POWERBI_DIR.glob("*.csv")):
        print("  -", f.name)
    return scored


if __name__ == "__main__":
    scored = export_for_powerbi()
    print("\nRisk category counts (thresholds: low<%.2f, high>=%.2f):" % (LOW_THRESHOLD, HIGH_THRESHOLD))
    print(scored["RiskCategory"].value_counts().reindex(RISK_ORDER))
    print("\nActual churn rate inside each risk category (%):")
    print((scored.groupby("RiskCategory")["ChurnFlag"].mean().reindex(RISK_ORDER) * 100).round(1))
    print("\nTop 10 highest-risk customers:")
    print(scored.sort_values("ChurnProbability", ascending=False)
          [["customerID", "ChurnProbability", "RiskCategory"]].head(10).to_string(index=False))
