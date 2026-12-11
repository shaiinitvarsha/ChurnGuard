"""
ChurnGuard - Streamlit Dashboard
================================
Run from the project root with:
    streamlit run dashboard/app.py

Before the first run, create the data/model files (see README):
    python src/data_cleaning.py
    python src/train_model.py
    python src/prediction.py

Streamlit re-runs this whole script from top to bottom every time you click
a widget. @st.cache_data / @st.cache_resource stop it from reloading big
files each time.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Make the src/ folder importable (dashboard/ is a sibling of src/)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prediction import (HIGH_THRESHOLD, LOW_THRESHOLD, RISK_ORDER,  # noqa: E402
                        categorize_risk, load_model, predict_customer)
from recommendations import (HIGH_MONTHLY_CHARGES, LOW_TENURE_MONTHS,  # noqa: E402
                             get_recommendations)

PREDICTIONS_CSV = ROOT / "powerbi" / "customer_predictions.csv"
METADATA_JSON = ROOT / "models" / "model_metadata.json"
FIGURES = ROOT / "reports" / "figures"
RISK_COLORS = {"Low": "#2E9E5B", "Medium": "#F0A202", "High": "#D64545"}

st.set_page_config(page_title="ChurnGuard", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem;}
[data-testid="stMetric"] {background:#F5F7FA; border:1px solid #E3E8EF; padding:14px 16px; border-radius:10px;}
.risk-badge {display:inline-block; padding:6px 18px; border-radius:20px; color:white; font-weight:700; font-size:1.1rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loaders
@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_CSV)


@st.cache_resource
def get_model():
    try:
        return load_model()
    except Exception:
        # The saved model was built with a different scikit-learn version,
        # so rebuild it with the version installed on this server.
        from train_model import train_and_compare
        with st.spinner("Preparing model for this server (about 30 seconds)..."):
            train_and_compare()
        return load_model()


if not PREDICTIONS_CSV.exists() or not (ROOT / "models" / "best_model.joblib").exists():
    st.title("🛡️ ChurnGuard")
    st.error("Model or prediction files not found. Run these commands first, then refresh:")
    st.code("python src/data_cleaning.py\npython src/train_model.py\npython src/prediction.py")
    st.stop()

data = load_predictions()
model = get_model()
metadata = json.load(open(METADATA_JSON))

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ ChurnGuard")
st.sidebar.caption("Customer Churn Prediction & Retention Analytics")
st.sidebar.subheader("Risk thresholds")
low_thr = st.sidebar.slider("Low → Medium above", 0.05, 0.60, float(LOW_THRESHOLD), 0.05)
high_thr = st.sidebar.slider("Medium → High above", 0.20, 0.95, float(HIGH_THRESHOLD), 0.05)
if high_thr <= low_thr:
    st.sidebar.warning("High threshold must be larger than the low threshold.")
    high_thr = min(low_thr + 0.05, 0.99)
st.sidebar.caption("Customers below the first value are Low risk, above the second are High risk.")

# Re-compute risk categories from the saved probabilities with the chosen thresholds
data["RiskCategory"] = data["ChurnProbability"].apply(categorize_risk, args=(low_thr, high_thr))

st.title("🛡️ ChurnGuard – Customer Churn Prediction & Retention Analytics")
tab_overview, tab_visuals, tab_explore, tab_predict, tab_model = st.tabs(
    ["📊 Executive Overview", "📈 Churn Visualisations", "🔎 Customer Explorer",
     "🧮 Predict a Customer", "🤖 Model Performance"])

# ============================================================ 1. OVERVIEW
with tab_overview:
    total = len(data)
    churn_rate = (data["Churn"] == "Yes").mean() * 100
    high_risk = data[data["RiskCategory"] == "High"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total:,}")
    c2.metric("Churn rate", f"{churn_rate:.1f}%")
    c3.metric("High-risk customers", f"{len(high_risk):,}")
    c4.metric("Monthly revenue of high-risk", f"${high_risk['MonthlyCharges'].sum():,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Customers by risk category")
        counts = data["RiskCategory"].value_counts().reindex(RISK_ORDER)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(counts.index, counts.values, color=[RISK_COLORS[r] for r in counts.index])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 20, f"{v:,}", ha="center")
        ax.set_ylabel("Customers")
        st.pyplot(fig)
    with right:
        st.subheader("Actual churn rate inside each risk group")
        actual = (data.groupby("RiskCategory")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
                  .reindex(RISK_ORDER))
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(actual.index, actual.values, color=[RISK_COLORS[r] for r in actual.index])
        for i, v in enumerate(actual.values):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center")
        ax.set_ylabel("Churn rate (%)")
        st.pyplot(fig)
    st.caption("Probabilities are out-of-fold: each customer was scored by a model that did not "
               "train on that customer. A good model shows a clearly rising churn rate from Low to High.")

    st.subheader("Top 10 highest-risk customers")
    top = data.sort_values("ChurnProbability", ascending=False).head(10)
    st.dataframe(top[["customerID", "ChurnProbability", "RiskCategory", "Contract",
                      "tenure", "MonthlyCharges"]], hide_index=True, width="stretch")

# ======================================================== 2. VISUALISATIONS
with tab_visuals:
    st.subheader("Churn rate by customer segment")
    options = {"Contract": "Contract", "Payment method": "PaymentMethod",
               "Internet service": "InternetService", "Technical support": "TechSupport",
               "Online security": "OnlineSecurity", "Gender": "gender",
               "Tenure group (months)": "TenureGroup", "Senior citizen (1 = yes)": "SeniorCitizen"}
    label = st.selectbox("Break down churn by:", list(options))
    col = options[label]
    rates = (data.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
             .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.barplot(x=rates.index.astype(str), y=rates.values, color="#E8625C", ax=ax)
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center")
    ax.axhline(churn_rate, ls="--", color="grey")
    ax.text(len(rates) - 0.5, churn_rate + 0.8, f"overall {churn_rate:.1f}%", ha="right", color="grey")
    ax.set(xlabel=label, ylabel="Churn rate (%)")
    st.pyplot(fig)

    a, b = st.columns(2)
    with a:
        st.subheader("Tenure by churn")
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        sns.histplot(data=data, x="tenure", hue="Churn", multiple="stack", bins=24,
                     palette={"No": "#4C9BE8", "Yes": "#E8625C"}, ax=ax)
        st.pyplot(fig)
    with b:
        st.subheader("Monthly charges by churn")
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        sns.kdeplot(data=data, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False,
                    palette={"No": "#4C9BE8", "Yes": "#E8625C"}, ax=ax)
        st.pyplot(fig)
    st.info("These charts show **associations**, not proof that a factor *causes* churn.")

# ============================================================== 3. EXPLORER
with tab_explore:
    st.subheader("Search and filter customers")
    search = st.text_input("Search by customer ID (e.g. 7590-VHVEG)").strip()
    f1, f2, f3 = st.columns(3)
    risk_sel = f1.multiselect("Risk category", RISK_ORDER, default=RISK_ORDER)
    contract_sel = f2.multiselect("Contract", sorted(data["Contract"].unique()),
                                  default=sorted(data["Contract"].unique()))
    internet_sel = f3.multiselect("Internet service", sorted(data["InternetService"].unique()),
                                  default=sorted(data["InternetService"].unique()))
    tenure_range = st.slider("Tenure (months)", 0, 72, (0, 72))

    view = data[data["RiskCategory"].isin(risk_sel) & data["Contract"].isin(contract_sel)
                & data["InternetService"].isin(internet_sel)
                & data["tenure"].between(*tenure_range)]
    if search:
        view = view[view["customerID"].str.contains(search, case=False, regex=False)]

    st.write(f"**{len(view):,}** customers match")
    show_cols = ["customerID", "ChurnProbability", "RiskCategory", "Contract", "InternetService",
                 "tenure", "MonthlyCharges", "Churn"]
    st.dataframe(view.sort_values("ChurnProbability", ascending=False)[show_cols],
                 hide_index=True, width="stretch",
                 column_config={"ChurnProbability": st.column_config.ProgressColumn(
                     "Churn probability", min_value=0.0, max_value=1.0, format="%.2f")})
    st.download_button("⬇️ Download filtered list (CSV)", view.to_csv(index=False).encode(),
                       "filtered_customers.csv", "text/csv")

    if 0 < len(view) <= 200:
        chosen = st.selectbox("Show recommendations for a customer:", view["customerID"])
        row = view[view["customerID"] == chosen].iloc[0]
        st.markdown(f"**{chosen}** – churn probability **{row['ChurnProbability']:.2f}**, "
                    f"risk **{row['RiskCategory']}**")
        for tip in get_recommendations(row):
            st.write("• " + tip)
    else:
        st.caption("Narrow the list to 200 customers or fewer to see per-customer recommendations.")

# ============================================================== 4. PREDICT
with tab_predict:
    st.subheader("Predict churn for an individual customer")
    st.caption("Enter the customer's details and click **Predict**. The trained model runs live.")

    def opts(column):  # dropdown choices come from the real data
        return sorted(data[column].unique())

    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", opts("gender"))
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", opts("Partner"))
        dependents = st.selectbox("Dependents", opts("Dependents"))
        tenure = st.slider("Tenure (months)", 0, 72, 6)
        phone = st.selectbox("Phone service", opts("PhoneService"))
        lines = st.selectbox("Multiple lines", opts("MultipleLines"))
    with c2:
        internet = st.selectbox("Internet service", opts("InternetService"), index=1)
        security = st.selectbox("Online security", opts("OnlineSecurity"))
        backup = st.selectbox("Online backup", opts("OnlineBackup"))
        protection = st.selectbox("Device protection", opts("DeviceProtection"))
        support = st.selectbox("Tech support", opts("TechSupport"))
        tv = st.selectbox("Streaming TV", opts("StreamingTV"))
        movies = st.selectbox("Streaming movies", opts("StreamingMovies"))
    with c3:
        contract = st.selectbox("Contract", opts("Contract"))
        paperless = st.selectbox("Paperless billing", opts("PaperlessBilling"))
        payment = st.selectbox("Payment method", opts("PaymentMethod"))
        monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 85.0, 0.5)
        estimate = st.checkbox("Estimate total charges as tenure × monthly", value=True)
        total_input = st.number_input("Total charges ($)", 0.0, 10000.0,
                                      float(round(tenure * monthly, 2)), 1.0, disabled=estimate)
        total = tenure * monthly if estimate else total_input

    if st.button("🔮 Predict", type="primary"):
        customer = {"gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
                    "Partner": partner, "Dependents": dependents, "tenure": tenure,
                    "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
                    "OnlineSecurity": security, "OnlineBackup": backup,
                    "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
                    "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
                    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}
        result = predict_customer(model, customer, low_thr, high_thr)
        r1, r2 = st.columns([1, 2])
        r1.metric("Churn probability", f"{result['probability'] * 100:.1f}%")
        r1.markdown(f"<span class='risk-badge' style='background:{RISK_COLORS[result['risk']]}'>"
                    f"{result['risk']} risk</span>", unsafe_allow_html=True)
        r2.progress(result["probability"])
        r2.markdown("**Retention recommendations**")
        for tip in get_recommendations(customer):
            r2.write("• " + tip)

# ============================================================ 5. MODEL INFO
with tab_model:
    st.subheader("Model performance (20% held-out test set)")
    st.write(f"**Selected model:** {metadata['best_model']} "
             f"(chosen by {metadata['selection_metric']}, not accuracy alone). "
             f"Trained on {metadata['n_train']:,} customers, tested on {metadata['n_test']:,}.")
    table = pd.DataFrame({m: {k: v for k, v in vals.items() if k != "confusion_matrix"}
                          for m, vals in metadata["metrics"].items()}).T
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#CDEBD5"),
                 width="stretch")
    st.caption("Precision: of customers flagged as churners, how many really churned. "
               "Recall: of real churners, how many were caught. F1: balance of both.")
    if (FIGURES / "11_confusion_matrices.png").exists():
        st.image(str(FIGURES / "11_confusion_matrices.png"))
    if (FIGURES / "12_feature_importance.png").exists():
        st.image(str(FIGURES / "12_feature_importance.png"), width=650)
    st.warning("Feature importance shows which inputs the Random Forest used most. It does **not** "
               "prove that a feature causes churn. Results come from one dataset and one train/test split.")
    st.caption(f"Recommendation rules: monthly charges ≥ ${HIGH_MONTHLY_CHARGES:.0f}, "
               f"tenure < {LOW_TENURE_MONTHS} months, month-to-month contract, no tech support.")
