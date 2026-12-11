"""
eda.py
======
STAGE 4: Exploratory Data Analysis (EDA) with Matplotlib and Seaborn.

Creates the 10 requested charts, saves them to reports/figures/ and writes
the business insight for each chart to reports/eda_insights.md.

IMPORTANT: every insight sentence is built from the real numbers in the data
at run time - nothing is typed in by hand - so the text always matches the data.

How to run
----------
    python src/eda.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files only (no pop-up window) - works on any machine
import matplotlib.pyplot as plt  # Matplotlib: base plotting library
import seaborn as sns            # Seaborn: prettier statistical charts on top of Matplotlib

from data_cleaning import load_clean_data, PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
INSIGHTS_PATH = PROJECT_ROOT / "reports" / "eda_insights.md"
PALETTE = {"No": "#4C9BE8", "Yes": "#E8625C"}  # blue = stayed, red = churned

sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------- helpers
def churn_rate_by(df, column) -> "pd.Series":
    """Churn rate (%) for every category of `column`, e.g. per Contract type."""
    return (df.groupby(column)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
            .sort_values(ascending=False))


def _save(fig, name: str) -> None:
    """Save a figure into reports/figures and close it to free memory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def _rate_bar(df, column, title, filename, rotate=0):
    """Reusable chart: churn rate (%) for each category of one column."""
    rates = churn_rate_by(df, column)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=rates.index, y=rates.values, color="#E8625C", ax=ax)
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set(title=title, xlabel=column, ylabel="Churn rate (%)")
    plt.setp(ax.get_xticklabels(), rotation=rotate, ha="right" if rotate else "center")
    _save(fig, filename)
    return rates


# ----------------------------------------------------------------- charts
def plot_churn_distribution(df):
    counts = df["Churn"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.countplot(data=df, x="Churn", hue="Churn", palette=PALETTE, legend=False,
                  order=["No", "Yes"], ax=ax)
    for i, label in enumerate(["No", "Yes"]):
        ax.text(i, counts[label] + 40, str(counts[label]), ha="center")
    ax.set(title="1. Churn Distribution (customer count)", ylabel="Customers")
    _save(fig, "01_churn_distribution.png")
    return (f"{counts['Yes']:,} of {len(df):,} customers churned and {counts['No']:,} stayed. "
            f"The classes are imbalanced (about 1 churner for every "
            f"{counts['No'] / counts['Yes']:.1f} loyal customers), so accuracy alone can mislead - "
            f"recall and F1 matter when we build models.")


def plot_churn_percentage(df):
    pct = df["Churn"].value_counts(normalize=True) * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie([pct["No"], pct["Yes"]], labels=["Stayed", "Churned"], autopct="%1.1f%%",
           colors=[PALETTE["No"], PALETTE["Yes"]], startangle=90,
           wedgeprops={"edgecolor": "white"})
    ax.set_title("2. Churn Percentage")
    _save(fig, "02_churn_percentage.png")
    return (f"The overall churn rate is {pct['Yes']:.1f}%. This is the baseline KPI the "
            f"business wants to reduce.")


def plot_churn_by_gender(df):
    rates = _rate_bar(df, "gender", "3. Churn Rate by Gender", "03_churn_by_gender.png")
    gap = rates.max() - rates.min()
    return (f"Churn is {rates.iloc[0]:.1f}% for {rates.index[0]} and {rates.iloc[-1]:.1f}% for "
            f"{rates.index[-1]} - a gap of only {gap:.1f} points. Gender is not a useful "
            f"retention lever; behaviour and plan features matter more.")


def plot_churn_by_contract(df):
    rates = _rate_bar(df, "Contract", "4. Churn Rate by Contract Type", "04_churn_by_contract.png")
    return (f"{rates.index[0]} customers churn at {rates.iloc[0]:.1f}% versus "
            f"{rates.iloc[-1]:.1f}% for {rates.index[-1]} customers. Longer contracts are strongly "
            f"associated with staying - supporting the idea of offering annual plans.")


def plot_churn_by_tenure(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=24, palette=PALETTE,
                 multiple="stack", ax=axes[0])
    axes[0].set(title="Tenure distribution by churn", xlabel="Tenure (months)")
    # churn rate per tenure band
    bands = _tenure_bands(df)
    rates = (df.assign(band=bands).groupby("band", observed=True)["Churn"]
             .apply(lambda s: (s == "Yes").mean() * 100))
    sns.barplot(x=rates.index.astype(str), y=rates.values, color="#E8625C", ax=axes[1])
    for i, v in enumerate(rates.values):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set(title="Churn rate by tenure band", xlabel="Tenure band", ylabel="Churn rate (%)")
    fig.suptitle("5. Churn by Tenure")
    _save(fig, "05_churn_by_tenure.png")
    return (f"Churn is highest among new customers: {rates.iloc[0]:.1f}% in the first year "
            f"(0-12 months) falling to {rates.iloc[-1]:.1f}% for customers with 5+ years. "
            f"The first months are the most critical retention window - hence the onboarding rule.")


def _tenure_bands(df):
    import pandas as pd
    return pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 60, 72],
                  labels=["0-12", "13-24", "25-48", "49-60", "61-72"])


def plot_churn_by_monthly_charges(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette=PALETTE,
                legend=False, order=["No", "Yes"], ax=axes[0])
    axes[0].set(title="Monthly charges: stayed vs churned")
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", palette=PALETTE, fill=True,
                common_norm=False, ax=axes[1])
    axes[1].set(title="Density of monthly charges")
    fig.suptitle("6. Churn by Monthly Charges")
    _save(fig, "06_churn_by_monthly_charges.png")
    med = df.groupby("Churn")["MonthlyCharges"].median()
    return (f"Median monthly charge is ${med['Yes']:.2f} for churned customers versus "
            f"${med['No']:.2f} for retained customers. Customers paying more are more likely to "
            f"leave, so pricing reviews for high-bill customers are worth testing.")


def plot_churn_by_payment_method(df):
    rates = _rate_bar(df, "PaymentMethod", "7. Churn Rate by Payment Method",
                      "07_churn_by_payment_method.png", rotate=20)
    return (f"'{rates.index[0]}' has the highest churn ({rates.iloc[0]:.1f}%) while "
            f"'{rates.index[-1]}' has the lowest ({rates.iloc[-1]:.1f}%). Automatic payments are "
            f"associated with lower churn; encouraging auto-pay could be explored "
            f"(this is an association, not proof of cause).")


def plot_churn_by_internet_service(df):
    rates = _rate_bar(df, "InternetService", "8. Churn Rate by Internet Service",
                      "08_churn_by_internet_service.png")
    return (f"InternetService = '{rates.index[0]}' has the highest churn ({rates.iloc[0]:.1f}%), "
            f"InternetService = '{rates.index[-1]}' the lowest ({rates.iloc[-1]:.1f}%). The business should "
            f"investigate price, speed or reliability issues for the highest-churn service.")


def plot_churn_by_tech_support(df):
    rates = _rate_bar(df, "TechSupport", "9. Churn Rate by Technical Support",
                      "09_churn_by_tech_support.png")
    return (f"Customers with TechSupport = '{rates.index[0]}' churn at {rates.iloc[0]:.1f}% versus "
            f"{rates.loc['Yes']:.1f}% for those who have it. Support services are associated with "
            f"better retention, supporting the support-package recommendation.")


def plot_correlation(df):
    num = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]].copy()
    num["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("10. Numerical Feature Correlation")
    _save(fig, "10_correlation_heatmap.png")
    c = corr["ChurnFlag"].drop("ChurnFlag")
    return (f"Correlation with churn: tenure {c['tenure']:+.2f}, MonthlyCharges "
            f"{c['MonthlyCharges']:+.2f}, TotalCharges {c['TotalCharges']:+.2f}. Tenure and "
            f"TotalCharges are strongly related to each other ({corr.loc['tenure','TotalCharges']:.2f}) "
            f"because total spend grows with time. Correlation shows association only, not cause.")


# ----------------------------------------------------------------- runner
def run_eda() -> dict:
    """Create all charts and write the insights file. Returns {chart title: insight}."""
    df = load_clean_data()
    steps = [
        ("1. Churn distribution", plot_churn_distribution),
        ("2. Churn percentage", plot_churn_percentage),
        ("3. Churn by gender", plot_churn_by_gender),
        ("4. Churn by contract", plot_churn_by_contract),
        ("5. Churn by tenure", plot_churn_by_tenure),
        ("6. Churn by monthly charges", plot_churn_by_monthly_charges),
        ("7. Churn by payment method", plot_churn_by_payment_method),
        ("8. Churn by internet service", plot_churn_by_internet_service),
        ("9. Churn by technical support", plot_churn_by_tech_support),
        ("10. Numerical feature correlation", plot_correlation),
    ]
    insights = {title: fn(df) for title, fn in steps}

    INSIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INSIGHTS_PATH, "w", encoding="utf-8") as f:
        f.write("# EDA Business Insights (auto-generated from the data)\n\n")
        for title, text in insights.items():
            f.write(f"**{title}** - {text}\n\n")
    for title, text in insights.items():
        print(f"{title}: {text}\n")
    print(f"Charts saved in {FIGURES_DIR}\nInsights saved in {INSIGHTS_PATH}")
    return insights


if __name__ == "__main__":
    run_eda()
