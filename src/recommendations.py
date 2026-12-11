"""
recommendations.py
==================
STAGE 9: simple RULE-BASED retention recommendations.

These are plain if-statements (not machine learning). Every rule is
transparent, so a business user can read and change it easily.
Thresholds can be changed in the constants below.
"""

HIGH_MONTHLY_CHARGES = 80.0   # dollars/month considered "high"
LOW_TENURE_MONTHS = 12        # customers newer than this are "new"


def get_recommendations(customer: dict,
                        high_charges: float = HIGH_MONTHLY_CHARGES,
                        low_tenure: int = LOW_TENURE_MONTHS) -> list:
    """
    Return a list of recommendation strings for ONE customer.

    `customer` is a dict (or a Pandas row) with the dataset's column names.
    """
    tips = []

    if customer["MonthlyCharges"] >= high_charges:
        tips.append("High monthly charges: review whether a more suitable "
                    "pricing plan or bundle can be offered.")

    if customer["Contract"] == "Month-to-month":
        tips.append("Month-to-month contract: offer a discounted annual "
                    "subscription to increase commitment.")

    # 'No internet service' is a different value, so only an exact 'No' matches.
    if customer["TechSupport"] == "No":
        tips.append("No technical support: offer a technical support package "
                    "(free trial or bundled).")

    if customer["tenure"] < low_tenure:
        tips.append("Low tenure (new customer): start an onboarding "
                    "engagement programme (welcome call, usage tips, check-ins).")

    if not tips:
        tips.append("No specific risk rule triggered: continue regular engagement.")
    return tips


def recommendations_as_text(customer: dict, **kwargs) -> str:
    """Same as get_recommendations but joined into one string (for CSV/tables)."""
    return " | ".join(get_recommendations(customer, **kwargs))
