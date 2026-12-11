# EDA Business Insights (auto-generated from the data)

**1. Churn distribution** - 1,869 of 7,043 customers churned and 5,174 stayed. The classes are imbalanced (about 1 churner for every 2.8 loyal customers), so accuracy alone can mislead - recall and F1 matter when we build models.

**2. Churn percentage** - The overall churn rate is 26.5%. This is the baseline KPI the business wants to reduce.

**3. Churn by gender** - Churn is 26.9% for Female and 26.2% for Male - a gap of only 0.8 points. Gender is not a useful retention lever; behaviour and plan features matter more.

**4. Churn by contract** - Month-to-month customers churn at 42.7% versus 2.8% for Two year customers. Longer contracts are strongly associated with staying - supporting the idea of offering annual plans.

**5. Churn by tenure** - Churn is highest among new customers: 47.4% in the first year (0-12 months) falling to 6.6% for customers with 5+ years. The first months are the most critical retention window - hence the onboarding rule.

**6. Churn by monthly charges** - Median monthly charge is $79.65 for churned customers versus $64.43 for retained customers. Customers paying more are more likely to leave, so pricing reviews for high-bill customers are worth testing.

**7. Churn by payment method** - 'Electronic check' has the highest churn (45.3%) while 'Credit card (automatic)' has the lowest (15.2%). Automatic payments are associated with lower churn; encouraging auto-pay could be explored (this is an association, not proof of cause).

**8. Churn by internet service** - InternetService = 'Fiber optic' has the highest churn (41.9%), InternetService = 'No' the lowest (7.4%). The business should investigate price, speed or reliability issues for the highest-churn service.

**9. Churn by technical support** - Customers with TechSupport = 'No' churn at 41.6% versus 15.2% for those who have it. Support services are associated with better retention, supporting the support-package recommendation.

**10. Numerical feature correlation** - Correlation with churn: tenure -0.35, MonthlyCharges +0.19, TotalCharges -0.20. Tenure and TotalCharges are strongly related to each other (0.83) because total spend grows with time. Correlation shows association only, not cause.

