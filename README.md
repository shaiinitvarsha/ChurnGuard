# 🛡️ ChurnGuard – Customer Churn Prediction and Retention Analytics System

An end-to-end, beginner-friendly Data Science project: analyse telecom customer data, find **why customers leave**, **predict who may leave next** with machine learning, and give **simple retention recommendations** – delivered through a Streamlit dashboard and Power BI-ready data.

---

## 1. Project introduction
ChurnGuard takes the public IBM Telco Customer Churn dataset (7,043 customers, 21 columns) through the complete data-science workflow: cleaning → exploratory analysis → preprocessing pipeline → three ML models → risk scoring → rule-based recommendations → interactive dashboard → Power BI export.

## 2. Business problem
**Customer churn** means a customer cancels the service. Winning a new customer usually costs more than keeping an existing one, so telecom companies want to identify at-risk customers *before* they leave and offer them the right incentive.

**Question:** *Which customers are likely to churn, which factors are associated with it, and what can we do about it?*

## 3. Objectives
1. Understand and clean the data.
2. Discover churn patterns with EDA (10 charts, each with a business insight).
3. Train and compare Logistic Regression, Decision Tree and Random Forest.
4. Select the best model using **F1-score / recall – not accuracy alone**.
5. Score every customer (churn probability → Low / Medium / High risk, configurable thresholds).
6. Create rule-based retention recommendations.
7. Build a Streamlit dashboard and Power BI-ready CSV files.

**Target variable:** `Churn` (Yes/No → 1/0).

## 4. Tools and technologies
| Tool | Used for |
|---|---|
| Python 3.10+ | programming language |
| Pandas, NumPy | data loading, cleaning, tables |
| Matplotlib, Seaborn | charts |
| Scikit-learn | preprocessing pipeline, models, metrics |
| Joblib | saving/loading the trained model |
| Streamlit | interactive dashboard |
| Power BI | business dashboard (CSV files + guide provided) |

*Tested with Python 3.12, pandas 3.0, scikit-learn 1.9, Streamlit 1.68.*

## 5. Dataset information
* **Name:** Telco Customer Churn (IBM sample data) – <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
* **Size:** 7,043 customers × 21 columns. **Churn rate: 26.5%** (1,869 churned).
* **Not modified or fabricated** – the project reads the original CSV; only cleaning steps in `src/data_cleaning.py` are applied.

### How to download the dataset
**Option A – Kaggle website (manual):** sign in → open the link above → *Download* → unzip → rename the file `WA_Fn-UseC_-Telco-Customer-Churn.csv` to **`Telco-Customer-Churn.csv`** → place it in `dataset/`.

**Option B – Kaggle CLI:**
```bash
pip install kaggle        # needs your Kaggle API token in ~/.kaggle/kaggle.json
kaggle datasets download -d blastchar/telco-customer-churn -p dataset --unzip
mv dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv dataset/Telco-Customer-Churn.csv
```
**Option C – IBM's public GitHub copy (no login):**
```bash
curl -L -o dataset/Telco-Customer-Churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```
(Option C is the copy used to produce the results below.)

### Important columns
`customerID` (identifier – excluded from modelling) · `gender`, `SeniorCitizen`, `Partner`, `Dependents` (demographics) · `tenure` (months with company) · `PhoneService`, `MultipleLines`, `InternetService` · add-ons: `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` · `Contract`, `PaperlessBilling`, `PaymentMethod` · `MonthlyCharges`, `TotalCharges` · **`Churn`** (target).

**Numerical:** tenure, MonthlyCharges, TotalCharges (+ SeniorCitizen as 0/1). **Categorical:** the 15 remaining text columns.

## 6. Project workflow
```
Raw CSV ──► Cleaning ──► EDA ──► Preprocessing Pipeline ──► 3 Models ──► Best model (Joblib)
(dataset/)  data_cleaning  eda      (scale + one-hot)        train_model       │
                                                                               ▼
                          Power BI CSVs ◄── Risk scoring + Recommendations ◄───┘
                          Streamlit app ◄──  prediction.py   recommendations.py
```
1. **Cleaning** – `TotalCharges` is text because 11 rows are blank. All 11 have `tenure = 0` (new customers, not billed yet) → set to 0. No other missing values, no duplicate rows or IDs.
2. **EDA** – 10 charts + auto-generated insights (`reports/eda_insights.md`).
3. **Feature engineering** – `Churn` → 1/0, `customerID` dropped, `OneHotEncoder` for categories, `StandardScaler` for numbers, 80/20 stratified split. Everything is inside one Scikit-learn **Pipeline**, so the scaler/encoder learn only from training data (**no data leakage**).
4. **Modelling** – three models, compared on the 20 % held-out test set.
5. **Risk scoring** – churn probabilities → Low / Medium / High (thresholds in `src/prediction.py`, adjustable by sliders in the dashboard).
6. **Recommendations** – transparent if-rules.
7. **Dashboard + Power BI export.**

## 7. Project structure
```
ChurnGuard/
├── dataset/
│   ├── Telco-Customer-Churn.csv         # original data
│   └── telco_churn_cleaned.csv          # created by data_cleaning.py
├── notebooks/exploratory_analysis.ipynb # full walkthrough with outputs
├── src/
│   ├── data_cleaning.py                 # load, inspect, clean, split features/target
│   ├── eda.py                           # 10 charts + business insights
│   ├── train_model.py                   # pipeline, 3 models, metrics, feature importance, save model
│   ├── prediction.py                    # probabilities, risk categories, Power BI exports
│   └── recommendations.py               # rule-based retention advice
├── models/                              # best_model.joblib, random_forest.joblib, model_metadata.json
├── dashboard/app.py                     # Streamlit app
├── powerbi/                             # CSV files + POWERBI_GUIDE.md
├── reports/                             # figures/, model_comparison.csv, feature_importance.csv, eda_insights.md
├── requirements.txt
└── README.md
```

## 8. Installation
```bash
git clone https://github.com/<your-username>/ChurnGuard.git
cd ChurnGuard
python -m venv venv
venv\Scripts\activate          # Windows      (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Then make sure the dataset is in `dataset/` (see section 5).

## 9. How to execute the project
Run everything from the **project root folder**, in this order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/data_cleaning.py` | prints head/tail/shape/info/describe + quality checks, writes cleaned CSV |
| 2 | `python src/eda.py` | saves 10 charts to `reports/figures/` and insights to `reports/eda_insights.md` |
| 3 | `python src/train_model.py` | trains & compares 3 models, saves best model, confusion matrices, feature importance |
| 4 | `python src/prediction.py` | scores all customers, writes Power BI CSVs to `powerbi/` |
| 5 | `streamlit run dashboard/app.py` | opens the dashboard in your browser |
| – | `jupyter notebook notebooks/exploratory_analysis.ipynb` | the same workflow, step by step |

Power BI: follow [`powerbi/POWERBI_GUIDE.md`](powerbi/POWERBI_GUIDE.md).

## 10. Dashboard features
* **Executive Overview:** total customers, churn rate, high-risk count, monthly revenue of high-risk customers, risk charts, top-10 risky customers.
* **Churn Visualisations:** churn rate by any segment (dropdown), tenure and monthly-charges charts.
* **Customer Explorer:** search by customer ID, filters (risk, contract, internet service, tenure), CSV download, per-customer recommendations.
* **Predict a Customer:** form for all 19 inputs → churn probability, risk category, recommendations.
* **Model Performance:** metric table, confusion matrices, feature-importance chart.
* **Sidebar:** sliders to change the Low/Medium/High thresholds live.

## 11. Model comparison (20 % test set, 1,409 customers)
Results produced by `python src/train_model.py` (random_state = 42):

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 |
| Decision Tree (max_depth 5) | 0.754 | 0.526 | 0.757 | 0.621 |
| **Random Forest** | 0.754 | 0.524 | **0.794** | **0.631** |

Confusion-matrix counts (TN / FP / FN / TP): Logistic Regression 747 / 288 / 81 / 293 · Decision Tree 780 / 255 / 91 / 283 · Random Forest 765 / 270 / 77 / 297.

**Why Random Forest was selected:** highest F1 and highest recall – it catches the most real churners (297 of 374). Accuracy is nearly identical across models, which is exactly why accuracy alone is a poor guide on imbalanced data. The F1 gap between models is small (0.61–0.63); on a different split the ranking could change.

### Algorithms in simple words
* **Logistic Regression** – adds up weighted evidence (tenure, contract, charges…) into a score, then converts it into a probability between 0 and 1.
* **Decision Tree** – a flowchart of yes/no questions ("Month-to-month contract? tenure < 12?") ending in a prediction. Easy to read, can memorise noise if too deep (we limit depth to 5).
* **Random Forest** – 200 different trees vote together; averaging many trees is usually more stable than one tree.

`class_weight="balanced"` is used so that missing a churner is penalised more, because only 26.5 % of customers churn.

## 12. Feature importance and key findings
Top Random Forest features: `Contract_Month-to-month` (0.157), `tenure` (0.116), `TotalCharges` (0.084), `Contract_Two year` (0.079), `OnlineSecurity_No` (0.073), `TechSupport_No` (0.065), `InternetService_Fiber optic` (0.060), `MonthlyCharges`, `PaymentMethod_Electronic check`.

EDA findings (all computed from the data):
* Month-to-month contracts churn at **42.7 %** vs **2.8 %** for two-year contracts.
* Customers in their first 12 months churn at **47.4 %**; those with 61–72 months at **6.6 %**.
* No tech support: **41.6 %** churn vs **15.2 %** with it.
* Fiber optic: **41.9 %**; electronic-check payers: **45.3 %**.
* Gender makes almost no difference (26.9 % vs 26.2 %).
* Churned customers pay more per month (median $79.65 vs $64.43).

> ⚠️ **These are associations, not causes.** Feature importance and correlation show what the model/data link to churn; they do not prove that changing a factor will stop customers leaving. Only a controlled test (e.g. A/B test of an offer) can show cause.

## 13. Risk categories (default thresholds: Low < 0.30 ≤ Medium < 0.60 ≤ High)
Using out-of-fold probabilities (each customer scored by a model that never saw them): Low 2,972 · Medium 1,872 · High 2,199 customers. The **actual** churn rate rises from **5.1 %** (Low) to **23.6 %** (Medium) to **58.1 %** (High), which shows the ranking is meaningful. Because of `class_weight="balanced"`, probabilities are pushed upwards, so many customers land in "High" – raise the High threshold in the sidebar/`prediction.py` for a smaller, more selective list.

## 14. Retention recommendation rules (`src/recommendations.py`)
| Condition | Suggestion |
|---|---|
| MonthlyCharges ≥ $80 | review suitable pricing plans |
| Contract = Month-to-month | offer annual subscription discounts |
| TechSupport = No | offer technical support package |
| tenure < 12 months | onboarding engagement programme |

## 15. Limitations
* One dataset, one train/test split; results will vary slightly with other splits and library versions.
* Models were not tuned (by design) – performance could improve with tuning. Precision ≈ 0.52 means about half of flagged customers would not actually churn.
* The data is a snapshot – no time dimension, no real customer-service or competitor information.
* Recommendations are generic business rules, not validated by experiments; costs and offer effectiveness are not modelled.
* Importance ≠ causation (see above).

## 16. Future improvements
Cross-validation with hyperparameter search, probability calibration, cost-sensitive threshold selection, SHAP explanations, time-based validation, A/B testing of retention offers, deployment to Streamlit Community Cloud, an automated Power BI refresh.

## 17. How to explain this project in an interview (60-second version)
*"I analysed 7,043 telecom customers to predict churn. I cleaned the data – for example 11 blank `TotalCharges` values belonged to brand-new customers, so I set them to zero. EDA showed month-to-month contracts, short tenure and no tech support are linked with much higher churn. I built a Scikit-learn pipeline with scaling and one-hot encoding so no information leaked from the test set, compared Logistic Regression, Decision Tree and Random Forest, and chose Random Forest by F1 and recall because the data is imbalanced and accuracy was nearly identical for all models. Each customer gets a churn probability and a Low/Medium/High risk with configurable thresholds, plus rule-based retention advice, delivered through a Streamlit app and Power BI-ready CSVs. I'm careful to say the results show association, not causation."*

---
*Built as a learning project. Dataset © IBM sample data, used for educational purposes.*
