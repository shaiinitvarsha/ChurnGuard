# Power BI Dashboard Guide (ChurnGuard)

> **Note:** this repository contains the **CSV data files** for Power BI and this guide.
> It does **not** contain a `.pbix` file – you build the report yourself by following the steps below
> (Power BI Desktop is free, Windows only).

## 1. Generate the CSV files
```bash
python src/prediction.py
```
| File | One row per | Use it for |
|---|---|---|
| `customer_predictions.csv` | customer | main table: all customer fields + `ChurnProbability`, `RiskCategory`, `TenureGroup`, `Recommendations` |
| `kpi_summary.csv` | KPI | quick KPI numbers (Total customers, churn rate, high-risk count, revenue at risk ...) |
| `churn_by_segment.csv` | segment (Dimension + Category) | pre-computed churn rate by contract, payment method, internet service, tech support, gender, tenure group |
| `risk_summary.csv` | risk category | customers, average probability and monthly revenue per risk category |

## 2. Import the data
1. Open **Power BI Desktop → Home → Get data → Text/CSV**.
2. Load the four files above (click **Load** for each).
3. In **Model view** you do not need relationships – the visuals below use one table at a time.
4. Check data types: `ChurnProbability`, `MonthlyCharges`, `TotalCharges` = Decimal number; `tenure` = Whole number.

## 3. Create DAX measures
*Modeling → New measure*, then paste one at a time (table name = `customer_predictions`):
```DAX
Total Customers   = COUNTROWS(customer_predictions)
Churned Customers = CALCULATE(COUNTROWS(customer_predictions), customer_predictions[Churn] = "Yes")
Churn Rate        = DIVIDE([Churned Customers], [Total Customers])
High Risk Customers = CALCULATE(COUNTROWS(customer_predictions), customer_predictions[RiskCategory] = "High")
Avg Churn Probability = AVERAGE(customer_predictions[ChurnProbability])
Revenue At Risk   = CALCULATE(SUM(customer_predictions[MonthlyCharges]), customer_predictions[RiskCategory] = "High")
```
Format `Churn Rate` as **Percentage** and `Revenue At Risk` as **Currency**.

**Sort risk categories logically (Low → Medium → High):**
*Table tools → New column*
```DAX
RiskOrder = SWITCH(customer_predictions[RiskCategory], "Low", 1, "Medium", 2, "High", 3)
```
Select the `RiskCategory` column → *Column tools → Sort by column → RiskOrder*.

## 4. Build the report page

| # | Visual | Fields |
|---|---|---|
| 1 | **KPI cards** (4 × *Card*) | `Total Customers`, `Churn Rate`, `High Risk Customers`, `Revenue At Risk` |
| 2 | **Pie / Donut chart** – churn split | Legend: `Churn`; Values: `Total Customers` |
| 3 | **Pie chart** – risk mix | Legend: `RiskCategory`; Values: `Total Customers` |
| 4 | **Clustered bar** – churn rate by contract | Y axis: `Contract`; X axis: `Churn Rate` |
| 5 | **Clustered column** – churn rate by tenure group | X axis: `TenureGroup`; Y axis: `Churn Rate` |
| 6 | **Bar chart** – churn rate by payment method | Y axis: `PaymentMethod`; X axis: `Churn Rate` |
| 7 | **Bar chart** – churn rate by internet service / tech support | same pattern |
| 8 | **Table** – top at-risk customers | `customerID`, `ChurnProbability`, `RiskCategory`, `Contract`, `MonthlyCharges`, `Recommendations`; sort by `ChurnProbability` descending (Top N filter = 25) |
| 9 | **Slicers** (4) | `Contract`, `InternetService`, `RiskCategory`, `TenureGroup` (use *Dropdown* or *Tile* style) |

Tips
* *Format → Conditional formatting → Background colour* on `ChurnProbability` (green → red) makes the table readable.
* Use *Edit interactions* so slicers filter every visual.
* Add a text box title: "ChurnGuard – Retention Analytics" and keep a consistent colour palette (blue = stayed, red = churned).
* Optional second page: use `churn_by_segment.csv` (filter `Dimension`) for a ready-made segment comparison, and `risk_summary.csv` for a revenue-by-risk chart.
* Save as `powerbi/ChurnGuard.pbix` – commit it to Git only if you want others to download it.

## 5. Refreshing
Re-run `python src/prediction.py`, then in Power BI click **Home → Refresh**.
