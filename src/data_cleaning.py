"""
data_cleaning.py
================
STAGE 2 + 3 of ChurnGuard: Data Understanding and Data Cleaning.

What this file does
-------------------
1. Loads the original IBM Telco Customer Churn CSV with Pandas.
2. Shows head(), tail(), shape, columns, info() and describe().
3. Checks missing values, blank strings and duplicate rows.
4. Fixes data types (TotalCharges is text in the raw file!).
5. Saves a cleaned CSV that every other module uses.

How to run
----------
    python src/data_cleaning.py
"""

from pathlib import Path

import pandas as pd  # Pandas: the main library for tables (DataFrames)

# ---------------------------------------------------------------------------
# Paths. Path(__file__) = this file, parents[1] = the project root folder.
# Using pathlib means the code works on Windows, Mac and Linux.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "dataset" / "Telco-Customer-Churn.csv"
CLEAN_PATH = PROJECT_ROOT / "dataset" / "telco_churn_cleaned.csv"

# Columns we treat in a special way (see split_features_target below)
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FEATURES = ["SeniorCitizen"]  # already 0/1, so no scaling/encoding needed


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV file into a Pandas DataFrame."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv' from Kaggle "
            "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn) "
            "and save it as dataset/Telco-Customer-Churn.csv  (see README)."
        )
    return pd.read_csv(path)


def inspect_data(df: pd.DataFrame) -> None:
    """Print the basic 'first look' at the data that every analyst does."""
    print("=== HEAD (first 5 rows) ===")
    print(df.head())
    print("\n=== TAIL (last 5 rows) ===")
    print(df.tail())
    print(f"\n=== SHAPE === {df.shape[0]} rows x {df.shape[1]} columns")
    print("\n=== COLUMNS ===")
    print(list(df.columns))
    print("\n=== INFO (data types and non-null counts) ===")
    df.info()
    print("\n=== DESCRIBE (statistics of numeric columns) ===")
    print(df.describe())


def identify_feature_types(df: pd.DataFrame) -> dict:
    """Separate columns into numerical and categorical groups."""
    numerical = [c for c in NUMERICAL_FEATURES if c in df.columns]
    # Any column that is not numeric (and is not the ID/target) is categorical.
    # (We test "not numeric" instead of dtype == object so it works on pandas 2 and 3.)
    categorical = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and c not in (ID_COLUMN, TARGET_COLUMN, *NUMERICAL_FEATURES)
    ]
    return {"numerical": numerical, "binary": BINARY_FEATURES, "categorical": categorical}


def check_data_quality(df: pd.DataFrame) -> None:
    """Report missing values, blank strings and duplicates (does not change data)."""
    print("=== MISSING VALUES (NaN) per column ===")
    print(df.isna().sum()[lambda s: s > 0] if df.isna().any().any() else "None found")

    # Blank strings are NOT NaN to Pandas, so we must look for them separately.
    blanks = {
        col: int((df[col].astype(str).str.strip() == "").sum())
        for col in df.columns
    }
    blanks = {k: v for k, v in blanks.items() if v > 0}
    print("\n=== BLANK STRING VALUES per column ===")
    print(blanks if blanks else "None found")

    print("\n=== DUPLICATES ===")
    print("Fully duplicated rows :", int(df.duplicated().sum()))
    print("Duplicated customerIDs:", int(df[ID_COLUMN].duplicated().sum()))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a cleaned copy of the data.

    Steps
    -----
    1. Strip stray spaces from text columns.
    2. Convert TotalCharges from text to numbers. The raw file contains blank
       strings (" ") which make Pandas read the whole column as text.
    3. Fill blank TotalCharges. These customers all have tenure == 0, i.e. they
       joined this month and have not been billed yet, so 0 is the logical value.
       (For any blank with tenure > 0 we would fall back to the median.)
    4. Drop fully duplicated rows (if any).
    """
    df = df.copy()  # never modify the caller's data

    # 1) clean whitespace in text columns
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()

    # 2) text -> number. errors="coerce" turns un-convertible values (blank) into NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3) handle the blanks (now NaN)
    missing_mask = df["TotalCharges"].isna()
    print(f"Blank TotalCharges found: {int(missing_mask.sum())} "
          f"(tenure values of those rows: {sorted(df.loc[missing_mask, 'tenure'].unique())})")
    median_value = df["TotalCharges"].median()
    df.loc[missing_mask & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(median_value)

    # 4) duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed: {before - len(df)}")

    # SeniorCitizen is stored as 0/1 integer - make sure of it
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def split_features_target(df: pd.DataFrame):
    """
    Split a cleaned DataFrame into X (features) and y (target 1/0).

    customerID is an identifier, not a customer characteristic, so it is
    removed from the features (it would only add noise / allow memorising).
    """
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})  # Churn Yes/No -> 1/0
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    return X, y


def load_clean_data() -> pd.DataFrame:
    """Load the cleaned CSV (creating it first if it does not exist yet)."""
    if not CLEAN_PATH.exists():
        run_cleaning(verbose=False)
    return pd.read_csv(CLEAN_PATH)


def run_cleaning(verbose: bool = True) -> pd.DataFrame:
    """Full pipeline: load -> inspect -> check -> clean -> save."""
    raw = load_data()
    if verbose:
        inspect_data(raw)
        print("\n=== FEATURE TYPES ===")
        print(identify_feature_types(raw))
        print()
        check_data_quality(raw)
        print()
    cleaned = clean_data(raw)
    cleaned.to_csv(CLEAN_PATH, index=False)
    print(f"Cleaned data saved -> {CLEAN_PATH}  (shape {cleaned.shape})")
    return cleaned


if __name__ == "__main__":
    run_cleaning()
