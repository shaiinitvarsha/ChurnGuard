"""
train_model.py
==============
STAGES 5, 6 and 7: Feature Engineering, Machine Learning, Feature Importance.

What this file does
-------------------
1. Converts Churn Yes/No -> 1/0 and removes customerID from the features.
2. Splits the data into TRAIN (80%) and TEST (20%) sets.
3. Builds ONE Scikit-learn Pipeline = preprocessing + model, so that scaling and
   encoding are learned from the training data ONLY (this prevents data leakage).
4. Trains Logistic Regression, Decision Tree and Random Forest.
5. Compares them with Accuracy, Precision, Recall, F1 and a Confusion Matrix.
6. Picks the best model (by F1-score of the churn class - NOT by accuracy alone).
7. Saves the best model with Joblib and draws a Random Forest feature-importance chart.

How to run
----------
    python src/train_model.py
"""

import json

import joblib                      # Joblib: saves/loads trained models to disk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer          # applies different steps to different columns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline                  # chains steps: preprocess -> model
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_cleaning import (BINARY_FEATURES, NUMERICAL_FEATURES, PROJECT_ROOT,
                           identify_feature_types, load_clean_data,
                           split_features_target)

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RANDOM_STATE = 42   # fixed seed -> same results every time you run the code
TEST_SIZE = 0.20    # 20% of customers are kept aside to test the models


# ------------------------------------------------------------ preprocessing
def build_preprocessor(categorical_features: list) -> ColumnTransformer:
    """
    Build the preprocessing step.

    - Numerical columns -> StandardScaler (rescales to mean 0, std 1; helps Logistic Regression)
    - Categorical columns -> OneHotEncoder (turns 'Month-to-month' into 0/1 columns).
      handle_unknown='ignore' stops the app crashing on an unseen category.
    - SeniorCitizen is already 0/1 -> passed through unchanged.
    """
    return ColumnTransformer(transformers=[
        ("numeric", StandardScaler(), NUMERICAL_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])


def get_models() -> dict:
    """
    The three models (default-ish settings, no advanced tuning).

    class_weight='balanced' tells the model that a missed churner is costlier than a
    false alarm, which helps because only ~27% of customers churn.
    """
    return {
        # Draws a weighted "score line"; turns the score into a probability.
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                  random_state=RANDOM_STATE),
        # A flowchart of yes/no questions. max_depth=5 keeps it small so it does not memorise.
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=RANDOM_STATE),
        # Many decision trees voting together - usually more stable than one tree.
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8,
                                                min_samples_leaf=5, class_weight="balanced",
                                                random_state=RANDOM_STATE, n_jobs=-1),
    }


def make_pipeline(model, categorical_features: list) -> Pipeline:
    """Preprocessing + model in one object (fit once, predict on raw data)."""
    return Pipeline([("preprocess", build_preprocessor(categorical_features)),
                     ("model", model)])


# --------------------------------------------------------------- evaluation
def evaluate_model(pipeline, X_test, y_test) -> dict:
    """Compute the metrics for one fitted model on the unseen test set."""
    y_pred = pipeline.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),  # of predicted churners, how many really churned
        "Recall": recall_score(y_test, y_pred),        # of real churners, how many we caught
        "F1-score": f1_score(y_test, y_pred),          # balance of precision and recall
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def plot_confusion_matrices(results: dict) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.3))
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], ax=ax)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.suptitle("Confusion Matrices (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_confusion_matrices.png", dpi=130)
    plt.close(fig)


def plot_feature_importance(rf_pipeline, top_n: int = 15) -> pd.DataFrame:
    """Bar chart of Random Forest feature_importances_ (top_n features)."""
    names = rf_pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]            # drop 'numeric__' style prefixes
    importances = rf_pipeline.named_steps["model"].feature_importances_
    imp = (pd.DataFrame({"Feature": names, "Importance": importances})
           .sort_values("Importance", ascending=False).reset_index(drop=True))
    imp.to_csv(PROJECT_ROOT / "reports" / "feature_importance.csv", index=False)

    top = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Feature"], top["Importance"], color="#4C9BE8")
    ax.set(title=f"Top {top_n} Random Forest Feature Importances",
           xlabel="Importance (share of the forest's splitting power)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "12_feature_importance.png", dpi=130)
    plt.close(fig)
    return imp


# --------------------------------------------------------------------- main
def train_and_compare() -> dict:
    MODELS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data()
    X, y = split_features_target(df)          # y: Churn as 1/0, X: no customerID
    categorical = identify_feature_types(df)["categorical"]

    # stratify=y keeps the same churn % in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} | "
          f"churn share train/test: {y_train.mean():.3f}/{y_test.mean():.3f}")

    fitted, results = {}, {}
    for name, model in get_models().items():
        pipe = make_pipeline(model, categorical)
        pipe.fit(X_train, y_train)            # preprocessing is learned from TRAIN data only
        fitted[name] = pipe
        results[name] = evaluate_model(pipe, X_test, y_test)

    comparison = pd.DataFrame(
        {n: {k: v for k, v in r.items() if k != "confusion_matrix"} for n, r in results.items()}
    ).T.round(4)
    print("\n=== MODEL COMPARISON (test set) ===")
    print(comparison.to_string())
    for name, res in results.items():
        (tn, fp), (fn, tp) = res["confusion_matrix"]
        print(f"{name}: TN={tn} FP={fp} FN={fn} TP={tp}")

    # Best model = highest F1 for the churn class (accuracy ignored for selection)
    best_name = comparison["F1-score"].idxmax()
    print(f"\nBest model by F1-score: {best_name}")

    comparison.to_csv(PROJECT_ROOT / "reports" / "model_comparison.csv")
    plot_confusion_matrices(results)
    importance = plot_feature_importance(fitted["Random Forest"])
    print("\nTop 10 Random Forest features:")
    print(importance.head(10).round(4).to_string(index=False))

    # Save the winner + a small metadata file the dashboard can read
    joblib.dump(fitted[best_name], MODELS_DIR / "best_model.joblib")
    joblib.dump(fitted["Random Forest"], MODELS_DIR / "random_forest.joblib")
    metadata = {
        "best_model": best_name,
        "selection_metric": "F1-score (churn class)",
        "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
        "n_train": len(X_train), "n_test": len(X_test),
        "metrics": {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                    for n, r in results.items()},
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved model -> {MODELS_DIR / 'best_model.joblib'}")
    return metadata


if __name__ == "__main__":
    train_and_compare()
