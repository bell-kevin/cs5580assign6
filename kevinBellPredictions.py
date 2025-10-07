"""Titanic crew survival and age prediction module.

This script trains machine-learning models for two predictive tasks:

* Survival classification (decision tree, neural network)
* Age regression (linear regression, decision tree, neural network)

It reads the provided training and test CSV files, performs preprocessing,
trains the models, and prints evaluation metrics that satisfy the assignment
requirements.

Usage:
    python module6_predictions.py [--train Titanic_crew_train.csv] \
        [--test Titanic_crew_test.csv]

Both CSV files default to the dataset names used in the assignment and should
reside in the same directory as this script unless a different path is
provided via command-line arguments.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
from typing import Iterable, List, Tuple


def ensure_dependencies() -> None:
    """Install any third-party packages required by the assignment script."""

    requirements = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "sklearn",
    }

    missing = [
        package
        for package, module_name in requirements.items()
        if importlib.util.find_spec(module_name) is None
    ]

    if not missing:
        return

    print(
        "Missing dependencies detected. Installing: " + ", ".join(missing),
        flush=True,
    )
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_dependencies()


import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV


# ---------------------------------------------------------------------------
# Data loading and cleaning helpers
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Load a Titanic CSV dataset, normalising column names and whitespace."""
    csv_path = Path(path)
    if not csv_path.exists():
        if not csv_path.is_absolute():
            candidate = Path(__file__).resolve().parent / csv_path
            if candidate.exists():
                csv_path = candidate
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset file '{path}' could not be found in the working directory "
                "or alongside module6_predictions.py."
            )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]

    # Normalise string columns by stripping whitespace (if column is of object dtype).
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].astype(str).str.strip().replace({"nan": np.nan})

    # Convert known numeric columns to numbers where possible.
    for numeric_column in ["Born", "Died", "Age", "Fare", "Body"]:
        if numeric_column in df.columns:
            df[numeric_column] = pd.to_numeric(df[numeric_column], errors="coerce")

    return df


def survival_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature frame and binary survival target from a dataframe."""
    if "Survived?" not in df.columns:
        raise ValueError("Expected a 'Survived?' column in the dataset.")

    labelled = df[df["Survived?"].isin(["SAVED", "LOST"])].copy()
    y = labelled["Survived?"].map({"SAVED": 1, "LOST": 0}).astype(int)

    feature_columns = [
        "Born",
        "Age",
        "Gender",
        "Class/Dept",
        "Joined",
        "Occupation",
        "Nationality",
    ]
    X = labelled[feature_columns]
    return X, y


def age_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature frame and age regression target from a dataframe."""
    if "Age" not in df.columns:
        raise ValueError("Expected an 'Age' column in the dataset.")

    valid = df[df["Age"].notna()].copy()
    y = valid["Age"].astype(float)

    feature_columns = [
        "Born",
        "Gender",
        "Class/Dept",
        "Joined",
        "Occupation",
        "Nationality",
        "Survived?",
    ]
    # When predicting age we should not use age itself, but the survival status is
    # information that would have been observed historically (e.g., ship records).
    # Missing survival labels are handled by the categorical imputer.
    X = valid[feature_columns]
    return X, y


# ---------------------------------------------------------------------------
# Feature preprocessing
# ---------------------------------------------------------------------------

def build_preprocessor(
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create a ColumnTransformer for the provided numeric and categorical columns."""
    numeric_steps: List[Tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Model evaluation containers
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    model_name: str
    correct: int
    total: int
    accuracy: float
    confusion: np.ndarray
    report: str


@dataclass
class RegressionResult:
    model_name: str
    mse: float


# ---------------------------------------------------------------------------
# Training and evaluation routines
# ---------------------------------------------------------------------------

def _balanced_sample_weights(labels: pd.Series) -> np.ndarray:
    """Return per-sample weights that balance binary class representation."""

    counts = labels.value_counts()
    if counts.empty:
        raise ValueError("Cannot compute sample weights on an empty label set.")

    # Each class receives the same total weight.  This discourages the
    # neural-network model from collapsing to the majority class.
    total_samples = float(len(labels))
    num_classes = float(len(counts))
    class_weights = {cls: total_samples / (num_classes * count) for cls, count in counts.items()}
    return labels.map(class_weights).to_numpy(dtype=float)


def evaluate_survival_models(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> List[ClassificationResult]:
    """Train and evaluate the survival models."""
    numeric = ["Born", "Age"]
    categorical = ["Gender", "Class/Dept", "Joined", "Occupation", "Nationality"]

    preprocessor_tree = build_preprocessor(numeric, categorical, scale_numeric=False)
    preprocessor_nn = build_preprocessor(numeric, categorical, scale_numeric=True)

    decision_tree = Pipeline(
        steps=[
            ("preprocess", preprocessor_tree),
            (
                "model",
                DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    # The original hand-tuned hyper-parameters yielded a shallow tree that
    # struggled to model the minority "Saved" class.  To obtain a more robust
    # decision tree I perform a modest grid-search using balanced-accuracy so
    # that both survival outcomes are considered equally important during
    # selection.  The search space is intentionally small to keep the training
    # cost reasonable while still allowing the model to adapt its complexity to
    # the data distribution.
    decision_tree_tuned = GridSearchCV(
        estimator=decision_tree,
        param_grid={
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 4, 6],
        },
        scoring="balanced_accuracy",
        cv=5,
        n_jobs=None,
    )

    models = [
        (
            "Decision Tree",
            decision_tree_tuned,
        ),
        (
            "Neural Network",
            Pipeline(
                steps=[
                    ("preprocess", preprocessor_nn),
                    (
                        "model",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            solver="adam",
                            alpha=0.001,
                            max_iter=1000,
                            random_state=42,
                            early_stopping=True,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results: List[ClassificationResult] = []
    sample_weights = _balanced_sample_weights(y_train)

    for name, pipeline in models:
        fit_kwargs = {"model__sample_weight": sample_weights}
        try:
            pipeline.fit(X_train, y_train, **fit_kwargs)
        except TypeError as exc:
            signature = inspect.signature(pipeline.named_steps["model"].fit)
            if "sample_weight" not in signature.parameters:
                # Estimator does not support sample weights; fall back to unweighted fit.
                pipeline.fit(X_train, y_train)
            else:
                raise exc
        predictions = pipeline.predict(X_test)
        total = int(len(y_test))
        correct = int((predictions == y_test).sum())
        conf = confusion_matrix(y_test, predictions, labels=[0, 1])
        report = classification_report(
            y_test,
            predictions,
            target_names=["Lost", "Saved"],
            digits=3,
            zero_division=0,
        )
        results.append(
            ClassificationResult(
                model_name=name,
                correct=correct,
                total=total,
                accuracy=correct / total if total else 0.0,
                confusion=conf,
                report=report,
            )
        )
    return results


def evaluate_age_models(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> List[RegressionResult]:
    """Train and evaluate the age prediction models."""
    numeric = ["Born"]
    categorical = ["Gender", "Class/Dept", "Joined", "Occupation", "Nationality", "Survived?"]

    preprocessor_tree = build_preprocessor(numeric, categorical, scale_numeric=False)
    preprocessor_scaled = build_preprocessor(numeric, categorical, scale_numeric=True)

    models = [
        (
            "Linear Regression",
            Pipeline(
                steps=[
                    ("preprocess", preprocessor_scaled),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        (
            "Decision Tree",
            Pipeline(
                steps=[
                    ("preprocess", preprocessor_tree),
                    (
                        "model",
                        DecisionTreeRegressor(
                            random_state=42,
                            max_depth=10,
                            min_samples_split=10,
                            min_samples_leaf=5,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Neural Network",
            Pipeline(
                steps=[
                    ("preprocess", preprocessor_scaled),
                    (
                        "model",
                        MLPRegressor(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            solver="adam",
                            alpha=0.001,
                            learning_rate_init=0.001,
                            max_iter=2000,
                            random_state=42,
                            early_stopping=True,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results: List[RegressionResult] = []
    for name, pipeline in models:
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mse_value = mean_squared_error(y_test, predictions)
        results.append(RegressionResult(model_name=name, mse=mse_value))
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Titanic crew predictive models")
    parser.add_argument(
        "--train",
        default="Titanic_crew_train.csv",
        help="Path to the training dataset (default: Titanic_crew_train.csv)",
    )
    parser.add_argument(
        "--test",
        default="Titanic_crew_test.csv",
        help="Path to the testing dataset (default: Titanic_crew_test.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_df = load_dataset(args.train)
    test_df = load_dataset(args.test)

    # ------------------------------------------------------------------
    # Survival classification
    # ------------------------------------------------------------------
    X_train_survival, y_train_survival = survival_target(train_df)
    X_test_survival, y_test_survival = survival_target(test_df)

    if len(y_test_survival) != 178:
        print(
            f"[Warning] Expected 178 labelled survival entries in the test set, "
            f"found {len(y_test_survival)}."
        )

    survival_results = evaluate_survival_models(
        X_train_survival,
        y_train_survival,
        X_test_survival,
        y_test_survival,
    )

    print("Survived prediction results:")
    for result in survival_results:
        print(f"  {result.model_name}: {result.correct}/{result.total} correct (accuracy: {result.accuracy:.3f})")
        print("    Confusion matrix (rows = actual, columns = predicted -> [Lost, Saved]):")
        print(result.confusion)
        print("    Classification report:")
        print(result.report)

    # ------------------------------------------------------------------
    # Age regression
    # ------------------------------------------------------------------
    X_train_age, y_train_age = age_target(train_df)
    X_test_age, y_test_age = age_target(test_df)

    age_results = evaluate_age_models(
        X_train_age,
        y_train_age,
        X_test_age,
        y_test_age,
    )

    print("Age prediction results (MSE):")
    for result in age_results:
        print(f"  {result.model_name}: MSE = {result.mse:.3f}")


if __name__ == "__main__":
    main()
