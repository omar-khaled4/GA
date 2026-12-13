"""Dataset loading, validation and the (single) train/test split used by the whole team."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "breast_cancer_dataset.csv"


def load_dataset(path: Optional[Union[str, Path]] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the CSV and validate it. Returns (X, y). Raises ValueError if invalid."""
    data = pd.read_csv(path or DATA_PATH)
    if "target" not in data.columns:
        raise ValueError("The CSV must contain a 'target' column.")
    if data.isna().any().any():
        raise ValueError("The dataset contains missing values.")
    if sorted(data["target"].unique()) != [0, 1]:
        raise ValueError("'target' must be binary with values 0 and 1.")
    X = data.drop(columns="target")
    if not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes):
        raise ValueError("All feature columns must be numeric.")
    return X, data["target"]


def dataset_summary(X: pd.DataFrame, y: pd.Series) -> Dict[str, int]:
    """Small dictionary describing the dataset (shown in the GUI and the report)."""
    return {"samples": len(X), "features": X.shape[1],
            "benign_1": int((y == 1).sum()), "malignant_0": int((y == 0).sum())}


def get_prepared_data(random_state: int = 42, test_size: float = 0.2,
                      path: Optional[Union[str, Path]] = None
                      ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Stratified train/test split. Same return order as the original team code."""
    X, y = load_dataset(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    return X_train, X_test, y_train, y_test, list(X.columns)
