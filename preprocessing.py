"""
preprocessing.py
----------------
Module for feature engineering, one-hot encoding, and numerical standardization.
Saves and loads preprocessing artifacts for real-time web inference.
"""

import pickle
from typing import Dict, List, Union
import numpy as np


class DataPreprocessor:
    """
    Transforms raw student data into standardized numerical matrices.
    - One-Hot Encodes categorical features
    - Standardizes numerical features (zero mean, unit variance)
    """

    CATEGORICAL_COLUMNS = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
    ]

    NUMERICAL_COLUMNS = [
        "reading_score",
        "writing_score",
    ]

    def __init__(self):
        # Maps each categorical column to its unique sorted categories
        self.category_mappings: Dict[str, List[str]] = {}
        # Stores mean (mu) and standard deviation (sigma) for numerical columns
        self.numerical_stats: Dict[str, Dict[str, float]] = {}
        # List of all final transformed feature names
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, X: List[Dict[str, any]]) -> "DataPreprocessor":
        """Learns categorical mappings and numerical statistics from training data."""
        # 1. Discover unique categories for each categorical column
        self.category_mappings = {}
        for col in self.CATEGORICAL_COLUMNS:
            unique_vals = sorted(list({str(row[col]) for row in X if col in row}))
            self.category_mappings[col] = unique_vals

        # 2. Compute mean and standard deviation for numerical columns
        self.numerical_stats = {}
        for col in self.NUMERICAL_COLUMNS:
            vals = [float(row[col]) for row in X if col in row]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            # Prevent division by zero if variance is 0
            std_val = std_val if std_val > 1e-8 else 1.0
            self.numerical_stats[col] = {"mean": mean_val, "std": std_val}

        # 3. Build ordered feature names list
        self.feature_names = []
        for col in self.CATEGORICAL_COLUMNS:
            for cat in self.category_mappings[col]:
                self.feature_names.append(f"{col}_{cat}")

        for col in self.NUMERICAL_COLUMNS:
            self.feature_names.append(col)

        self.is_fitted = True
        print(f"[Preprocessor] Fit completed with {len(self.feature_names)} engineered features.")
        return self

    def transform(self, X: Union[List[Dict[str, any]], Dict[str, any]]) -> np.ndarray:
        """
        Transforms input records into a 2D NumPy array.
        Handles both a list of records or a single dictionary (e.g. from web form).
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit() first.")

        # Ensure X is a list
        if isinstance(X, dict):
            X = [X]

        matrix = []
        for row in X:
            row_features = []

            # 1. One-Hot Encode categorical features
            for col in self.CATEGORICAL_COLUMNS:
                row_val = str(row.get(col, ""))
                for cat in self.category_mappings[col]:
                    row_features.append(1.0 if row_val == cat else 0.0)

            # 2. Standardize numerical features: (x - mean) / std
            for col in self.NUMERICAL_COLUMNS:
                raw_num = float(row.get(col, 0.0))
                mean_val = self.numerical_stats[col]["mean"]
                std_val = self.numerical_stats[col]["std"]
                scaled_num = (raw_num - mean_val) / std_val
                row_features.append(scaled_num)

            matrix.append(row_features)

        return np.array(matrix, dtype=np.float64)

    def fit_transform(self, X: List[Dict[str, any]]) -> np.ndarray:
        """Fits preprocessor and transforms data in a single step."""
        return self.fit(X).transform(X)

    def save(self, file_path: str = "models/preprocessor.pkl") -> None:
        """Serializes the fitted preprocessor to disk."""
        with open(file_path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Preprocessor] Saved preprocessor artifact to: {file_path}")

    @classmethod
    def load(cls, file_path: str = "models/preprocessor.pkl") -> "DataPreprocessor":
        """Loads a pre-trained preprocessor artifact from disk."""
        with open(file_path, "rb") as f:
            instance = pickle.load(f)
        return instance


if __name__ == "__main__":
    try:
        from src.data_loader import DataLoader
    except ModuleNotFoundError:
        from data_loader import DataLoader

    # Ingest data
    loader = DataLoader()
    X, y = loader.separate_features_and_target()
    X_train, X_test, y_train, y_test = DataLoader.train_test_split(X, y)

    # Fit & Transform
    preprocessor = DataPreprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    print(f"Transformed Train Matrix Shape: {X_train_transformed.shape}")
    print(f"Transformed Test Matrix Shape: {X_test_transformed.shape}")
    print(f"Engineered Features ({len(preprocessor.feature_names)}): {preprocessor.feature_names[:6]}...")

    # Save artifact
    preprocessor.save("models/preprocessor.pkl")

    # Verify loading
    loaded_prep = DataPreprocessor.load("models/preprocessor.pkl")
    print(f"Verified loaded preprocessor! Is fitted: {loaded_prep.is_fitted}")
