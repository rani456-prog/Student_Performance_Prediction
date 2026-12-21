"""
data_loader.py
--------------
Module for loading, inspecting, and splitting the raw Students Performance dataset.
"""

import csv
import random
from typing import Dict, List, Tuple


class DataLoader:
    """Handles dataset ingestion, validation, and train-test splitting."""

    def __init__(self, file_path: str = "data/raw/StudentsPerformance.csv"):
        self.file_path = file_path
        self.raw_data: List[Dict[str, str]] = []

    def load_data(self) -> List[Dict[str, str]]:
        """Reads raw CSV data into a list of row dictionaries."""
        with open(self.file_path, mode="r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            self.raw_data = [row for row in reader]

        print(f"[DataLoader] Successfully loaded {len(self.raw_data)} student records.")
        return self.raw_data

    def separate_features_and_target(
        self, target_column: str = "math_score"
    ) -> Tuple[List[Dict[str, any]], List[float]]:
        """
        Separates the dataset into input features (X) and target variable (y).
        Target is converted to float; numerical features are converted to float.
        """
        if not self.raw_data:
            self.load_data()

        X = []
        y = []

        for row in self.raw_data:
            feature_row = {}
            for key, val in row.items():
                if key == target_column:
                    y.append(float(val))
                elif key in ["reading_score", "writing_score"]:
                    feature_row[key] = float(val)
                else:
                    feature_row[key] = val.strip()
            X.append(feature_row)

        return X, y

    @staticmethod
    def train_test_split(
        X: List[Dict[str, any]],
        y: List[float],
        test_size: float = 0.2,
        seed: int = 42
    ) -> Tuple[List[Dict[str, any]], List[Dict[str, any]], List[float], List[float]]:
        """
        Splits data into training and testing sets deterministically using a seed.
        """
        random.seed(seed)
        combined = list(zip(X, y))
        random.shuffle(combined)

        split_index = int(len(combined) * (1 - test_size))
        train_data = combined[:split_index]
        test_data = combined[split_index:]

        X_train, y_train = zip(*train_data)
        X_test, y_test = zip(*test_data)

        print(f"[DataLoader] Split complete: {len(X_train)} training records, {len(X_test)} testing records.")
        return list(X_train), list(X_test), list(y_train), list(y_test)


if __name__ == "__main__":
    loader = DataLoader()
    X, y = loader.separate_features_and_target()
    X_train, X_test, y_train, y_test = DataLoader.train_test_split(X, y)
    print("Sample feature record:", X_train[0])
    print("Sample target score:", y_train[0])
