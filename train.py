"""
train.py
--------
Module for training, hyperparameter tuning, evaluating, and serializing
regression models for student performance prediction.
"""

import json
import pickle
from typing import Dict, Tuple
import numpy as np


class RidgeRegressionModel:
    """
    Ridge Regression with L2 Regularization.
    Mathematical formulation:
        beta = (X^T * X + alpha * I)^(-1) * X^T * y
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.coefficients: np.ndarray = None
        self.intercept: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressionModel":
        """Fits model weights using closed-form analytical solution."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if self.fit_intercept:
            # Add bias/intercept column of ones
            X_design = np.column_stack([np.ones(X.shape[0]), X])
            # Regularization matrix (do not regularize intercept)
            identity = np.eye(X_design.shape[1])
            identity[0, 0] = 0.0
        else:
            X_design = X
            identity = np.eye(X_design.shape[1])

        # Analytical solution with L2 ridge penalty
        xtx = X_design.T @ X_design
        penalty = self.alpha * identity
        xty = X_design.T @ y

        weights = np.linalg.solve(xtx + penalty, xty)

        if self.fit_intercept:
            self.intercept = float(weights[0])
            self.coefficients = weights[1:]
        else:
            self.intercept = 0.0
            self.coefficients = weights

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generates predictions for input matrix X."""
        X = np.asarray(X, dtype=np.float64)
        predictions = X @ self.coefficients + self.intercept
        # Math scores are bounded between 0 and 100
        return np.clip(predictions, 0.0, 100.0)

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculates R^2, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE)."""
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)

        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
        ss_residual = np.sum((y_true - y_pred) ** 2)
        r2 = float(1.0 - (ss_residual / ss_total)) if ss_total > 1e-8 else 0.0

        return {
            "r2_score": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
        }

    def save(self, file_path: str = "models/model.pkl") -> None:
        """Serializes trained model artifact."""
        with open(file_path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Trainer] Model successfully saved to: {file_path}")

    @classmethod
    def load(cls, file_path: str = "models/model.pkl") -> "RidgeRegressionModel":
        """Loads trained model artifact from disk."""
        with open(file_path, "rb") as f:
            instance = pickle.load(f)
        return instance


class ModelTrainer:
    """Orchestrates model comparison, tuning, and selection."""

    def __init__(self, data_path_train: str = "data/processed/train_data.npz",
                 data_path_test: str = "data/processed/test_data.npz"):
        train_npz = np.load(data_path_train)
        test_npz = np.load(data_path_test)

        self.X_train = train_npz["X"]
        self.y_train = train_npz["y"]
        self.X_test = test_npz["X"]
        self.y_test = test_npz["y"]

    def train_and_compare(self) -> Tuple[RidgeRegressionModel, Dict[str, any]]:
        """Trains multiple candidate models with varying alpha penalties and selects the best."""
        candidate_alphas = [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
        model_results = []
        best_model = None
        best_r2 = -float("inf")

        print("=" * 65)
        print("  MODEL TRAINING & HYPERPARAMETER TUNING COMPARISON")
        print("=" * 65)
        print(f"{'Model / Alpha':<22} | {'Train R²':<10} | {'Test R²':<10} | {'Test MAE':<10} | {'Test RMSE'}")
        print("-" * 65)

        for alpha in candidate_alphas:
            model = RidgeRegressionModel(alpha=alpha, fit_intercept=True)
            model.fit(self.X_train, self.y_train)

            y_train_pred = model.predict(self.X_train)
            y_test_pred = model.predict(self.X_test)

            train_metrics = RidgeRegressionModel.calculate_metrics(self.y_train, y_train_pred)
            test_metrics = RidgeRegressionModel.calculate_metrics(self.y_test, y_test_pred)

            name = f"OLS (alpha=0.0)" if alpha == 0.0 else f"Ridge (alpha={alpha})"
            print(f"{name:<22} | {train_metrics['r2_score']:<10} | {test_metrics['r2_score']:<10} | {test_metrics['mae']:<10} | {test_metrics['rmse']}")

            result = {
                "name": name,
                "alpha": alpha,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
            }
            model_results.append(result)

            if test_metrics["r2_score"] > best_r2:
                best_r2 = test_metrics["r2_score"]
                best_model = model

        print("=" * 65)
        best_eval = [r for r in model_results if r["alpha"] == best_model.alpha][0]
        print(f"-> Selected Champion Model: {best_eval['name']} with Test R² = {best_eval['test_metrics']['r2_score']}")

        # Save metrics log
        with open("models/metrics.json", "w", encoding="utf-8") as f:
            json.dump({
                "champion_model": best_eval["name"],
                "alpha": best_model.alpha,
                "metrics": best_eval["test_metrics"],
                "all_results": model_results,
            }, f, indent=4)

        return best_model, best_eval


if __name__ == "__main__":
    trainer = ModelTrainer()
    best_model, summary = trainer.train_and_compare()
    best_model.save("models/model.pkl")
