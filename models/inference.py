from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def predict_ensemble_probabilities(
    fitted_models: dict[str, Any],
    weights: dict[str, float],
    features: pd.DataFrame,
) -> np.ndarray:
    weighted_probabilities = np.zeros(len(features), dtype=float)
    for model_name, pipeline in fitted_models.items():
        probabilities = pipeline.predict_proba(features)[:, 1]
        weighted_probabilities += weights[model_name] * probabilities
    return weighted_probabilities


def predict_ensemble_labels(
    fitted_models: dict[str, Any],
    weights: dict[str, float],
    features: pd.DataFrame,
    threshold: float = 0.5,
) -> np.ndarray:
    probabilities = predict_ensemble_probabilities(fitted_models, weights, features)
    return (probabilities >= threshold).astype(int)


def build_submission(passenger_ids: pd.Series, predictions: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": passenger_ids.astype(int),
            "Survived": predictions.astype(int),
        }
    )
