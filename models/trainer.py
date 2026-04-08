from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features.engineering import TitanicPreprocessor
from models.inference import predict_ensemble_labels, predict_ensemble_probabilities
from utils.config import CV_FOLDS, RANDOM_SEED


@dataclass
class ModelCVResult:
    name: str
    fold_accuracies: list[float]
    mean_accuracy: float
    std_accuracy: float
    oof_probabilities: np.ndarray


def build_model_registry(random_seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", TitanicPreprocessor()),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.8,
                        max_iter=4000,
                        solver="lbfgs",
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", TitanicPreprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=800,
                        max_depth=7,
                        min_samples_split=6,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", TitanicPreprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=450,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        min_child_weight=2,
                        reg_alpha=0.1,
                        reg_lambda=1.5,
                        gamma=0.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=random_seed,
                        n_jobs=-1,
                        tree_method="hist",
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(
    model_registry: dict[str, Pipeline],
    features: pd.DataFrame,
    target: pd.Series,
    n_splits: int = CV_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> dict[str, ModelCVResult]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    results: dict[str, ModelCVResult] = {}

    for model_name, pipeline in model_registry.items():
        fold_accuracies: list[float] = []
        oof_probabilities = np.zeros(len(features), dtype=float)

        for train_idx, valid_idx in splitter.split(features, target):
            train_features = features.iloc[train_idx].copy()
            valid_features = features.iloc[valid_idx].copy()
            train_target = target.iloc[train_idx]
            valid_target = target.iloc[valid_idx]

            fitted_pipeline = clone(pipeline)
            fitted_pipeline.fit(train_features, train_target)

            valid_probabilities = fitted_pipeline.predict_proba(valid_features)[:, 1]
            valid_predictions = (valid_probabilities >= 0.5).astype(int)
            fold_accuracies.append(float(accuracy_score(valid_target, valid_predictions)))
            oof_probabilities[valid_idx] = valid_probabilities

        results[model_name] = ModelCVResult(
            name=model_name,
            fold_accuracies=fold_accuracies,
            mean_accuracy=float(np.mean(fold_accuracies)),
            std_accuracy=float(np.std(fold_accuracies)),
            oof_probabilities=oof_probabilities,
        )

    return results


def compute_ensemble_weights(results: dict[str, ModelCVResult]) -> dict[str, float]:
    raw_weights = {}
    for model_name, result in results.items():
        raw_weights[model_name] = (result.mean_accuracy ** 2) / (result.std_accuracy + 0.015)

    total_weight = sum(raw_weights.values())
    return {model_name: weight / total_weight for model_name, weight in raw_weights.items()}


def evaluate_ensemble(
    results: dict[str, ModelCVResult],
    target: pd.Series,
    weights: dict[str, float],
) -> dict[str, float]:
    weighted_oof = np.zeros(len(target), dtype=float)
    for model_name, result in results.items():
        weighted_oof += weights[model_name] * result.oof_probabilities

    predictions = (weighted_oof >= 0.5).astype(int)
    accuracy = float(accuracy_score(target, predictions))
    return {
        "accuracy": accuracy,
        "threshold": 0.5,
    }


def fit_final_models(
    model_registry: dict[str, Pipeline],
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, Pipeline]:
    fitted_models = {}
    for model_name, pipeline in model_registry.items():
        fitted_pipeline = clone(pipeline)
        fitted_pipeline.fit(features, target)
        fitted_models[model_name] = fitted_pipeline
    return fitted_models


def build_feature_importance_frame(
    fitted_models: dict[str, Pipeline],
    weights: dict[str, float],
) -> pd.DataFrame:
    importance_columns: dict[str, pd.Series] = {}

    for model_name, pipeline in fitted_models.items():
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(estimator, "feature_importances_"):
            values = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            values = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
        else:
            values = np.zeros(len(feature_names), dtype=float)

        if values.sum() > 0:
            values = values / values.sum()

        importance_columns[model_name] = pd.Series(values, index=feature_names)

    importance_frame = pd.DataFrame(importance_columns).fillna(0.0)
    importance_frame["ensemble_importance"] = 0.0
    for model_name, weight in weights.items():
        importance_frame["ensemble_importance"] += importance_frame[model_name] * weight

    return (
        importance_frame.sort_values("ensemble_importance", ascending=False)
        .reset_index()
        .rename(columns={"index": "feature"})
    )


def build_feature_insights(importance_frame: pd.DataFrame, top_n: int = 10) -> str:
    top_features = importance_frame.head(top_n)["feature"].tolist()

    narrative = [
        "Top features: " + ", ".join(top_features),
        "Sex, title, and age-derived features usually dominate because the disaster response favored women and children.",
        "Fare, deck, and passenger class act as strong socioeconomic proxies, which often capture cabin access and evacuation priority.",
        "Family and ticket-group features add signal by separating solo travelers from tightly linked family or booking groups.",
    ]
    return "\n".join(narrative)


def serialize_cv_results(results: dict[str, ModelCVResult]) -> dict[str, dict[str, float | list[float]]]:
    return {
        model_name: {
            "mean_accuracy": result.mean_accuracy,
            "std_accuracy": result.std_accuracy,
            "fold_accuracies": result.fold_accuracies,
        }
        for model_name, result in results.items()
    }


def train_and_predict_oof(
    model_registry: dict[str, Pipeline],
    train_features: pd.DataFrame,
    train_target: pd.Series,
    test_features: pd.DataFrame,
) -> tuple[dict[str, ModelCVResult], dict[str, float], np.ndarray]:
    cv_results = cross_validate_models(model_registry, train_features, train_target)
    weights = compute_ensemble_weights(cv_results)
    fitted_models = fit_final_models(model_registry, train_features, train_target)
    predictions = predict_ensemble_labels(fitted_models, weights, test_features)
    return cv_results, weights, predictions


def predict_with_fitted_models(
    fitted_models: dict[str, Pipeline],
    weights: dict[str, float],
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = predict_ensemble_probabilities(fitted_models, weights, features)
    labels = predict_ensemble_labels(fitted_models, weights, features)
    return probabilities, labels
