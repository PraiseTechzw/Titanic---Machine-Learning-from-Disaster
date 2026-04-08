from __future__ import annotations

import argparse
import random
from pathlib import Path

import joblib
import numpy as np

from data.loader import load_test_data, load_training_data
from models.inference import build_submission
from models.trainer import (
    build_feature_importance_frame,
    build_feature_insights,
    build_model_registry,
    compute_ensemble_weights,
    cross_validate_models,
    evaluate_ensemble,
    fit_final_models,
    predict_with_fitted_models,
    serialize_cv_results,
)
from utils.config import (
    ARTIFACT_DIR,
    FEATURE_IMPORTANCE_PATH,
    FEATURE_INSIGHTS_PATH,
    METRICS_PATH,
    MODEL_BUNDLE_PATH,
    RANDOM_SEED,
    SUBMISSION_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from utils.io import ensure_directory, save_json, save_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Titanic ensemble pipeline.")
    parser.add_argument("--train-path", type=Path, default=TRAIN_DATA_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--submission-path", type=Path, default=SUBMISSION_PATH)
    parser.add_argument("--model-bundle-path", type=Path, default=MODEL_BUNDLE_PATH)
    parser.add_argument("--metrics-path", type=Path, default=METRICS_PATH)
    parser.add_argument("--feature-importance-path", type=Path, default=FEATURE_IMPORTANCE_PATH)
    parser.add_argument("--feature-insights-path", type=Path, default=FEATURE_INSIGHTS_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)
    ensure_directory(ARTIFACT_DIR)

    train_frame = load_training_data(args.train_path)
    test_frame = load_test_data(args.test_path)

    train_features = train_frame.drop(columns=["Survived"])
    train_target = train_frame["Survived"].astype(int)

    model_registry = build_model_registry(random_seed=args.seed)
    cv_results = cross_validate_models(model_registry, train_features, train_target)
    ensemble_weights = compute_ensemble_weights(cv_results)
    ensemble_metrics = evaluate_ensemble(cv_results, train_target, ensemble_weights)

    fitted_models = fit_final_models(model_registry, train_features, train_target)
    feature_importance = build_feature_importance_frame(fitted_models, ensemble_weights)
    feature_insights = build_feature_insights(feature_importance)

    _, test_predictions = predict_with_fitted_models(fitted_models, ensemble_weights, test_frame)
    submission = build_submission(test_frame["PassengerId"], test_predictions)

    if len(submission) != 418:
        raise ValueError(f"Expected 418 Titanic test rows, found {len(submission)}.")

    submission.to_csv(args.submission_path, index=False)
    feature_importance.to_csv(args.feature_importance_path, index=False)
    save_text(args.feature_insights_path, feature_insights)

    metrics_payload = {
        "seed": args.seed,
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "model_cv": serialize_cv_results(cv_results),
        "ensemble": ensemble_metrics,
        "ensemble_weights": ensemble_weights,
        "top_features": feature_importance.head(15)["feature"].tolist(),
    }
    save_json(args.metrics_path, metrics_payload)

    joblib.dump(
        {
            "seed": args.seed,
            "fitted_models": fitted_models,
            "ensemble_weights": ensemble_weights,
            "feature_names": feature_importance["feature"].tolist(),
            "expected_submission_rows": 418,
        },
        args.model_bundle_path,
    )

    print("Cross-validation summary")
    for model_name, result in cv_results.items():
        print(
            f"  {model_name}: mean_accuracy={result.mean_accuracy:.4f}, "
            f"std={result.std_accuracy:.4f}, folds={result.fold_accuracies}"
        )
    print(f"Ensemble accuracy: {ensemble_metrics['accuracy']:.4f}")
    print(f"Ensemble weights: {ensemble_weights}")
    print(f"Saved model bundle to: {args.model_bundle_path}")
    print(f"Saved submission to: {args.submission_path}")


if __name__ == "__main__":
    main()
