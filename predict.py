from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from data.loader import load_test_data
from models.inference import build_submission, predict_ensemble_labels
from utils.config import MODEL_BUNDLE_PATH, SUBMISSION_PATH, TEST_DATA_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Titanic predictions from a saved ensemble.")
    parser.add_argument("--test-path", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--model-bundle-path", type=Path, default=MODEL_BUNDLE_PATH)
    parser.add_argument("--output-path", type=Path, default=SUBMISSION_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = joblib.load(args.model_bundle_path)

    test_frame = load_test_data(args.test_path)
    predictions = predict_ensemble_labels(
        bundle["fitted_models"],
        bundle["ensemble_weights"],
        test_frame,
    )
    submission = build_submission(test_frame["PassengerId"], predictions)

    expected_rows = bundle.get("expected_submission_rows", 418)
    if len(submission) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(submission)}.")

    submission.to_csv(args.output_path, index=False)
    print(f"Saved submission to: {args.output_path}")


if __name__ == "__main__":
    main()
