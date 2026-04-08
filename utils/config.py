from pathlib import Path

RANDOM_SEED = 42
CV_FOLDS = 5
POSITIVE_CLASS = 1

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

TRAIN_DATA_PATH = RAW_DATA_DIR / "train.csv"
TEST_DATA_PATH = RAW_DATA_DIR / "test.csv"
SUBMISSION_PATH = ROOT_DIR / "submission.csv"
MODEL_BUNDLE_PATH = ARTIFACT_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACT_DIR / "training_metrics.json"
FEATURE_IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"
FEATURE_INSIGHTS_PATH = ARTIFACT_DIR / "feature_insights.txt"
