from pathlib import Path

import pandas as pd

from utils.config import TEST_DATA_PATH, TRAIN_DATA_PATH


def load_training_data(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or TRAIN_DATA_PATH)


def load_test_data(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or TEST_DATA_PATH)
