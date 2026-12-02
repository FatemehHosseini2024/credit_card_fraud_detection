"""Dataset loading, splitting and scaling.

Used by every experiment. The test set always stays in the original
imbalanced distribution, and scalers are always fitted on training
data only, so nothing leaks from test into training.
"""

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (DATASET_PATH, DATASET_URL, RANDOM_SEED, SCALE_COLS,
                    TARGET_COL, TEST_SIZE)


def load_dataset(path: Path = DATASET_PATH, url: str = DATASET_URL) -> pd.DataFrame:
    """Download (if needed) and load the credit card fraud dataset."""
    if not path.exists():
        print(f"Downloading dataset from {url} ...")
        urllib.request.urlretrieve(url, path)
        print(f"Saved to {path}")
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]:,} transactions, {df.shape[1]} features")
    print(f"Fraud cases: {int(df[TARGET_COL].sum()):,} "
          f"({df[TARGET_COL].mean() * 100:.3f}%)")
    return df


def stratified_split(df: pd.DataFrame):
    """75/25 stratified split. Returns X/y train/test, still unscaled."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    print(f"\nTrain set: {len(X_train):,} samples, "
          f"fraud={int(y_train.sum()):,} ({y_train.mean() * 100:.3f}%)")
    print(f"Test set : {len(X_test):,} samples, "
          f"fraud={int(y_test.sum()):,} ({y_test.mean() * 100:.3f}%)")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """StandardScaler on Time/Amount only, fitted on the TRAIN set only."""
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    return X_train.values, X_test.values


def scale_with_train(X_train_raw, *others_raw):
    """Scale Time/Amount with a scaler fitted on X_train_raw, applied to
    the training frame and every other frame given. Returns ndarrays.
    Used by the paper-exact experiments, which need extra scaled sets
    (e.g. the original test set scaled by an experiment's own scaler)."""
    scaler = StandardScaler()
    scaler.fit(X_train_raw[SCALE_COLS])
    out = []
    for X in (X_train_raw, *others_raw):
        X = X.copy()
        X[SCALE_COLS] = scaler.transform(X[SCALE_COLS])
        out.append(X.values)
    return out
