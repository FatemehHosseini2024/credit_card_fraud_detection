"""Credit Card Fraud Detection Pipeline
====================================

Reproduction of: "Credit Card Fraud Detection" by Iva Popova & Hamza A. A. Gardi
(arXiv:2509.15044v1), following the pipeline diagram in IMG_4285.png.jpeg.

Pipeline:
  1. Load the ULB/Kaggle credit card dataset
     (284,807 transactions, 492 fraud = 0.173%).
  2. Stratified 75/25 train/test split - the test set stays imbalanced.
  3. Scale only "Time" and "Amount" (StandardScaler fitted on TRAIN only,
     so no information leaks from the test set).
  4. Balance the TRAINING set only, with four strategies:
       - Baseline      : no resampling
       - Undersampling : random undersampling to 1:1
       - SMOTE         : synthetic oversampling to 1:1
       - Hybrid        : undersampling + SMOTE to ~2.5% fraud (paper sec. 3.3.3)
  5. Train five classifiers: Logistic Regression, Random Forest, XGBoost,
     KNN (k=5), MLP (32, 16) - ReLU, Adam.
  6. Evaluate every model on the ORIGINAL imbalanced test set, reporting
     Precision / Recall / F1 for the fraud class (class 1) only.
     Accuracy is not reported: it is ~99.9% for every model and meaningless
     on data this imbalanced.

Notes on fidelity to the paper:
  - No class_weight="balanced" and no scale_pos_weight tricks: the paper
    handles imbalance only through resampling, and adding class weights on
    top of resampling double-counts the correction and changes the numbers.
  - The paper's MLP is a Keras network (2 hidden layers 32/16, ReLU, Adam,
    15 epochs, batch size 256, 15% validation split). Here the equivalent
    scikit-learn MLPClassifier is used (max_iter=15 epochs, batch_size=256,
    early_stopping with validation_fraction=0.15) so the whole pipeline
    runs with one library stack.

Outputs (written after every strategy, so partial progress is never lost):
  - pipeline_results.csv : one row per (strategy, classifier)
  - results.png          : grouped bar chart of F1 scores

Usage:
  pip install -r requirements.txt
  python fraud_detection_pipeline.py
  (creditcard.csv is downloaded automatically from Zenodo if missing;
   it is git-ignored because it exceeds GitHub's 100 MB file limit.)
"""

import warnings
warnings.filterwarnings("ignore")

import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

RANDOM_SEED = 42
TEST_SIZE = 0.25
TARGET_COL = "Class"
SCALE_COLS = ["Time", "Amount"]
HYBRID_FRAUD_RATIO = 0.025  # ~2.5% fraud in training data (paper sec. 3.3.3)

DATASET_URL = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"
DATASET_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RESULTS_CSV = Path(__file__).resolve().parent / "pipeline_results.csv"
RESULTS_PNG = Path(__file__).resolve().parent / "results.png"


# ---------------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2. Stratified split - test set stays imbalanced
# ---------------------------------------------------------------------------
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
    return X_train, X_test


# ---------------------------------------------------------------------------
# 3. Resampling strategies (training set ONLY - never the test set)
# ---------------------------------------------------------------------------
def apply_baseline(X_train, y_train):
    """No resampling - train on the original imbalanced training set."""
    print(f"  Baseline -> train: {len(X_train):,} samples, "
          f"fraud={int(y_train.sum())} ({y_train.mean() * 100:.3f}%)")
    return X_train, y_train


def apply_undersampling(X_train, y_train):
    """Random undersampling of the majority class to a 1:1 ratio."""
    rus = RandomUnderSampler(random_state=RANDOM_SEED)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    print(f"  Undersampling -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.1f}%)")
    return X_res, y_res


def apply_smote(X_train, y_train):
    """SMOTE oversampling of the minority class to a 1:1 ratio."""
    smote = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  SMOTE -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.1f}%)")
    return X_res, y_res


def apply_hybrid(X_train, y_train):
    """Hybrid (paper sec. 3.3.3 / 4.4): undersample the majority class to an
    intermediate level, then SMOTE the minority class up so fraud makes up
    ~2.5% of the training set.

    The paper specifies only the target ratio, not the absolute counts.
    The intermediate level is 100,000 majority samples: aggressive
    undersampling far below that (e.g. ~37k) was tested and discarded -
    it destroyed majority-class diversity and collapsed precision,
    especially for Random Forest and XGBoost."""
    n_fraud = int(y_train.sum())
    n_majority = len(y_train) - n_fraud

    n_majority_mid = min(n_majority, 100_000)
    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority_mid, 1: n_fraud},
        random_state=RANDOM_SEED,
    )
    X_under, y_under = rus.fit_resample(X_train, y_train)

    # fraud / majority = ratio / (1 - ratio)  =>  fraud share = ratio
    smote = SMOTE(
        sampling_strategy=HYBRID_FRAUD_RATIO / (1 - HYBRID_FRAUD_RATIO),
        random_state=RANDOM_SEED,
    )
    X_res, y_res = smote.fit_resample(X_under, y_under)
    print(f"  Hybrid -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.2f}%)")
    return X_res, y_res


RESAMPLING_FNS = {
    "Baseline": apply_baseline,
    "Undersampling": apply_undersampling,
    "SMOTE": apply_smote,
    "Hybrid": apply_hybrid,
}


# ---------------------------------------------------------------------------
# 4. Classifiers (fresh instances per strategy - see run_pipeline)
# ---------------------------------------------------------------------------
def get_classifiers() -> Dict[str, Any]:
    """Return a fresh set of the five classifiers from the paper."""
    clfs: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            batch_size=256,
            max_iter=15,               # 15 epochs, as in the paper
            early_stopping=True,
            validation_fraction=0.15,  # 15% validation split, as in the paper
            random_state=RANDOM_SEED,
        ),
    }
    if HAS_XGBOOST:
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1,
            eval_metric="logloss",
        )
    # Keep the paper's presentation order regardless of insertion order.
    order = ["Logistic Regression", "Random Forest", "XGBoost", "KNN", "MLP"]
    return {name: clfs[name] for name in order if name in clfs}


# ---------------------------------------------------------------------------
# 5. Evaluation on the original imbalanced test set (fraud class only)
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    return {
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
    }


def run_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = stratified_split(df)
    X_train, X_test = scale_features(X_train, X_test)

    results: List[Dict[str, Any]] = []

    for resample_name, resample_fn in RESAMPLING_FNS.items():
        print(f"\n{'=' * 60}\nResampling strategy: {resample_name}\n{'=' * 60}")
        X_res, y_res = resample_fn(X_train, y_train)

        # Fresh classifier instances for every strategy: reusing fitted
        # objects across strategies (e.g. re-setting XGBoost params) is a
        # common source of silently wrong numbers.
        for clf_name, clf in get_classifiers().items():
            print(f"  Training {clf_name} ...", end=" ", flush=True)
            clf.fit(X_res, y_res)
            m = evaluate_model(clf, X_test, y_test)
            print(f"done | P={m['precision']:.4f}, R={m['recall']:.4f}, "
                  f"F1={m['f1']:.4f}")
            results.append({
                "resampling": resample_name,
                "classifier": clf_name,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
            })

        # Save after each strategy so a crash never loses finished work.
        pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_results(results_df: pd.DataFrame, save_path: Path = RESULTS_PNG):
    plt.figure(figsize=(12, 6))
    sns.barplot(data=results_df, x="classifier", y="f1",
                hue="resampling", palette="Set2")
    plt.title("F1-Score for Fraud Class by Resampling Strategy and Classifier")
    plt.xlabel("Classifier")
    plt.ylabel("F1-Score (fraud class)")
    plt.ylim(0, 1)
    plt.legend(title="Resampling", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved plot to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Credit Card Fraud Detection Pipeline")
    print("Reproduction of Popova & Gardi, arXiv:2509.15044v1")
    print("=" * 60)

    df = load_dataset()
    results_df = run_pipeline(df)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY (Precision, Recall, F1 for fraud class,")
    print("all evaluated on the original imbalanced test set)")
    print("=" * 60)
    print(results_df.round(4).to_string(index=False))

    best = results_df.loc[results_df["f1"].idxmax()]
    print(f"\nBest F1-score: {best['f1']:.4f} - "
          f"{best['classifier']} with {best['resampling']} resampling")

    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved results to {RESULTS_CSV}")
    plot_results(results_df)


if __name__ == "__main__":
    main()
