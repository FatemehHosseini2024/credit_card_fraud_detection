"""Credit Card Fraud Detection Pipeline
====================================

Implements the pipeline from the provided diagram, based on the article
"Credit Card Fraud Detection" by Iva Popova & Hamza A. A. Gardi (arXiv:2509.15044v1).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_SEED = 42
TEST_SIZE = 0.25
TARGET_COL = "Class"
SCALE_COLS = ["Time", "Amount"]
HYBRID_FRAUD_RATIO = 0.025

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/xgboost-smote-detect-fraud/"
    "master/data/creditcard.csv"
)
DATASET_PATH = Path("creditcard.csv")


# ---------------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------------
def load_dataset(path: Path = DATASET_PATH, url: str = DATASET_URL) -> pd.DataFrame:
    """Download (if needed) and load the credit card fraud dataset."""
    if not path.exists():
        print(f"Downloading dataset from {url} ...")
        import urllib.request
        urllib.request.urlretrieve(url, path)
        print(f"Saved to {path}")
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]:,} transactions, {df.shape[1]} features")
    print(f"Fraud cases: {df[TARGET_COL].sum():,} ({df[TARGET_COL].mean()*100:.3f}%)")
    return df


# ---------------------------------------------------------------------------
# 2. Preprocessing — scale Amount and Time
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
    """Scale 'Amount' and 'Time' features. Returns scaled dataframe and the scaler."""
    df = df.copy()
    scaler = StandardScaler()
    df[SCALE_COLS] = scaler.fit_transform(df[SCALE_COLS])
    return df, scaler


# ---------------------------------------------------------------------------
# 3. Stratified split — test set stays imbalanced
# ---------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train/test with stratification. Test set remains imbalanced."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    print(f"\nTrain set: {len(X_train):,} samples, fraud={y_train.sum():,} ({y_train.mean()*100:.3f}%)")
    print(f"Test set : {len(X_test):,} samples, fraud={y_test.sum():,} ({y_test.mean()*100:.3f}%)")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. Resampling strategies (training set only)
# ---------------------------------------------------------------------------
def apply_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """No resampling — train on original imbalanced training set."""
    print(f"  Baseline -> train: {len(X_train):,} samples, fraud={int(y_train.sum())} ({y_train.mean()*100:.3f}%)")
    return X_train, y_train


def apply_undersampling(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Random undersampling to 1:1 class ratio."""
    rus = RandomUnderSampler(random_state=RANDOM_SEED)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    print(f"  Undersampling -> train: {len(X_res):,} samples, fraud={int(y_res.sum())} ({y_res.mean()*100:.1f}%)")
    return X_res, y_res


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """SMOTE oversampling to balance classes."""
    smote = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  SMOTE -> train: {len(X_res):,} samples, fraud={int(y_res.sum())} ({y_res.mean()*100:.1f}%)")
    return X_res, y_res


def apply_hybrid(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Hybrid: Undersampling followed by SMOTE.
    Targets ~2.5% fraud ratio in the training data (per the paper).
    
    Step 1: Undersample majority class to an intermediate level.
    Step 2: Apply SMOTE to bring fraud up to ~2.5% of total.
    """
    n_fraud_orig = int(y_train.sum())
    n_majority_orig = len(y_train) - n_fraud_orig

    # Step 1: Undersample majority to an intermediate level
    n_majority_intermediate = min(n_majority_orig, max(n_fraud_orig * 100, 10000))

    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority_intermediate, 1: n_fraud_orig},
        random_state=RANDOM_SEED
    )
    X_under, y_under = rus.fit_resample(X_train, y_train)

    # Step 2: SMOTE to achieve ~2.5% fraud ratio
    # fraud / (fraud + majority) = 0.025  =>  fraud/majority = 0.025/0.975
    smote_ratio = HYBRID_FRAUD_RATIO / (1 - HYBRID_FRAUD_RATIO)
    smote = SMOTE(sampling_strategy=smote_ratio, random_state=RANDOM_SEED)
    X_res, y_res = smote.fit_resample(X_under, y_under)

    print(f"  Hybrid -> train: {len(X_res):,} samples, fraud={int(y_res.sum())} ({y_res.mean()*100:.1f}%)")
    return X_res, y_res


RESAMPLING_FNS = {
    "Baseline": apply_baseline,
    "Undersampling": apply_undersampling,
    "SMOTE": apply_smote,
    "Hybrid": apply_hybrid,
}


# ---------------------------------------------------------------------------
# 5. Classifiers — no class_weight="balanced" (per correction #1)
# ---------------------------------------------------------------------------
def get_classifiers() -> Dict[str, Any]:
    """Return the five classifiers from the paper."""
    clfs = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, random_state=RANDOM_SEED,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=1
        ) if HAS_XGBOOST else None,
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=RANDOM_SEED,
            early_stopping=True,
            validation_fraction=0.15,
        ),
    }
    clfs = {k: v for k, v in clfs.items() if v is not None}
    return clfs


# ---------------------------------------------------------------------------
# 6. Evaluation on original imbalanced test set
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluate a trained model on the imbalanced test set, focusing on fraud class."""
    y_pred = model.predict(X_test)
    return {
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
    }


def run_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Execute the full pipeline and return a results DataFrame."""
    df_scaled, _ = preprocess(df)
    X_train, X_test, y_train, y_test = stratified_split(df_scaled)
    classifiers = get_classifiers()

    results: List[Dict[str, Any]] = []

    for resample_name, resample_fn in RESAMPLING_FNS.items():
        print(f"\n{'='*60}")
        print(f"Resampling strategy: {resample_name}")
        print(f"{'='*60}")

        X_res, y_res = resample_fn(X_train, y_train)

        for clf_name, clf in classifiers.items():
            print(f"  Training {clf_name} ...", end=" ")
            if clf_name == "XGBoost" and HAS_XGBOOST:
                neg_count = (y_res == 0).sum()
                pos_count = (y_res == 1).sum()
                clf.set_params(scale_pos_weight=neg_count / pos_count if pos_count > 0 else 1)

            clf.fit(X_res, y_res)
            metrics = evaluate_model(clf, X_test, y_test)
            print(f"done | P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")

            results.append({
                "resampling": resample_name,
                "classifier": clf_name,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })

    results_df = pd.DataFrame(results)
    return results_df


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_results(results_df: pd.DataFrame, save_path: Path = Path("results.png")):
    """Plot F1-score comparison across resampling strategies and classifiers."""
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=results_df,
        x="classifier",
        y="f1",
        hue="resampling",
        palette="Set2"
    )
    plt.title("F1-Score for Fraud Class by Resampling Strategy and Classifier")
    plt.xlabel("Classifier")
    plt.ylabel("F1-Score (fraud class)")
    plt.ylim(0, 1)
    plt.legend(title="Resampling", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nSaved plot to {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Credit Card Fraud Detection Pipeline")
    print("=" * 60)

    df = load_dataset()
    results_df = run_pipeline(df)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY (Precision, Recall, F1 for fraud class)")
    print("=" * 60)
    print(results_df.round(4).to_string(index=False))

    best = results_df.loc[results_df["f1"].idxmax()]
    print(f"\nBest F1-score: {best['f1']:.4f} — "
          f"{best['classifier']} with {best['resampling']} resampling")

    plot_results(results_df)
    results_df.to_csv("pipeline_results.csv", index=False)
    print("Saved results to pipeline_results.csv")


if __name__ == "__main__":
    main()