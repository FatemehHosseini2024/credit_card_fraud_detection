"""Hybrid Ratio Sweep
====================

Companion to fraud_detection_pipeline.py.

The paper (Popova & Gardi, arXiv:2509.15044v1, sec. 4.4) does not use one
fixed hybrid ratio: it sweeps the training-set fraud ratio from 1% to 50%,
plots Precision/Recall against the ratio (their Fig. 4, for Logistic
Regression), and picks the best ratio per model. The main pipeline uses a
single fixed ratio of 2.5%; this script runs the full sweep.

Method (identical to the main pipeline, only the ratio varies):
  - Same dataset, same stratified 75/25 split, seed 42.
  - Scaler fitted on the training set only; test set untouched.
  - Majority class undersampled once to 100,000 (the intermediate level
    used by the main pipeline's Hybrid), then for each target ratio the
    minority class is SMOTE-oversampled to that ratio.
  - Every model is evaluated on the ORIGINAL imbalanced test set,
    Precision / Recall / F1 for the fraud class.

Outputs:
  - hybrid_sweep_results.csv : one row per (ratio, classifier),
    written after every single model, so an interrupted run resumes
    where it stopped instead of starting over.
  - hybrid_sweep.png         : (a) Precision & Recall vs ratio for
    Logistic Regression (paper Fig. 4 style), (b) F1 vs ratio for
    all five models.

Usage:
  python hybrid_sweep.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

import fraud_detection_pipeline as fp

RATIOS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50]
MAJORITY_LEVEL = 100_000  # same intermediate level as the main pipeline

HERE = Path(__file__).resolve().parent
SWEEP_CSV = HERE / "hybrid_sweep_results.csv"
SWEEP_PNG = HERE / "hybrid_sweep.png"


def hybrid_at_ratio(X_train, y_train, ratio: float):
    """Undersample majority to MAJORITY_LEVEL, SMOTE fraud to `ratio`."""
    n_fraud = int(y_train.sum())
    n_majority = min(len(y_train) - n_fraud, MAJORITY_LEVEL)
    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority, 1: n_fraud},
        random_state=fp.RANDOM_SEED,
    )
    X_under, y_under = rus.fit_resample(X_train, y_train)
    if ratio <= y_under.mean():
        return X_under, y_under
    smote = SMOTE(
        sampling_strategy=ratio / (1 - ratio),
        random_state=fp.RANDOM_SEED,
    )
    return smote.fit_resample(X_under, y_under)


def load_done() -> pd.DataFrame:
    if SWEEP_CSV.exists():
        df = pd.read_csv(SWEEP_CSV)
        print(f"Resuming: {len(df)} (ratio, model) rows already done")
        return df
    return pd.DataFrame(
        columns=["ratio", "classifier", "precision", "recall", "f1"]
    )


def plot_sweep(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    lr = df[df.classifier == "Logistic Regression"].sort_values("ratio")
    axes[0].plot(lr.ratio * 100, lr.precision, marker="o", label="Precision")
    axes[0].plot(lr.ratio * 100, lr.recall, marker="s", label="Recall")
    axes[0].set_xlabel("Training fraud ratio (%)")
    axes[0].set_ylabel("Score on imbalanced test set")
    axes[0].set_title("Logistic Regression: Precision & Recall vs ratio")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for name, g in df.groupby("classifier"):
        g = g.sort_values("ratio")
        axes[1].plot(g.ratio * 100, g.f1, marker="o", label=name)
    axes[1].set_xlabel("Training fraud ratio (%)")
    axes[1].set_ylabel("F1 (fraud class)")
    axes[1].set_title("F1 vs ratio, all models")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(SWEEP_PNG, dpi=150)
    print(f"Saved plot to {SWEEP_PNG}")


def main():
    df = fp.load_dataset()
    X_train, X_test, y_train, y_test = fp.stratified_split(df)
    X_train, X_test = fp.scale_features(X_train, X_test)

    results = load_done()
    done = {(round(r, 4), c) for r, c in zip(results.ratio, results.classifier)}

    for ratio in RATIOS:
        X_res, y_res = hybrid_at_ratio(X_train, y_train, ratio)
        print(f"\n=== Hybrid ratio {ratio * 100:.1f}% -> train: "
              f"{len(X_res):,} samples, fraud={int(y_res.sum()):,} "
              f"({y_res.mean() * 100:.2f}%) ===", flush=True)
        for clf_name, clf in fp.get_classifiers().items():
            if (round(ratio, 4), clf_name) in done:
                print(f"  {clf_name}: already done, skipping", flush=True)
                continue
            print(f"  Training {clf_name} ...", end=" ", flush=True)
            clf.fit(X_res, y_res)
            m = fp.evaluate_model(clf, X_test, y_test)
            print(f"P={m['precision']:.4f}, R={m['recall']:.4f}, "
                  f"F1={m['f1']:.4f}", flush=True)
            results = pd.concat([results, pd.DataFrame([{
                "ratio": ratio, "classifier": clf_name, **m,
            }])], ignore_index=True)
            results.to_csv(SWEEP_CSV, index=False)

    results = results.sort_values(["classifier", "ratio"])
    print("\n" + "=" * 60)
    print("BEST RATIO PER MODEL (by F1 on the imbalanced test set)")
    print("=" * 60)
    for name, g in results.groupby("classifier"):
        best = g.loc[g.f1.idxmax()]
        print(f"{name:22s} best ratio {best.ratio * 100:5.1f}%  "
              f"P={best.precision:.4f}  R={best.recall:.4f}  F1={best.f1:.4f}")
    plot_sweep(results)
    print("SWEEP DONE")


if __name__ == "__main__":
    main()
