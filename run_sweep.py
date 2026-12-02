"""Hybrid ratio sweep (paper sec. 4.4).

The paper does not use one fixed hybrid ratio: it sweeps the
training-set fraud ratio from 1% to 50%, plots Precision/Recall
against the ratio (its Fig. 4, for Logistic Regression), and picks
the best ratio per model. This script runs that sweep with the main
pipeline's hybrid construction (majority undersampled to 100,000,
then SMOTE to the target ratio).

Outputs (saved after every single model, so an interrupted run
resumes where it stopped):
  hybrid_sweep_results.csv, hybrid_sweep.png

Usage:  python run_sweep.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from config import SWEEP_CSV, SWEEP_PNG, SWEEP_RATIOS
from data import load_dataset, scale_features, stratified_split
from evaluate import evaluate_model, plot_sweep
from models import get_classifiers
from resampling import hybrid_at_ratio


def load_done() -> pd.DataFrame:
    if SWEEP_CSV.exists():
        df = pd.read_csv(SWEEP_CSV)
        print(f"Resuming: {len(df)} (ratio, model) rows already done")
        return df
    return pd.DataFrame(
        columns=["ratio", "classifier", "precision", "recall", "f1"]
    )


def main():
    df = load_dataset()
    X_train, X_test, y_train, y_test = stratified_split(df)
    X_train, X_test = scale_features(X_train, X_test)

    results = load_done()
    done = {(round(r, 4), c) for r, c in zip(results.ratio, results.classifier)}

    for ratio in SWEEP_RATIOS:
        X_res, y_res = hybrid_at_ratio(X_train, y_train, ratio)
        print(f"\n=== Hybrid ratio {ratio * 100:.1f}% -> train: "
              f"{len(X_res):,} samples, fraud={int(y_res.sum()):,} "
              f"({y_res.mean() * 100:.2f}%) ===", flush=True)
        for clf_name, clf in get_classifiers().items():
            if (round(ratio, 4), clf_name) in done:
                print(f"  {clf_name}: already done, skipping", flush=True)
                continue
            print(f"  Training {clf_name} ...", end=" ", flush=True)
            clf.fit(X_res, y_res)
            m = evaluate_model(clf, X_test, y_test)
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
    plot_sweep(results, SWEEP_PNG)
    print("SWEEP DONE")


if __name__ == "__main__":
    main()
