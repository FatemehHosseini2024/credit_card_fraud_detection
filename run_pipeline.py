"""Main pipeline - the clean reproduction.

Loads the ULB/Kaggle dataset, splits 75/25 stratified (test stays
imbalanced), scales Time/Amount (scaler fitted on train only), then
trains the paper's five classifiers under four resampling strategies
(Baseline, Undersampling, SMOTE, Hybrid at 2.5%) and evaluates every
model on the ORIGINAL imbalanced test set.

Outputs (saved after every strategy, so partial progress is kept):
  pipeline_results.csv, results.png

Usage:  python run_pipeline.py
"""

import warnings
warnings.filterwarnings("ignore")

from typing import Any, Dict, List

import pandas as pd

from config import PIPELINE_CSV, PIPELINE_PNG
from data import load_dataset, scale_features, stratified_split
from evaluate import evaluate_model, plot_results
from models import get_classifiers
from resampling import RESAMPLING_FNS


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
        pd.DataFrame(results).to_csv(PIPELINE_CSV, index=False)

    return pd.DataFrame(results)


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

    results_df.to_csv(PIPELINE_CSV, index=False)
    print(f"Saved results to {PIPELINE_CSV}")
    plot_results(results_df, PIPELINE_PNG)


if __name__ == "__main__":
    main()
