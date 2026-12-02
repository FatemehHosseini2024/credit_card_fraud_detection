"""Evaluation metrics and plots.

The headline metrics are Precision / Recall / F1 for the fraud class
(class 1) on the ORIGINAL imbalanced test set - the only evaluation
that reflects real-world performance on this data. full_metrics adds
Accuracy, which the paper also reports.
"""

from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)


def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    """Precision / Recall / F1 for the fraud class."""
    y_pred = model.predict(X_test)
    return {
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
    }


def full_metrics(y_true, y_pred) -> Dict[str, float]:
    """Accuracy + Precision / Recall / F1 (the paper's four metrics)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_results(results_df, save_path):
    """Grouped bar chart of F1 scores (main pipeline output)."""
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


def plot_sweep(df, save_path):
    """Sweep charts: (a) Precision & Recall vs ratio for Logistic
    Regression (the paper's Fig. 4), (b) F1 vs ratio for all models."""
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
    plt.savefig(save_path, dpi=150)
    print(f"Saved plot to {save_path}")
