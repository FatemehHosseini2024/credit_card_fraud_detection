"""Paper-Exact Replication
=========================

Companion to fraud_detection_pipeline.py. The main pipeline is a clean,
methodologically strict reproduction; this script follows the paper
(Popova & Gardi, arXiv:2509.15044v1) as literally as possible, including
the parts the main pipeline deliberately does differently:

  1. The MLP is a genuine Keras network (the paper's framework):
     Input -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, sigmoid),
     Adam, binary cross-entropy, 15 epochs, batch size 256, and a 15%
     validation split taken from the training data (paper sec. 3.5).
     Run with KERAS_BACKEND=jax (or tensorflow) - the architecture and
     training protocol are backend-independent.

  2. Accuracy is reported alongside Precision / Recall / F1
     (the paper reports all four; formulas in its sec. 3.6).

  3. Undersampling experiment built the paper's way (its sec. 4.2,
     Table 1): the WHOLE dataset is undersampled to 984 rows
     (492 fraud + 492 non-fraud) and only then split 75/25, giving a
     balanced test set of 246 rows. The same models are ALSO evaluated
     on the original imbalanced test set (the paper's Table 3).

  4. SMOTE experiment (paper sec. 4.3): SMOTE is applied to the
     training set only (split first, test untouched), and models are
     evaluated on the original test set (paper Table 6) AND on a
     balanced test set (paper Table 5). The paper does not state how
     its balanced test set was built; here it is built by applying
     SMOTE to the test set alone, which keeps training data and test
     data separate. This interpretation is documented, not hidden.

  5. Hybrid experiment (paper sec. 4.4): order as in the paper -
     SMOTE FIRST, then undersampling of the majority - at each model's
     best ratio from hybrid_sweep.py (1% for LR / KNN / MLP, 2.5% for
     RF / XGBoost), evaluated on the original test set.

What still cannot be made "exact", because the paper never states it:
the random seed (42 used throughout), the number of trees in Random
Forest / XGBoost (100, the library defaults), and the scaler type
(StandardScaler). These assumptions are listed in the README.

Output: paper_exact_results.csv, written after every single model,
so an interrupted run resumes where it stopped.

Usage:
  KERAS_BACKEND=jax python paper_exact.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import fraud_detection_pipeline as fp

HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "paper_exact_results.csv"
SWEEP_CSV = HERE / "hybrid_sweep_results.csv"
SEED = fp.RANDOM_SEED
MAJORITY_LEVEL = 100_000


# ---------------------------------------------------------------- Keras MLP
class KerasMLP:
    """The paper's MLP (sec. 3.5) as an sklearn-style estimator."""

    def fit(self, X, y):
        import keras
        keras.utils.set_random_seed(SEED)
        # Shuffle before fit: imblearn returns class-ordered rows, and
        # Keras validation_split takes the LAST 15% before any shuffling.
        # On the 1%-fraud hybrid set that tail contains every fraud row,
        # leaving zero fraud in the actual training portion and the
        # network collapses to all-negative (verified: F1 = 0 unshuffled).
        rng = np.random.RandomState(SEED)
        idx = rng.permutation(len(X))
        X32 = np.asarray(X, dtype="float32")[idx]
        y32 = np.asarray(y, dtype="float32")[idx]
        self.model_ = keras.Sequential([
            keras.layers.Input((X32.shape[1],)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ])
        self.model_.compile(optimizer="adam", loss="binary_crossentropy")
        self.model_.fit(X32, y32, epochs=15, batch_size=256,
                        validation_split=0.15, verbose=0)
        return self

    def predict(self, X):
        proba = self.model_.predict(np.asarray(X, dtype="float32"),
                                     batch_size=4096, verbose=0).ravel()
        return (proba > 0.5).astype(int)


def get_models() -> dict:
    """The paper's five models; MLP is the Keras one, not sklearn's."""
    models = {k: v for k, v in fp.get_classifiers().items() if k != "MLP"}
    models["MLP"] = None  # placeholder, built fresh in run_one
    return models


def fresh_model(name):
    if name == "MLP":
        return KerasMLP()
    return fp.get_classifiers()[name]


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import precision_score, recall_score, f1_score
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# ---------------------------------------------------------------- resampling
def hybrid_paper_order(X_train, y_train, ratio: float):
    """Paper order: SMOTE first, then undersample the majority."""
    n_majority_final = MAJORITY_LEVEL
    n_fraud_final = int(round(ratio / (1 - ratio) * n_majority_final))
    smote = SMOTE(sampling_strategy={1: n_fraud_final}, random_state=SEED)
    X_s, y_s = smote.fit_resample(X_train, y_train)
    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority_final, 1: n_fraud_final},
        random_state=SEED)
    return rus.fit_resample(X_s, y_s)


def best_ratios() -> dict:
    sweep = pd.read_csv(SWEEP_CSV)
    out = {}
    for name, g in sweep.groupby("classifier"):
        out[name] = float(g.loc[g.f1.idxmax(), "ratio"])
    return out


# ---------------------------------------------------------------- runner
class Runner:
    def __init__(self):
        if OUT_CSV.exists():
            self.results = pd.read_csv(OUT_CSV)
            print(f"Resuming: {len(self.results)} rows already done")
        else:
            self.results = pd.DataFrame(columns=[
                "experiment", "eval_set", "classifier",
                "accuracy", "precision", "recall", "f1"])
        self.done = {(e, s, c) for e, s, c in zip(
            self.results.experiment, self.results.eval_set,
            self.results.classifier)}

    def run(self, experiment, X_tr, y_tr, eval_sets: dict):
        """Train every model on (X_tr, y_tr), evaluate on each eval set."""
        for name in get_models():
            pending = [s for s in eval_sets
                       if (experiment, s, name) not in self.done]
            if not pending:
                print(f"  {name}: already done, skipping", flush=True)
                continue
            print(f"  Training {name} ...", flush=True)
            model = fresh_model(name)
            model.fit(X_tr, y_tr)
            for eval_name in pending:
                X_ev, y_ev = eval_sets[eval_name]
                m = metrics(y_ev, model.predict(X_ev))
                print(f"    [{eval_name}] Acc={m['accuracy']:.4f} "
                      f"P={m['precision']:.4f} R={m['recall']:.4f} "
                      f"F1={m['f1']:.4f}", flush=True)
                self.results = pd.concat([self.results, pd.DataFrame([{
                    "experiment": experiment, "eval_set": eval_name,
                    "classifier": name, **m}])], ignore_index=True)
                self.results.to_csv(OUT_CSV, index=False)


def scale_pair(X_tr_raw, *others_raw):
    scaler = StandardScaler()
    scaler.fit(X_tr_raw[["Time", "Amount"]])
    out = []
    for X in (X_tr_raw, *others_raw):
        X = X.copy()
        X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
        out.append(X.values)
    return out


def main():
    df = fp.load_dataset()
    runner = Runner()

    # Main split (raw, unscaled) - same split as the main pipeline.
    X = df.drop(columns=[fp.TARGET_COL])
    y = df[fp.TARGET_COL]
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    y_tr, y_te = y_tr.values, y_te.values
    X_train, X_test = scale_pair(X_tr_raw, X_te_raw)

    # ---- 1. Baseline ------------------------------------------------
    print("\n=== Baseline (original train -> original test) ===", flush=True)
    runner.run("baseline", X_train, y_tr,
               {"original_test": (X_test, y_te)})

    # ---- 2. Undersampling, the paper's way --------------------------
    print("\n=== Undersampling (whole dataset -> 984, then split) ===",
          flush=True)
    rus = RandomUnderSampler(sampling_strategy={0: 492, 1: 492},
                             random_state=SEED)
    X_u, y_u = rus.fit_resample(X, y)
    Xu_tr, Xu_te, yu_tr, yu_te = train_test_split(
        X_u, y_u, test_size=0.25, random_state=SEED, stratify=y_u)
    Xu_train, Xu_bal_test, X_orig_test_u = scale_pair(Xu_tr, Xu_te, X_te_raw)
    runner.run("undersampling", Xu_train, yu_tr.values,
               {"balanced_test": (Xu_bal_test, yu_te.values),
                "original_test": (X_orig_test_u, y_te)})

    # ---- 3. SMOTE ----------------------------------------------------
    print("\n=== SMOTE (train only) ===", flush=True)
    smote = SMOTE(sampling_strategy=1.0, random_state=SEED)
    X_sm, y_sm = smote.fit_resample(X_train, y_tr)
    X_test_bal, y_test_bal = SMOTE(
        sampling_strategy=1.0, random_state=SEED).fit_resample(X_test, y_te)
    runner.run("smote", X_sm, y_sm,
               {"original_test": (X_test, y_te),
                "balanced_test": (X_test_bal, y_test_bal)})

    # ---- 4. Hybrid at each model's best ratio, paper order ----------
    ratios = best_ratios()
    print(f"\n=== Hybrid (paper order, best ratios: "
          f"{ {k: f'{v*100:.1f}%' for k, v in ratios.items()} }) ===",
          flush=True)
    by_ratio = {}
    for name, ratio in ratios.items():
        by_ratio.setdefault(ratio, []).append(name)
    for ratio, names in by_ratio.items():
        X_h, y_h = hybrid_paper_order(X_train, y_tr, ratio)
        print(f"  -- ratio {ratio*100:.1f}% for {names} "
              f"(train {len(X_h):,}) --", flush=True)
        # run only the models that use this ratio
        sub = Runner()
        sub.results, sub.done = runner.results, runner.done
        for name in names:
            if ("hybrid_best", "original_test", name) in sub.done:
                print(f"  {name}: already done, skipping", flush=True)
                continue
            print(f"  Training {name} ...", flush=True)
            model = fresh_model(name)
            model.fit(X_h, y_h)
            m = metrics(y_te, model.predict(X_test))
            print(f"    [original_test] Acc={m['accuracy']:.4f} "
                  f"P={m['precision']:.4f} R={m['recall']:.4f} "
                  f"F1={m['f1']:.4f}", flush=True)
            runner.results = pd.concat([runner.results, pd.DataFrame([{
                "experiment": "hybrid_best", "eval_set": "original_test",
                "classifier": name, **m}])], ignore_index=True)
            runner.results.to_csv(OUT_CSV, index=False)
            runner.done.add(("hybrid_best", "original_test", name))

    print("\nPAPER-EXACT RUN DONE")
    print(runner.results.to_string(index=False))


if __name__ == "__main__":
    main()
