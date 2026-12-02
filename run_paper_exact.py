"""Paper-exact replication.

Re-runs the experiments following the paper (Popova & Gardi,
arXiv:2509.15044v1) as literally as possible, including the parts the
main pipeline deliberately does differently:

  1. The MLP is a genuine Keras network (models.KerasMLP).
  2. Accuracy is reported alongside Precision / Recall / F1.
  3. Undersampling is built the paper's way (sec. 4.2, Table 1): the
     WHOLE dataset is undersampled to 984 rows (492 + 492) and only
     then split 75/25; models are evaluated on that balanced test set
     (paper Table 2) AND on the original test set (paper Table 3).
  4. SMOTE models are also evaluated on a balanced test set (paper
     Table 5). The paper does not state how that set was built; here
     SMOTE is applied to the test set alone, keeping train and test
     separate - a documented interpretation, not a hidden one.
  5. Hybrid uses the paper's order (sec. 4.4): SMOTE first, then
     undersampling, at each model's best ratio from the sweep.

What still cannot be made "exact", because the paper never states
it: the random seed (42), the number of trees in RF / XGBoost (100),
and the scaler type (StandardScaler). See the README.

Output: paper_exact_results.csv, saved after every model
(resumable).

Usage:  KERAS_BACKEND=jax python run_paper_exact.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split

from config import (MAJORITY_LEVEL, PAPER_EXACT_CSV, RANDOM_SEED,
                    SWEEP_CSV, TARGET_COL, TEST_SIZE)
from data import load_dataset, scale_with_train, stratified_split
from evaluate import full_metrics
from models import fresh_model, get_classifiers
from resampling import hybrid_paper_order

MODEL_NAMES = list(get_classifiers().keys())


def best_ratios() -> dict:
    sweep = pd.read_csv(SWEEP_CSV)
    out = {}
    for name, g in sweep.groupby("classifier"):
        out[name] = float(g.loc[g.f1.idxmax(), "ratio"])
    return out


class Runner:
    """Trains every model on one training set and evaluates on one or
    more test sets, saving each row immediately (resumable)."""

    def __init__(self):
        if PAPER_EXACT_CSV.exists():
            self.results = pd.read_csv(PAPER_EXACT_CSV)
            print(f"Resuming: {len(self.results)} rows already done")
        else:
            self.results = pd.DataFrame(columns=[
                "experiment", "eval_set", "classifier",
                "accuracy", "precision", "recall", "f1"])
        self.done = {(e, s, c) for e, s, c in zip(
            self.results.experiment, self.results.eval_set,
            self.results.classifier)}

    def add(self, experiment, eval_set, name, m):
        self.results = pd.concat([self.results, pd.DataFrame([{
            "experiment": experiment, "eval_set": eval_set,
            "classifier": name, **m}])], ignore_index=True)
        self.results.to_csv(PAPER_EXACT_CSV, index=False)
        self.done.add((experiment, eval_set, name))

    def run(self, experiment, X_tr, y_tr, eval_sets: dict, only=None):
        for name in MODEL_NAMES:
            if only is not None and name not in only:
                continue
            pending = [s for s in eval_sets
                       if (experiment, s, name) not in self.done]
            if not pending:
                print(f"  {name}: already done, skipping", flush=True)
                continue
            print(f"  Training {name} ...", flush=True)
            model = fresh_model(name, keras_mlp=True)
            model.fit(X_tr, y_tr)
            for eval_name in pending:
                X_ev, y_ev = eval_sets[eval_name]
                m = full_metrics(y_ev, model.predict(X_ev))
                print(f"    [{eval_name}] Acc={m['accuracy']:.4f} "
                      f"P={m['precision']:.4f} R={m['recall']:.4f} "
                      f"F1={m['f1']:.4f}", flush=True)
                self.add(experiment, eval_name, name, m)


def main():
    df = load_dataset()
    runner = Runner()

    # Main split (raw, unscaled) - the same split as the main pipeline.
    X_tr_raw, X_te_raw, y_tr_s, y_te_s = stratified_split(df)
    y_tr, y_te = y_tr_s.values, y_te_s.values
    X_train, X_test = scale_with_train(X_tr_raw, X_te_raw)

    # ---- 1. Baseline -------------------------------------------------
    print("\n=== Baseline (original train -> original test) ===", flush=True)
    runner.run("baseline", X_train, y_tr,
               {"original_test": (X_test, y_te)})

    # ---- 2. Undersampling, the paper's way ---------------------------
    print("\n=== Undersampling (whole dataset -> 984, then split) ===",
          flush=True)
    X_all = df.drop(columns=[TARGET_COL])
    y_all = df[TARGET_COL]
    rus = RandomUnderSampler(sampling_strategy={0: 492, 1: 492},
                             random_state=RANDOM_SEED)
    X_u, y_u = rus.fit_resample(X_all, y_all)
    Xu_tr, Xu_te, yu_tr, yu_te = train_test_split(
        X_u, y_u, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=y_u)
    Xu_train, Xu_bal_test, X_orig_test_u = scale_with_train(
        Xu_tr, Xu_te, X_te_raw)
    runner.run("undersampling", Xu_train, yu_tr.values,
               {"balanced_test": (Xu_bal_test, yu_te.values),
                "original_test": (X_orig_test_u, y_te)})

    # ---- 3. SMOTE ------------------------------------------------------
    print("\n=== SMOTE (train only) ===", flush=True)
    X_sm, y_sm = SMOTE(sampling_strategy=1.0,
                       random_state=RANDOM_SEED).fit_resample(X_train, y_tr)
    X_test_bal, y_test_bal = SMOTE(
        sampling_strategy=1.0, random_state=RANDOM_SEED).fit_resample(
            X_test, y_te)
    runner.run("smote", X_sm, y_sm,
               {"original_test": (X_test, y_te),
                "balanced_test": (X_test_bal, y_test_bal)})

    # ---- 4. Hybrid at each model's best ratio, paper order -------------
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
        runner.run("hybrid_best", X_h, y_h,
                   {"original_test": (X_test, y_te)}, only=names)

    print("\nPAPER-EXACT RUN DONE")
    print(runner.results.to_string(index=False))


if __name__ == "__main__":
    main()
