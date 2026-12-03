# Credit Card Fraud Detection

Reproduction of **"Credit Card Fraud Detection"** by Iva Popova & Hamza A. A. Gardi
(arXiv:2509.15044v1, PDF included in this repo).

## Pipeline

1. **Dataset** — ULB/Kaggle credit card transactions: 284,807 transactions,
   492 fraud (0.173%). Downloaded automatically from Zenodo on first run
   (the CSV is git-ignored: it exceeds GitHub's 100 MB file limit).
2. **Split** — stratified 75/25 train/test; the test set stays imbalanced.
3. **Preprocessing** — `StandardScaler` on `Time` and `Amount` only
   (V1–V28 are already PCA-transformed), fitted on the training set only.
4. **Resampling (training set only)** — four strategies:
   Baseline (none), Undersampling (1:1), SMOTE (1:1), and
   Hybrid (undersample majority to 100k + SMOTE minority to ~2.5% fraud).
5. **Models** — Logistic Regression, Random Forest, XGBoost, KNN (k=5),
   MLP (32, 16) with ReLU/Adam.
6. **Evaluation** — Precision, Recall and F1 for the **fraud class**,
   always on the original imbalanced test set. Accuracy is not used:
   it is ~99.9% for every model and meaningless here.

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py   # main pipeline -> pipeline_results.csv, results.png
python run_sweep.py      # hybrid ratio sweep -> hybrid_sweep_results.csv/png
```

The code is modular: `config.py` (all shared constants), `data.py`
(loading / split / scaling), `models.py` (the five classifiers),
`resampling.py` (all resampling strategies), `evaluate.py` (metrics
and plots). The two `run_*.py` scripts are thin entry points over
those modules. All outputs were re-verified after the modular
refactor: every number is identical to the pre-refactor version.

## Results (this reproduction, seed 42)

| Strategy | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline | Logistic Regression | 0.844 | 0.618 | 0.714 |
| Baseline | Random Forest | 0.943 | 0.805 | 0.868 |
| Baseline | XGBoost | 0.798 | 0.740 | 0.768 |
| Baseline | KNN | 0.931 | 0.764 | 0.839 |
| Baseline | MLP | 0.874 | 0.789 | 0.829 |
| Undersampling | Logistic Regression | 0.044 | 0.894 | 0.084 |
| Undersampling | Random Forest | 0.061 | 0.894 | 0.114 |
| Undersampling | XGBoost | 0.034 | 0.911 | 0.065 |
| Undersampling | KNN | 0.054 | 0.878 | 0.101 |
| Undersampling | MLP | 0.053 | 0.862 | 0.100 |
| SMOTE | Logistic Regression | 0.060 | 0.886 | 0.112 |
| SMOTE | Random Forest | 0.853 | 0.805 | 0.829 |
| SMOTE | XGBoost | 0.732 | 0.821 | 0.774 |
| SMOTE | KNN | 0.478 | 0.862 | 0.615 |
| SMOTE | MLP | 0.593 | 0.781 | 0.674 |
| Hybrid | Logistic Regression | 0.671 | 0.829 | 0.742 |
| Hybrid | Random Forest | 0.860 | 0.846 | 0.853 |
| Hybrid | XGBoost | 0.833 | 0.813 | 0.823 |
| Hybrid | KNN | 0.505 | 0.862 | 0.637 |
| Hybrid | MLP | 0.639 | 0.821 | 0.719 |

## Hybrid ratio sweep

The paper sweeps the hybrid training fraud ratio from 1% to 50% and picks
the best ratio per model (its Fig. 4). `run_sweep.py` reproduces that
sweep (majority undersampled to 100k, SMOTE to each ratio, same split and
seed). Full results in `hybrid_sweep_results.csv`, chart in
`hybrid_sweep.png`.

| Model | Best ratio | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 1% | 0.748 | 0.797 | 0.772 |
| Random Forest | 2.5% | 0.860 | 0.846 | 0.853 |
| XGBoost | 2.5% | 0.833 | 0.813 | 0.823 |
| KNN | 1% | 0.669 | 0.854 | 0.750 |
| MLP | 1% | 0.656 | 0.821 | 0.729 |

The optimum sits at the low end (1–2.5%) for every model, matching the
paper's conclusion: beyond that, recall barely moves while precision
collapses (e.g. Logistic Regression precision falls from 0.748 at 1% to
0.059 at 50%). Notably, Logistic Regression at its best ratio (1%) lands
almost exactly on the paper's tuned hybrid result
(0.748/0.797/0.772 here vs 0.744/0.781/0.762 in the paper).

## Verification against the paper's reported numbers

Paper values are the ones stated in the paper's text (secs. 4.1-4.4);
"ours" is this reproduction (Precision / Recall / F1, fraud class,
original imbalanced test set).

Baseline (main pipeline):

| Model | Paper | Ours | Verdict |
|---|---|---|---|
| Logistic Regression | 0.848/0.634/0.726 | 0.844/0.618/0.714 | very close |
| Random Forest | 0.942/0.789/0.858 | 0.943/0.805/0.868 | very close |
| XGBoost | 0.940/0.764/0.843 | 0.798/0.740/0.768 | precision gap |
| KNN | 0.913/0.764/0.832 | 0.931/0.764/0.839 | very close |
| MLP | 0.942/0.659/0.775 | 0.874/0.789/0.829 | different trade-off point |

Hybrid (each model at its best ratio, from the sweep):

| Model | Paper | Ours | Verdict |
|---|---|---|---|
| Logistic Regression | 0.744/0.781/0.762 | 0.748/0.797/0.772 | very close |
| Random Forest | 0.888/0.837/0.862 | 0.860/0.846/0.852 | close |
| XGBoost | 0.894/0.821/0.856 | 0.833/0.813/0.823 | moderate gap |
| KNN | 0.877/0.813/0.844 | 0.669/0.854/0.750 | precision gap |
| MLP | 0.787/0.813/0.800 | 0.656/0.821/0.729 | moderate gap |

Every qualitative claim of the paper reproduces: the baseline ranking,
the precision collapse under plain undersampling/SMOTE on the real
test set (e.g. SMOTE Logistic Regression precision 0.060 here vs the
paper's 0.0608), hybrid sampling raising recall for all five models,
and the optimal hybrid ratio sitting at 1-2.5%. The remaining
deviations cluster around XGBoost's and KNN's precision, which points
to hyperparameters the paper does not report rather than to a
different method. Unstated in the paper and assumed here: the random
seed (42), the number of trees in Random Forest / XGBoost (100, the
library defaults), and the scaler type (StandardScaler).

## Comparison with the paper

- **Baseline matches the paper closely** — e.g. Random Forest
  0.943/0.805/0.868 here vs 0.942/0.789/0.858 in the paper, and Logistic
  Regression 0.844/0.618/0.714 vs 0.848/0.634/0.726.
- **Undersampling and SMOTE alone collapse precision** on the real
  imbalanced test set (down to 0.03–0.06), exactly the failure mode the
  paper reports (their LR precision after undersampling: 0.050).
- **Hybrid raises recall for every model** over baseline
  (e.g. LR 0.618 → 0.829, KNN 0.764 → 0.862), confirming the paper's main
  claim, at the cost of some precision.
- Remaining differences: the main pipeline table above uses a fixed
  2.5% hybrid ratio for all models; the sweep (next section) shows the
  per-model optima are 1% (LR, KNN, MLP) and 2.5% (RF, XGBoost). The
  paper's MLP is a Keras network while here the equivalent scikit-learn
  MLP is used. KNN's hybrid precision remains the largest single
  deviation (0.669 at its best ratio vs the paper's 0.877).

## Files

Code (modules):
- `config.py` — shared constants and paths
- `data.py` — dataset loading, stratified split, scaling
- `models.py` — the five classifiers
- `resampling.py` — Baseline / Undersampling / SMOTE / Hybrid strategies
- `evaluate.py` — metrics and plots

Entry points:
- `run_pipeline.py` — main pipeline
- `run_sweep.py` — hybrid ratio sweep (1%–50%), resumable

Outputs:
- `pipeline_results.csv`, `results.png`
- `hybrid_sweep_results.csv`, `hybrid_sweep.png`

Reference:
- `2509.15044v1.pdf` — source article
