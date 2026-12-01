# Credit Card Fraud Detection

Reproduction of **"Credit Card Fraud Detection"** by Iva Popova & Hamza A. A. Gardi
(arXiv:2509.15044v1, PDF included in this repo), following the pipeline diagram
in `IMG_4285.png.jpeg`.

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
python fraud_detection_pipeline.py
```

Outputs: `pipeline_results.csv` (saved after each strategy) and `results.png`.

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
the best ratio per model (its Fig. 4). `hybrid_sweep.py` reproduces that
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

## Paper-exact replication

`paper_exact.py` re-runs the experiments following the paper as
literally as possible, including the parts the main pipeline does
differently on purpose. Full numbers in `paper_exact_results.csv`.

Differences from the main pipeline:

- **The MLP is a real Keras network** (paper sec. 3.5): Dense(32, ReLU)
  -> Dense(16, ReLU) -> sigmoid, Adam, 15 epochs, batch 256, 15%
  validation split. One implementation note: resampled training data
  is shuffled (seed 42) before the Keras fit, because imblearn returns
  class-ordered rows and Keras takes its validation split from the
  tail before shuffling — on the 1%-fraud hybrid set that tail holds
  every fraud row and the unshuffled network collapses to
  all-negative (F1 = 0, verified).
- **Accuracy is reported** next to Precision / Recall / F1.
- **Undersampling is built the paper's way** (sec. 4.2): the whole
  dataset is undersampled to 984 rows (492 + 492) and only then split
  75/25, and the models are evaluated on that balanced test set
  (paper Table 2) as well as on the original test set (paper Table 3).
- **SMOTE models are also evaluated on a balanced test set**
  (paper Table 5). The paper does not say how that set was built;
  here SMOTE is applied to the test set alone, keeping train and test
  separate — an interpretation, stated openly.
- **Hybrid order is the paper's**: SMOTE first, then undersampling,
  at each model's best ratio from the sweep.

Baseline, paper-exact (original test set):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9991 | 0.844 | 0.618 | 0.714 |
| Random Forest | 0.9996 | 0.943 | 0.805 | 0.868 |
| XGBoost | 0.9992 | 0.798 | 0.740 | 0.768 |
| KNN | 0.9995 | 0.931 | 0.764 | 0.839 |
| MLP (Keras) | 0.9994 | 0.839 | 0.805 | 0.822 |

Undersampling — balanced test vs original test (Precision/Recall/F1):

| Model | Balanced test | Original test |
|---|---|---|
| Logistic Regression | 0.959/0.943/0.951 | 0.038/0.902/0.073 |
| Random Forest | 0.959/0.943/0.951 | 0.057/0.992/0.107 |
| XGBoost | 0.975/0.943/0.959 | 0.053/0.992/0.100 |
| KNN | 0.975/0.951/0.963 | 0.053/0.911/0.099 |
| MLP (Keras) | 0.943/0.935/0.939 | 0.021/0.894/0.042 |

This reproduces the paper's central warning: the same models that look
excellent on the balanced test set (~0.95 F1) collapse on the real
distribution (precision 0.02–0.06).

SMOTE — balanced test vs original test (Precision/Recall/F1):

| Model | Balanced test | Original test |
|---|---|---|
| Logistic Regression | 0.973/0.880/0.924 | 0.060/0.886/0.112 |
| Random Forest | 1.000/0.840/0.913 | 0.853/0.805/0.828 |
| XGBoost | 0.999/0.860/0.925 | 0.732/0.821/0.774 |
| KNN | 0.998/0.883/0.937 | 0.477/0.862/0.614 |
| MLP (Keras) | 0.999/0.844/0.915 | 0.656/0.805/0.723 |

Hybrid at each model's best ratio, paper order (original test set):

| Model | Ratio | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 1% | 0.9991 | 0.731 | 0.797 | 0.763 |
| Random Forest | 2.5% | 0.9995 | 0.860 | 0.846 | 0.852 |
| XGBoost | 2.5% | 0.9994 | 0.813 | 0.813 | 0.813 |
| KNN | 1% | 0.9992 | 0.716 | 0.862 | 0.782 |
| MLP (Keras) | 1% | 0.9992 | 0.756 | 0.829 | 0.791 |

The paper's hybrid MLP recall (0.813) is closely matched (0.829), and
hybrid KNN improves over the main pipeline's version (F1 0.782 vs
0.637) thanks to the tuned ratio and the paper's resampling order.

What remains an assumption, because the paper never states it: the
random seed (42), the number of trees in Random Forest / XGBoost
(100, the library defaults), and the scaler type (StandardScaler).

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

- `fraud_detection_pipeline.py` — the full pipeline (single file)
- `pipeline_results.csv` — results table
- `results.png` — F1 comparison chart
- `hybrid_sweep.py` — hybrid ratio sweep (1%–50%), resumable
- `hybrid_sweep_results.csv` — sweep results table
- `hybrid_sweep.png` — Precision/Recall and F1 vs ratio charts
- `paper_exact.py` — paper-exact replication (Keras MLP, balanced-test
  evaluations, accuracy, paper's resampling order), resumable
- `paper_exact_results.csv` — paper-exact results table
- `PLAN.md` — implementation plan and design decisions
- `2509.15044v1.pdf` — source article
- `IMG_4285.png.jpeg` — pipeline diagram
