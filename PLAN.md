# Credit Card Fraud Detection Pipeline — Implementation Plan

## Source Materials
- **Pipeline diagram**: `IMG_4285.png.jpeg` (in workspace)
- **Source article**: `2509.15044v1.pdf` (in workspace, arXiv:2509.15044v1 by Popova & Gardi)

## Pipeline Steps
1. **Load** ULB/Kaggle credit card dataset (284,807 transactions, 492 fraud cases, 0.173% fraud rate)
2. **Preprocess** — Scale `Amount` and `Time` features using `StandardScaler` (PCA features V1–V28 left unchanged)
3. **Stratified split** — 75/25 train/test, test set stays imbalanced
4. **Balance training set only** — Four strategies:
   - **Baseline** (no resampling, original imbalanced train set) — *added per correction #2*
   - **Undersampling** (1:1 class ratio)
   - **SMOTE** (synthetic fraud rows)
   - **Hybrid** (SMOTE + undersampling, target ~2.5% fraud ratio per paper section 3.3.3)
5. **Train five classifiers** — Logistic Regression, Random Forest, XGBoost, KNN (k=5), MLP (32-16 hidden units, ReLU, Adam)
6. **Evaluate on original imbalanced test set** — Precision, Recall, F1-score for fraud class (class 1)

## Key Design Decisions
| Aspect | Decision | Rationale |
|--------|----------|-----------|
| Class weight | Removed `class_weight="balanced"` from LR and RF | Correction #1 — not in paper, double-counts resampling |
| Resampling strategies | 4 (Baseline, Undersampling, SMOTE, Hybrid) | Correction #2 — Baseline added for main comparison |
| Hybrid ratio | Fixed at ~2.5% fraud in training | Per paper section 3.3.3; no ratio sweep |
| Random seed | 42 | Reproducibility |
| MLP architecture | (32, 16) hidden layers, ReLU, Adam, early stopping | Per paper section 3.5.5 |
| Evaluation metrics | Precision, Recall, F1 for class 1 | Accuracy is misleading on imbalanced data |

## Verification Criteria (per correction #3)
After running, verify:
- **Baseline Random Forest**: Precision ≈ 0.94 / Recall ≈ 0.79 / F1 ≈ 0.86 on imbalanced test set
- **Hybrid LR**: Recall raised to ≈ 0.78 (from ~0.63 baseline)
- **Hybrid MLP**: Recall raised to ≈ 0.81 (from ~0.66 baseline)
- If numbers are far off, stop and explain why

## Output Files
- `fraud_detection_pipeline.py` — Main implementation
- `pipeline_results.csv` — Results table
- `results.png` — F1-score comparison bar plot

## Status
✅ Plan created  
✅ Pipeline implemented  
✅ Run pipeline and verify results (full 284,807-row run, 2026-12-01)  
✅ Commit and push to GitHub (commit 052f700, 2026-12-01)