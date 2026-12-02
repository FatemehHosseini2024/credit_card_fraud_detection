"""Resampling strategies. Always applied to the TRAINING set only -
never to the test set.

No class_weight / scale_pos_weight anywhere: the paper handles
imbalance only through resampling, and adding class weights on top
double-counts the correction and changes the numbers.
"""

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from config import HYBRID_FRAUD_RATIO, MAJORITY_LEVEL, RANDOM_SEED


def apply_baseline(X_train, y_train):
    """No resampling - train on the original imbalanced training set."""
    print(f"  Baseline -> train: {len(X_train):,} samples, "
          f"fraud={int(y_train.sum())} ({y_train.mean() * 100:.3f}%)")
    return X_train, y_train


def apply_undersampling(X_train, y_train):
    """Random undersampling of the majority class to a 1:1 ratio."""
    rus = RandomUnderSampler(random_state=RANDOM_SEED)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    print(f"  Undersampling -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.1f}%)")
    return X_res, y_res


def apply_smote(X_train, y_train):
    """SMOTE oversampling of the minority class to a 1:1 ratio."""
    smote = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  SMOTE -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.1f}%)")
    return X_res, y_res


def apply_hybrid(X_train, y_train):
    """Hybrid (paper sec. 3.3.3 / 4.4): undersample the majority class to
    an intermediate level, then SMOTE the minority class up so fraud
    makes up ~2.5% of the training set.

    The paper specifies only the target ratio, not the absolute counts.
    The intermediate level is 100,000 majority samples: aggressive
    undersampling far below that (e.g. ~37k) was tested and discarded -
    it destroyed majority-class diversity and collapsed precision,
    especially for Random Forest and XGBoost."""
    n_fraud = int(y_train.sum())
    n_majority = len(y_train) - n_fraud

    n_majority_mid = min(n_majority, MAJORITY_LEVEL)
    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority_mid, 1: n_fraud},
        random_state=RANDOM_SEED,
    )
    X_under, y_under = rus.fit_resample(X_train, y_train)

    # fraud / majority = ratio / (1 - ratio)  =>  fraud share = ratio
    smote = SMOTE(
        sampling_strategy=HYBRID_FRAUD_RATIO / (1 - HYBRID_FRAUD_RATIO),
        random_state=RANDOM_SEED,
    )
    X_res, y_res = smote.fit_resample(X_under, y_under)
    print(f"  Hybrid -> train: {len(X_res):,} samples, "
          f"fraud={int(y_res.sum())} ({y_res.mean() * 100:.2f}%)")
    return X_res, y_res


RESAMPLING_FNS = {
    "Baseline": apply_baseline,
    "Undersampling": apply_undersampling,
    "SMOTE": apply_smote,
    "Hybrid": apply_hybrid,
}


def hybrid_at_ratio(X_train, y_train, ratio: float):
    """Hybrid at an arbitrary fraud ratio, main-pipeline order
    (undersample majority to MAJORITY_LEVEL first, then SMOTE).
    Used by the ratio sweep."""
    n_fraud = int(y_train.sum())
    n_majority = min(len(y_train) - n_fraud, MAJORITY_LEVEL)
    rus = RandomUnderSampler(
        sampling_strategy={0: n_majority, 1: n_fraud},
        random_state=RANDOM_SEED,
    )
    X_under, y_under = rus.fit_resample(X_train, y_train)
    if ratio <= y_under.mean():
        return X_under, y_under
    smote = SMOTE(
        sampling_strategy=ratio / (1 - ratio),
        random_state=RANDOM_SEED,
    )
    return smote.fit_resample(X_under, y_under)


def hybrid_paper_order(X_train, y_train, ratio: float):
    """Hybrid at an arbitrary fraud ratio, the paper's order
    (sec. 4.4): SMOTE first to the target fraud count, then random
    undersampling of the majority to MAJORITY_LEVEL.
    Used by the paper-exact experiments."""
    n_fraud_final = int(round(ratio / (1 - ratio) * MAJORITY_LEVEL))
    smote = SMOTE(sampling_strategy={1: n_fraud_final},
                  random_state=RANDOM_SEED)
    X_s, y_s = smote.fit_resample(X_train, y_train)
    rus = RandomUnderSampler(
        sampling_strategy={0: MAJORITY_LEVEL, 1: n_fraud_final},
        random_state=RANDOM_SEED)
    return rus.fit_resample(X_s, y_s)
