"""The paper's five classifiers.

get_classifiers() returns the scikit-learn set used by the main
pipeline and the sweep. KerasMLP is the genuine Keras network the
paper itself used, used by the paper-exact experiments.
"""

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from config import RANDOM_SEED

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_classifiers() -> Dict[str, Any]:
    """Return a fresh set of the five classifiers from the paper."""
    clfs: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            batch_size=256,
            max_iter=15,               # 15 epochs, as in the paper
            early_stopping=True,
            validation_fraction=0.15,  # 15% validation split, as in the paper
            random_state=RANDOM_SEED,
        ),
    }
    if HAS_XGBOOST:
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1,
            eval_metric="logloss",
        )
    # Keep the paper's presentation order regardless of insertion order.
    order = ["Logistic Regression", "Random Forest", "XGBoost", "KNN", "MLP"]
    return {name: clfs[name] for name in order if name in clfs}


class KerasMLP:
    """The paper's MLP (sec. 3.5) as an sklearn-style estimator:
    Input -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, sigmoid),
    Adam, binary cross-entropy, 15 epochs, batch size 256, 15%
    validation split. Works with any Keras 3 backend
    (KERAS_BACKEND=jax / tensorflow / torch)."""

    def fit(self, X, y):
        import keras
        keras.utils.set_random_seed(RANDOM_SEED)
        # Shuffle before fit: imblearn returns class-ordered rows, and
        # Keras validation_split takes the LAST 15% before any shuffling.
        # On the 1%-fraud hybrid set that tail contains every fraud row,
        # leaving zero fraud in the actual training portion and the
        # network collapses to all-negative (verified: F1 = 0 unshuffled).
        rng = np.random.RandomState(RANDOM_SEED)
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


def fresh_model(name: str, keras_mlp: bool = False):
    """One fresh, unfitted model by name. With keras_mlp=True the MLP
    is the Keras network instead of sklearn's MLPClassifier."""
    if name == "MLP" and keras_mlp:
        return KerasMLP()
    return get_classifiers()[name]
