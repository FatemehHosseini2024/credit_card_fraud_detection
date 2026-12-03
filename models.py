"""The paper's five classifiers (scikit-learn implementations).

The paper's MLP is a Keras network; here the equivalent
MLPClassifier is used (same architecture: hidden layers 32/16,
ReLU, Adam, 15 epochs, batch size 256, 15% validation split).
"""

from typing import Any, Dict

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
