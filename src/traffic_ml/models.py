"""Model definitions and training."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from traffic_ml import config

MODEL_CLASSES = {
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "logistic_regression": LogisticRegression,
    "gradient_boosting": HistGradientBoostingClassifier,
}

DEFAULT_PARAMS = {
    "decision_tree": {"max_depth": 12, "min_samples_leaf": 50},
    "random_forest": {
        "n_estimators": 100, "max_depth": 16, "min_samples_leaf": 10, "n_jobs": -1,
    },
    "logistic_regression": {"max_iter": 1000},
    "gradient_boosting": {"max_iter": 100, "learning_rate": 0.1, "early_stopping": True},
}


def build_model(name, **overrides):
    """Create an untrained model, optionally replacing default settings."""
    params = {**DEFAULT_PARAMS[name], **overrides}
    return MODEL_CLASSES[name](random_state=config.RANDOM_STATE, **params)


def train_model(name, X_train, y_train, sample_weight, **overrides):
    model = build_model(name, **overrides)
    return model.fit(X_train, y_train, sample_weight=sample_weight)
