"""Assets that train and save one model each."""
import hashlib

import dagster as dg
import joblib

from traffic_ml import config, models

GROUP = "model_training"
KINDS = {"python", "scikitlearn"}


class RandomForestConfig(dg.Config):
    """Random Forest settings that can be changed for a single run."""
    n_estimators: int = models.DEFAULT_PARAMS["random_forest"]["n_estimators"]
    max_depth: int = models.DEFAULT_PARAMS["random_forest"]["max_depth"]
    min_samples_leaf: int = models.DEFAULT_PARAMS["random_forest"]["min_samples_leaf"]


def train_and_save(name, prepared_features, **overrides):
    model = models.train_model(
        name,
        prepared_features["X_train"],
        prepared_features["y_train"],
        prepared_features["sample_weight"],
        **overrides,
    )
    path = config.OUTPUT_DIR / "models" / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)

    settings = {key: model.get_params()[key] for key in models.DEFAULT_PARAMS[name]}
    data_version = dg.DataVersion(hashlib.sha256(path.read_bytes()).hexdigest())
    return dg.Output(
        model, data_version=data_version, metadata={**settings, "saved_to": str(path)}
    )


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def decision_tree_model(prepared_features: dict):
    """Trained Decision Tree."""
    return train_and_save("decision_tree", prepared_features)


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def random_forest_model(prepared_features: dict, config: RandomForestConfig):
    """Trained Random Forest, with settings adjustable per run."""
    return train_and_save("random_forest", prepared_features, **config.model_dump())


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def logistic_regression_model(prepared_features: dict):
    """Trained Logistic Regression."""
    return train_and_save("logistic_regression", prepared_features)


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def gradient_boosting_model(prepared_features: dict):
    """Trained Histogram Gradient Boosting model."""
    return train_and_save("gradient_boosting", prepared_features)
