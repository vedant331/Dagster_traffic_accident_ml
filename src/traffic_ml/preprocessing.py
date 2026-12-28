"""Loading, validating, splitting and encoding the accident data."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from traffic_ml import config


def load_accidents(path):
    return pd.read_csv(path, parse_dates=["crash_date"])


def validate_accidents(data):
    """Raise ValueError if the data is not safe to train on."""
    required = config.FEATURES + [config.TARGET]
    missing_columns = sorted(set(required) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    problems = []
    if data[required].isna().any().any():
        problems.append("missing values in required columns")
    if data.duplicated().any():
        problems.append("duplicate rows")
    if set(data[config.TARGET]) != set(config.SEVERITY_ORDER):
        problems.append("unexpected severity classes")
    if problems:
        raise ValueError("Validation failed: " + "; ".join(problems))
    return data


def split_accidents(data):
    return train_test_split(
        data[config.FEATURES],
        data[config.TARGET],
        test_size=config.TEST_SIZE,
        stratify=data[config.TARGET],
        random_state=config.RANDOM_STATE,
    )


def add_cyclical_features(data):
    data = data.copy()
    for column, (start, period) in config.CYCLICAL_FEATURES.items():
        angle = 2 * np.pi * (data[column] - start) / period
        data[f"{column}_sin"] = np.sin(angle)
        data[f"{column}_cos"] = np.cos(angle)
    return data.drop(columns=list(config.CYCLICAL_FEATURES))


def build_preprocessor():
    cyclical_columns = [
        f"{column}_{part}" for column in config.CYCLICAL_FEATURES for part in ("sin", "cos")
    ]
    encoder = OneHotEncoder(
        min_frequency=config.MIN_CATEGORY_ROWS,
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
        dtype=np.float32,
    )
    return ColumnTransformer(
        [
            ("cat", encoder, config.CATEGORICAL_FEATURES),
            ("num", StandardScaler(), ["num_units"]),
            ("time", "passthrough", cyclical_columns),
        ],
        verbose_feature_names_out=False,
    )


def prepare_features(X_train, X_test, y_train):
    """Fit the preprocessor on training data only, then encode both sets."""
    preprocessor = build_preprocessor()
    X_train_ready = preprocessor.fit_transform(add_cyclical_features(X_train)).astype(np.float32)
    X_test_ready = preprocessor.transform(add_cyclical_features(X_test)).astype(np.float32)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    return preprocessor, X_train_ready, X_test_ready, sample_weight
