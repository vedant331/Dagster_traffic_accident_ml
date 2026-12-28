"""Assets that load, validate, split and encode the accident data."""
import hashlib

import dagster as dg
import pandas as pd

from traffic_ml import config, preprocessing

GROUP = "data_preparation"


@dg.asset(group_name=GROUP, code_version="1", kinds={"python", "pandas"})
def raw_accidents() -> dg.Output[pd.DataFrame]:
    """Accident records exactly as stored in the source file."""
    data = preprocessing.load_accidents(config.DATA_PATH)
    file_hash = hashlib.sha256(config.DATA_PATH.read_bytes()).hexdigest()
    return dg.Output(
        data,
        data_version=dg.DataVersion(file_hash),
        metadata={"rows": len(data), "columns": data.shape[1], "sha256": file_hash},
    )


@dg.asset(group_name=GROUP, code_version="1", kinds={"python", "pandas"})
def validated_accidents(raw_accidents: pd.DataFrame) -> dg.Output[pd.DataFrame]:
    """Accident records that passed every quality check."""
    data = preprocessing.validate_accidents(raw_accidents)
    class_counts = data[config.TARGET].value_counts().to_dict()
    return dg.Output(data, metadata={"rows": len(data), "class_counts": class_counts})


@dg.asset(group_name=GROUP, code_version="1", kinds={"python", "scikitlearn"})
def train_test_data(validated_accidents: pd.DataFrame) -> dg.Output[dict]:
    """Selected features and target, split 80/20 with equal class shares."""
    X_train, X_test, y_train, y_test = preprocessing.split_accidents(validated_accidents)
    return dg.Output(
        {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test},
        metadata={
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "features": config.FEATURES,
        },
    )


@dg.asset(group_name=GROUP, code_version="1", kinds={"python", "scikitlearn"})
def prepared_features(train_test_data: dict) -> dg.Output[dict]:
    """Encoded features and class weights, ready for model training."""
    preprocessor, X_train, X_test, sample_weight = preprocessing.prepare_features(
        train_test_data["X_train"], train_test_data["X_test"], train_test_data["y_train"]
    )
    return dg.Output(
        {
            "preprocessor": preprocessor,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": train_test_data["y_train"],
            "y_test": train_test_data["y_test"],
            "sample_weight": sample_weight,
        },
        metadata={"encoded_columns": X_train.shape[1], "train_rows": len(X_train)},
    )
