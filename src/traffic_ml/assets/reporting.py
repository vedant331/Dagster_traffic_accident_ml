"""Assets that evaluate each model, compare them and save the results."""
import json

import dagster as dg
import joblib
import pandas as pd

from traffic_ml import config, evaluation

GROUP = "model_evaluation"
KINDS = {"python", "scikitlearn"}
EVALUATION_DIR = config.OUTPUT_DIR / "evaluation"


def evaluate_and_save(name, model, prepared_features):
    y_test = prepared_features["y_test"]
    predictions = model.predict(prepared_features["X_test"])
    metrics = evaluation.compute_metrics(y_test, predictions)
    report = evaluation.make_report(y_test, predictions)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    (EVALUATION_DIR / f"classification_report_{name}.txt").write_text(report)
    evaluation.save_confusion_matrix(
        name, y_test, predictions, EVALUATION_DIR / f"confusion_matrix_{name}.png"
    )
    return dg.Output(
        metrics,
        metadata={**metrics, "report": dg.MetadataValue.md(f"```\n{report}\n```")},
    )


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def decision_tree_evaluation(decision_tree_model, prepared_features: dict):
    """Test-set metrics for the Decision Tree."""
    return evaluate_and_save("decision_tree", decision_tree_model, prepared_features)


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def random_forest_evaluation(random_forest_model, prepared_features: dict):
    """Test-set metrics for the Random Forest."""
    return evaluate_and_save("random_forest", random_forest_model, prepared_features)


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def logistic_regression_evaluation(logistic_regression_model, prepared_features: dict):
    """Test-set metrics for Logistic Regression."""
    return evaluate_and_save("logistic_regression", logistic_regression_model, prepared_features)


@dg.asset(group_name=GROUP, code_version="1", kinds=KINDS)
def gradient_boosting_evaluation(gradient_boosting_model, prepared_features: dict):
    """Test-set metrics for Histogram Gradient Boosting."""
    return evaluate_and_save("gradient_boosting", gradient_boosting_model, prepared_features)


@dg.asset(group_name="final_results", code_version="1", kinds={"python", "pandas"})
def model_comparison(
    decision_tree_evaluation: dict,
    random_forest_evaluation: dict,
    logistic_regression_evaluation: dict,
    gradient_boosting_evaluation: dict,
) -> dg.Output[pd.DataFrame]:
    """All four models ranked by macro F1."""
    table = evaluation.compare_models({
        "decision_tree": decision_tree_evaluation,
        "random_forest": random_forest_evaluation,
        "logistic_regression": logistic_regression_evaluation,
        "gradient_boosting": gradient_boosting_evaluation,
    })
    return dg.Output(
        table,
        metadata={
            "best_model": table.index[0],
            "table": dg.MetadataValue.md(table.round(4).to_markdown()),
        },
    )


@dg.asset(group_name="final_results", code_version="1", kinds={"python"})
def final_outputs(model_comparison: pd.DataFrame, prepared_features: dict) -> dg.Output[dict]:
    """Saved comparison table, chart, preprocessor and best-model summary."""
    baseline = evaluation.baseline_metrics(prepared_features["y_test"])
    best_model = model_comparison.index[0]
    summary = {
        "best_model": best_model,
        "best_model_file": f"outputs/models/{best_model}.joblib",
        "metrics": model_comparison.loc[best_model].to_dict(),
        "baseline_macro_f1": baseline["macro_f1"],
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    model_comparison.to_csv(EVALUATION_DIR / "model_comparison.csv")
    evaluation.save_comparison_chart(
        model_comparison, baseline["macro_f1"], EVALUATION_DIR / "model_comparison.png"
    )
    (EVALUATION_DIR / "best_model.json").write_text(json.dumps(summary, indent=2))
    joblib.dump(
        prepared_features["preprocessor"],
        config.OUTPUT_DIR / "models" / "preprocessor.joblib",
        compress=3,
    )
    return dg.Output(
        summary,
        metadata={"best_model": best_model, "saved_to": str(EVALUATION_DIR)},
    )
