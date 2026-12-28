"""Model metrics, comparison table and charts."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)

from traffic_ml import config

BAR_COLOR = "#257de0"


def compute_metrics(y_true, predictions):
    macro = {"average": "macro", "zero_division": 0}
    recalls = recall_score(
        y_true, predictions, labels=config.SEVERITY_ORDER, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(precision_score(y_true, predictions, **macro)),
        "macro_recall": float(recall_score(y_true, predictions, **macro)),
        "macro_f1": float(f1_score(y_true, predictions, **macro)),
        "severe_recall": float(recalls[config.SEVERITY_ORDER.index("Severe")]),
        "fatal_recall": float(recalls[config.SEVERITY_ORDER.index("Fatal")]),
    }


def baseline_metrics(y_true):
    """Scores for always predicting the most common class."""
    return compute_metrics(y_true, np.full(len(y_true), "No Injury"))


def make_report(y_true, predictions):
    return classification_report(
        y_true, predictions, labels=config.SEVERITY_ORDER, digits=3, zero_division=0
    )


def compare_models(metrics_by_model):
    table = pd.DataFrame(metrics_by_model).T.sort_values("macro_f1", ascending=False)
    table.index.name = "model"
    return table


def save_confusion_matrix(name, y_true, predictions, path):
    fig = Figure(figsize=(6.5, 5.5))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, predictions, labels=config.SEVERITY_ORDER, normalize="true",
        values_format=".0%", cmap="Blues", colorbar=False, ax=ax,
    )
    title = name.replace("_", " ").title()
    ax.set_title(f"{title}: share of each actual class", loc="left", fontsize=12)
    ax.set_xlabel("Predicted severity")
    ax.set_ylabel("Actual severity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def save_comparison_chart(table, baseline_macro_f1, path):
    panels = [
        ("macro_f1", "Macro F1", "%.3f", f"Baseline: {baseline_macro_f1:.3f}"),
        ("severe_recall", "Severe crashes found", "{:.0%}", "Baseline: 0%"),
        ("fatal_recall", "Fatal crashes found", "{:.0%}", "Baseline: 0%"),
    ]
    data = table.iloc[::-1]
    names = [name.replace("_", " ").title() for name in data.index]

    fig = Figure(figsize=(12, 3.8))
    axes = fig.subplots(1, len(panels), sharey=True)
    for ax, (metric, title, label_format, baseline_text) in zip(axes, panels):
        bars = ax.barh(names, data[metric], color=BAR_COLOR, height=0.6)
        ax.bar_label(bars, fmt=label_format, padding=4)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(baseline_text)
        ax.set_xlim(0, max(data[metric].max() * 1.2, 0.01))
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
