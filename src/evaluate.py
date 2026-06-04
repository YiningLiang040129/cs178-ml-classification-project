from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from utils import FIGURES_DIR, TABLES_DIR, ensure_output_dirs


def evaluate_classifier(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    }


def classification_report_table(model, X_test, y_test) -> pd.DataFrame:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(report).transpose().reset_index(names="class")


def save_confusion_matrix(model, X_test, y_test, model_name: str) -> Path:
    ensure_output_dirs()
    y_pred = model.predict(X_test)
    labels = sorted(pd.Series(y_test).dropna().unique())
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()

    output_path = FIGURES_DIR / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def save_model_comparison(results: list[dict], filename: str = "model_comparison.csv") -> Path:
    ensure_output_dirs()
    output_path = TABLES_DIR / filename
    pd.DataFrame(results).sort_values("f1_weighted", ascending=False).to_csv(output_path, index=False)
    return output_path
