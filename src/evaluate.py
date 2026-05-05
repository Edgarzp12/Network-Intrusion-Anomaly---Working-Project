"""
evaluate.py
-----------
Computes and displays performance metrics for each trained model.

Why these metrics matter for anomaly detection
----------------------------------------------
Accuracy is misleading when classes are imbalanced (99% normal →
a model that always predicts normal gets 99% accuracy but catches
zero attacks).  We focus on:

  Precision  — of all samples flagged as anomalies, how many actually are?
               Low precision → too many false alarms.

  Recall     — of all real anomalies, how many did we catch?
               Low recall → attacks slip through undetected.

  F1-score   — harmonic mean of precision and recall; a single balanced
               number that penalises extremes in either direction.

  Confusion matrix — four-cell table showing true/false positives/negatives.
                     Essential for understanding the error pattern.

The module also generates and saves two plots per model:
  1. Score distribution — histogram of anomaly scores for normal vs attack
     samples.  Good separation → the model has learned something real.
  2. Confusion-matrix heatmap.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe in WSL / headless)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.train import TrainedModel

# Main entry point

def evaluate_all(
    models: list[TrainedModel],
    X: np.ndarray,
    y: pd.Series,
    reports_dir: str = "reports/figures",
) -> pd.DataFrame:
    """
    Evaluate every model and collect summary metrics into a DataFrame.

    Parameters
    ----------
    models      : List of TrainedModel objects from train.py.
    X           : Scaled feature matrix used for inference.
    y      : Ground-truth binary labels (+1 normal, -1 anomaly).
    reports_dir : Directory where plots are saved.

    Returns
    -------
    pd.DataFrame with one row per model and columns:
        Model | Precision | Recall | F1 | Train time (s)
    """
    os.makedirs(reports_dir, exist_ok=True)
    rows = []

    for m in models:
        print(f"\n{'='*56}")
        print(f"  {m.name}")
        print(f"{'='*56}")

        y_pred   = m.predict(X)
        scores   = m.decision_scores(X)

        _print_report(y, y_pred)
        _plot_score_distribution(scores, y, m.name, reports_dir)
        _plot_confusion_matrix(y, y_pred, m.name, reports_dir)

        rows.append({
            "Model":          m.name,
            "Precision":      precision_score(y, y_pred, pos_label=-1, zero_division=0),
            "Recall":         recall_score(y, y_pred, pos_label=-1, zero_division=0),
            "F1":             f1_score(y, y_pred, pos_label=-1, zero_division=0),
            "Train time (s)": round(m.train_time, 1),
        })

    summary = pd.DataFrame(rows).set_index("Model")
    _print_summary_table(summary)
    return summary


# Printing helpers

def _print_report(y: pd.Series, y_pred: np.ndarray) -> None:
    """
    sklearn's classification_report gives per-class precision, recall,
    and F1 in a neat table.  We label -1 as 'Anomaly' and +1 as 'Normal'.
    """
    print(classification_report(
        y, y_pred,
        labels=[-1, 1],
        target_names=["Anomaly (-1)", "Normal (+1)"],
        zero_division=0,
    ))

    cm = confusion_matrix(y, y_pred, labels=[-1, 1])
    # cm[0,0] = true anomalies caught   (TP for anomaly class)
    # cm[0,1] = anomalies missed        (FN)
    # cm[1,0] = normal flagged as attack (FP)
    # cm[1,1] = normal correctly passed  (TN)
    print("Confusion matrix  (rows = actual, cols = predicted):")
    print(f"                   Pred Anomaly  Pred Normal")
    print(f"  Actual Anomaly       {cm[0,0]:>6}       {cm[0,1]:>6}")
    print(f"  Actual Normal        {cm[1,0]:>6}       {cm[1,1]:>6}")


def _print_summary_table(summary: pd.DataFrame) -> None:
    print(f"\n{'='*56}")
    print("  Summary comparison")
    print(f"{'='*56}")
    print(summary.to_string(float_format="{:.3f}".format))

# Plotting helpers

def _safe_filename(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def _plot_score_distribution(
    scores: np.ndarray,
    y: pd.Series,
    model_name: str,
    reports_dir: str,
) -> None:
    """
    Histogram of anomaly scores split by true class.

    A well-trained model should show two clearly separated peaks:
    - Normal traffic → low score cluster on the left.
    - Attacks        → high score cluster on the right.

    Overlap between the peaks tells you where the model struggles.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    y_arr = np.array(y)

    ax.hist(scores[y_arr == 1],  bins=60, alpha=0.6, label="Normal (+1)",   color="#378ADD")
    ax.hist(scores[y_arr == -1], bins=60, alpha=0.6, label="Anomaly (-1)",  color="#D85A30")

    ax.set_xlabel("Anomaly score (higher = more suspicious)")
    ax.set_ylabel("Count")
    ax.set_title(f"{model_name} — score distribution")
    ax.legend()
    fig.tight_layout()

    path = os.path.join(reports_dir, f"{_safe_filename(model_name)}_scores.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved → {path}")


def _plot_confusion_matrix(
    y: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    reports_dir: str,
) -> None:
    """
    Heatmap of the 2×2 confusion matrix.

    Colour intensity encodes count, so a quick glance shows which
    quadrant dominates.  The ideal matrix is dark on the diagonal
    (top-left = caught anomalies, bottom-right = correct normals)
    and pale off-diagonal (missed attacks / false alarms).
    """
    cm = confusion_matrix(y, y_pred, labels=[-1, 1])
    labels = ["Anomaly (-1)", "Normal (+1)"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — confusion matrix")

    # Annotate each cell with its count
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]),
                    ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    path = os.path.join(reports_dir, f"{_safe_filename(model_name)}_confusion.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved → {path}")