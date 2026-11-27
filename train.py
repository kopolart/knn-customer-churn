"""
Train and evaluate a K-Nearest Neighbors classifier for customer churn.

The script reproduces every step of the Colab notebook from the command line:
exploratory figures, feature encoding, a stratified train/test split, feature
standardisation (fitted on the training set only), a sweep over ``k``, the final
model and a full evaluation report -- confusion matrix, accuracy, precision,
recall, specificity and F1.

Usage
-----
    python train.py
    python train.py --k 21 --test-size 0.25
    python train.py --data data/Customer_Transactions.csv --no-figures

Artifacts are written to ``assets/`` (figures), ``reports/`` (metrics) and
``models/`` (the fitted scaler + model, consumed by ``predict.py``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET = "churned"
DROP_COLUMNS = ("customer_id", "feedback_text", "last_purchase_date")
FIG_DPI = 160

COLOR_RETAINED = "#4C78A8"
COLOR_CHURNED = "#E45756"
COLOR_ACCENT = "#54A24B"


def load_dataset(path: Path) -> pd.DataFrame:
    """Read the transactions CSV and fail loudly on an unexpected schema."""
    df = pd.read_csv(path)
    missing = {TARGET, *DROP_COLUMNS, "gender", "country"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """Turn raw transactions into a numeric feature matrix.

    Mirrors the notebook: drop high-cardinality/identifier columns, label-encode
    ``gender`` and one-hot encode ``country``. Nothing is fitted here, so the
    transformation stays leak-free when the encoder is reused at inference time.
    """
    data = df.drop(columns=list(DROP_COLUMNS))

    encoder = LabelEncoder()
    data["gender"] = encoder.fit_transform(data["gender"].astype(str))

    # ``get_dummies`` appends the country indicator columns at the end of the
    # frame; ``X`` therefore keeps a stable, reproducible column order.
    data = pd.get_dummies(data, columns=["country"], dtype=int)

    y = data[TARGET].astype(int)
    X = data.drop(columns=[TARGET])
    return X, y, encoder


def plot_class_balance(df: pd.DataFrame, outdir: Path) -> Path:
    """Horizontal bar chart of the (imbalanced) target distribution."""
    counts = df[TARGET].value_counts().sort_index()
    share = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars = ax.barh(
        ["Retained (0)", "Churned (1)"],
        counts.values,
        color=[COLOR_RETAINED, COLOR_CHURNED],
        height=0.55,
    )
    for bar, value, pct in zip(bars, counts.values, share.values):
        ax.text(
            value + counts.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}  ({pct:.1f}%)",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlim(0, counts.max() * 1.18)
    ax.set_xlabel("Customers")
    ax.set_title("Class balance: only 1 in 10 customers churned", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = outdir / "class_distribution.png"
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def sweep_k(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_test: np.ndarray,
    y_test: pd.Series,
    k_values: range,
) -> tuple[list[float], list[float]]:
    """Fit one model per ``k`` and record train/test accuracy."""
    train_acc, test_acc = [], []
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        train_acc.append(float(model.score(X_train, y_train)))
        test_acc.append(float(model.score(X_test, y_test)))
    return train_acc, test_acc


def plot_k_sweep(
    k_values: range,
    train_acc: list[float],
    test_acc: list[float],
    chosen_k: int,
    outdir: Path,
) -> Path:
    """Train vs. test accuracy across ``k`` with the chosen value highlighted."""
    ks = list(k_values)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(ks, train_acc, "o-", color=COLOR_ACCENT, linewidth=2, label="Train accuracy")
    ax.plot(ks, test_acc, "s-", color=COLOR_CHURNED, linewidth=2, label="Test accuracy")
    ax.axvline(chosen_k, color="#666666", linestyle=":", linewidth=1.4)
    ax.annotate(
        f"chosen k = {chosen_k}",
        xy=(chosen_k, 0.995),
        xytext=(chosen_k + 0.8, 0.995),
        fontsize=9,
        color="#444444",
        va="center",
    )
    ax.set_xlim(0, ks[-1] + 1)
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Choosing k: train and test accuracy", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = outdir / "k_sweep.png"
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: np.ndarray, outdir: Path) -> Path:
    """Two panels: raw counts, and the same matrix annotated TN/FP/FN/TP."""
    tn, fp, fn, tp = cm.ravel()
    counts = np.array([[f"{tn:,}", f"{fp:,}"], [f"{fn:,}", f"{tp:,}"]])
    labels = np.array([[f"TN = {tn:,}", f"FP = {fp:,}"], [f"FN = {fn:,}", f"TP = {tp:,}"]])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, data, title, bar in (
        (axes[0], counts, "Counts", True),
        (axes[1], labels, "TN / FP / FN / TP", False),
    ):
        sns.heatmap(
            cm,
            annot=data,
            fmt="",
            cmap="Blues",
            cbar=bar,
            ax=ax,
            xticklabels=["Predicted: retained", "Predicted: churned"],
            yticklabels=["Actual: retained", "Actual: churned"],
            annot_kws={"fontsize": 13, "fontweight": "bold"},
            linewidths=1.5,
            linecolor="white",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
    fig.tight_layout()
    path = outdir / "confusion_matrix.png"
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def plot_metrics(metrics: dict[str, float], k: int, outdir: Path) -> Path:
    """Bar chart of the five evaluation scores."""
    names = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score"]
    values = [metrics["accuracy"], metrics["precision"], metrics["recall"],
              metrics["specificity"], metrics["f1"]]
    colors = sns.color_palette("viridis", len(names))

    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    bars = ax.bar(names, values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"Evaluation metrics (k = {k})", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = outdir / "metrics.png"
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/Customer_Transactions.csv"))
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--k", type=int, default=5, help="neighbours used by the final model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib output")
    args = parser.parse_args()

    for directory in (args.reports, args.assets, args.models):
        directory.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    X, y, encoder = build_features(df)
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # Standardisation is fitted on the training split only: the test set must
    # never influence the scaler, otherwise the reported score is optimistic.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    k_values = range(1, 22, 2)
    train_acc, test_acc = sweep_k(X_train_s, y_train, X_test_s, y_test, k_values)
    best_k = list(k_values)[int(np.argmax(test_acc))]

    model = KNeighborsClassifier(n_neighbors=args.k)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    report = classification_report(
        y_test, y_pred, target_names=["Retained (0)", "Churned (1)"], zero_division=0
    )

    results = {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "churn_rate": float(y.mean()),
        },
        "split": {
            "test_size": args.test_size,
            "seed": args.seed,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "model": {
            "algorithm": "KNeighborsClassifier",
            "n_neighbors": args.k,
            "n_features": len(feature_names),
            "train_accuracy": float(model.score(X_train_s, y_train)),
        },
        "k_sweep": {
            "k_values": list(k_values),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "best_k": int(best_k),
            "best_k_accuracy": float(max(test_acc)),
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "metrics": metrics,
        "classification_report": report,
        "features": feature_names,
    }

    (args.reports / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.no_figures:
        plot_class_balance(df, args.assets)
        plot_k_sweep(k_values, train_acc, test_acc, args.k, args.assets)
        plot_confusion_matrix(cm, args.assets)
        plot_metrics(metrics, args.k, args.assets)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "gender_encoder": encoder,
            "feature_names": feature_names,
            "countries": sorted(df["country"].unique().tolist()),
        },
        args.models / "knn_churn.joblib",
    )

    print(f"rows={len(df):,}  features={len(feature_names)}  k={args.k}")
    print(f"train={len(X_train):,}  test={len(X_test):,}  test_size={args.test_size}")
    print(f"confusion matrix  TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")
    for name, value in metrics.items():
        print(f"{name:12s} {value:.4f}")
    print(f"best k on the sweep: {best_k} ({max(test_acc):.4f})")


if __name__ == "__main__":
    main()