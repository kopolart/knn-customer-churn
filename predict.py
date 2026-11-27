"""Score new customers with the KNN churn model produced by ``train.py``.

Usage
-----
    python train.py                      # once, to build models/knn_churn.joblib
    python predict.py                    # score data/Customer_Transactions.csv
    python predict.py --data new_customers.csv --limit 20 --out predictions.csv

Rows are printed as a table with the predicted class and the churn probability.
If the input still contains the ``churned`` column, the script also reports the
accuracy and recall on those rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

DROP_COLUMNS = ("customer_id", "feedback_text", "last_purchase_date")
TARGET = "churned"


def prepare_features(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Apply the training-time encoding/scaling to an unseen batch."""
    data = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore")
    data = data.drop(columns=[TARGET], errors="ignore")

    encoder = artifact["gender_encoder"]
    unseen = sorted(set(data["gender"].astype(str)) - set(encoder.classes_))
    if unseen:
        raise ValueError(f"unknown gender value(s): {unseen}")
    data["gender"] = encoder.transform(data["gender"].astype(str))

    data = pd.get_dummies(data, columns=["country"], dtype=int)
    # Unknown countries become all-zero rows; missing training columns are
    # restored as zeros so the matrix always matches the fitted model.
    data = data.reindex(columns=artifact["feature_names"], fill_value=0)
    return artifact["scaler"].transform(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers with the KNN churn model.")
    parser.add_argument("--data", type=Path, default=Path("data/Customer_Transactions.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/knn_churn.joblib"))
    parser.add_argument("--limit", type=int, default=10, help="rows to print")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV of all predictions")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"{args.model} not found -- run `python train.py` first.")

    artifact = joblib.load(args.model)
    df = pd.read_csv(args.data)
    X = prepare_features(df, artifact)

    model = artifact["model"]
    probability = model.predict_proba(X)[:, 1]
    predicted = model.predict(X)

    scored = pd.DataFrame(
        {
            "customer_id": df.get("customer_id", pd.Series(range(1, len(df) + 1))),
            "churn_probability": probability.round(4),
            "predicted_churn": predicted,
        }
    )
    scored["risk"] = pd.cut(
        scored["churn_probability"],
        bins=[-0.01, 0.10, 0.30, 1.0],
        labels=["low", "medium", "high"],
    )

    print(scored.head(args.limit).to_string(index=False))
    print(f"\nscored {len(scored):,} customers -> {int(scored.predicted_churn.sum()):,} flagged as churn")

    if TARGET in df.columns:
        accuracy = float((predicted == df[TARGET].to_numpy()).mean())
        flagged = int((predicted == 1).sum())
        print(f"rows with labels: accuracy={accuracy:.4f}  flagged={flagged:,}")

    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()