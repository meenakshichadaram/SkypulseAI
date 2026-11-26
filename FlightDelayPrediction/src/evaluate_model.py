"""
src/evaluate_model.py
=====================
Loads the trained PySpark ML PipelineModel and evaluates it on the held-out
test set. Computes accuracy, precision, recall, F1-score, and confusion matrix.

Saves results to:
  reports/metrics.json
  reports/test_predictions.csv
  reports/confusion_matrix.png

IMPORTANT: Evaluation uses a SYNTHETIC dataset. Results are for educational
demonstration only and do not reflect real airline performance.
"""

import os
import sys
import json
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")                # non-interactive backend for Windows
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.sql import functions as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing import (
    create_spark_session, load_data, validate_data, TARGET_COLUMN
)


# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH       = os.path.join(PROJECT_ROOT, "data", "flights.csv")
MODEL_PATH      = os.path.join(PROJECT_ROOT, "artifacts", "flight_delay_model")
REPORTS_DIR     = os.path.join(PROJECT_ROOT, "reports")
METRICS_PATH    = os.path.join(REPORTS_DIR, "metrics.json")
PREDICTIONS_PATH = os.path.join(REPORTS_DIR, "test_predictions.csv")
CM_IMG_PATH     = os.path.join(REPORTS_DIR, "confusion_matrix.png")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def compute_confusion_matrix(predictions_df):
    """
    Compute the 2×2 binary confusion matrix from a Spark DataFrame.

    Matrix layout (rows = actual, columns = predicted):
        ┌───────────────────┬───────────────────┐
        │ TN (actual=0,     │ FP (actual=0,     │
        │  pred=0)          │  pred=1)          │
        ├───────────────────┼───────────────────┤
        │ FN (actual=1,     │ TP (actual=1,     │
        │  pred=0)          │  pred=1)          │
        └───────────────────┴───────────────────┘
    """
    cm_rows = (
        predictions_df
        .groupBy(TARGET_COLUMN, "prediction")
        .count()
        .collect()
    )

    cm = {"TN": 0, "FP": 0, "FN": 0, "TP": 0}
    for row in cm_rows:
        actual = int(row[TARGET_COLUMN])
        pred   = int(row["prediction"])
        count  = int(row["count"])
        if actual == 0 and pred == 0:
            cm["TN"] = count
        elif actual == 0 and pred == 1:
            cm["FP"] = count
        elif actual == 1 and pred == 0:
            cm["FN"] = count
        elif actual == 1 and pred == 1:
            cm["TP"] = count

    return cm


def plot_confusion_matrix(cm: dict, save_path: str):
    """Generate and save a confusion-matrix heatmap."""
    matrix = np.array([
        [cm["TN"], cm["FP"]],
        [cm["FN"], cm["TP"]]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted: On-Time (0)", "Predicted: Delayed (1)"],
        yticklabels=["Actual: On-Time (0)", "Actual: Delayed (1)"],
        ax=ax
    )
    ax.set_title("Confusion Matrix — Flight Delay Prediction\n(Synthetic Dataset)", fontsize=13)
    ax.set_ylabel("Actual Class", fontsize=11)
    ax.set_xlabel("Predicted Class", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix image saved to: {save_path}")


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(spark):
    """Load model, run predictions on test data, compute and save metrics."""

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── Load and prepare data ────────────────────────────────────────────────
    df = load_data(spark, DATA_PATH)
    df_clean = validate_data(df)

    # ── Train and obtain model and test split ────────────────────────────────
    from src.train_model import train
    print("[INFO] Training model anew for evaluation (uses same seed and split).")
    model, _, test_df = train(df_clean)  # train returns (model, train_df, test_df)
    print(f"[INFO] Model ready for evaluation (stages={len(model.stages)}).")

    test_count = test_df.count()
    print(f"\n[INFO] Test set size: {test_count:,} records")

    # Class distribution in test set
    print("[INFO] Test set class distribution:")
    test_df.groupBy(TARGET_COLUMN).count().orderBy(TARGET_COLUMN).show()

    # ── Generate predictions ──────────────────────────────────────────────────
    print("[INFO] Generating predictions on test set...")
    predictions = model.transform(test_df)

    # ── Metrics ───────────────────────────────────────────────────────────────
    evaluator_mc = MulticlassClassificationEvaluator(
        labelCol=TARGET_COLUMN, predictionCol="prediction"
    )

    accuracy  = evaluator_mc.evaluate(predictions, {evaluator_mc.metricName: "accuracy"})
    f1        = evaluator_mc.evaluate(predictions, {evaluator_mc.metricName: "f1"})
    precision = evaluator_mc.evaluate(predictions, {evaluator_mc.metricName: "weightedPrecision"})
    recall    = evaluator_mc.evaluate(predictions, {evaluator_mc.metricName: "weightedRecall"})

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = compute_confusion_matrix(predictions)

    # ── Class distribution in predictions ─────────────────────────────────────
    delayed_actual    = test_df.filter(F.col(TARGET_COLUMN) == 1).count()
    on_time_actual    = test_df.filter(F.col(TARGET_COLUMN) == 0).count()
    delayed_predicted = predictions.filter(F.col("prediction") == 1).count()
    on_time_predicted = predictions.filter(F.col("prediction") == 0).count()

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  EVALUATION METRICS")
    print("=" * 60)
    print(f"  Test records      : {test_count:,}")
    print(f"  Accuracy          : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  F1-score          : {f1:.4f}")
    print(f"  Precision         : {precision:.4f}")
    print(f"  Recall            : {recall:.4f}")
    print("\n  Confusion Matrix (rows=actual, columns=predicted):")
    print(f"            Pred 0  Pred 1")
    print(f"  Actual 0:  {cm['TN']:6d}  {cm['FP']:6d}   <- On-Time")
    print(f"  Actual 1:  {cm['FN']:6d}  {cm['TP']:6d}   <- Delayed")
    print(f"\n  TN={cm['TN']}, FP={cm['FP']}, FN={cm['FN']}, TP={cm['TP']}")
    total_cm = cm['TN'] + cm['FP'] + cm['FN'] + cm['TP']
    print(f"  CM total (should equal test count): {total_cm:,}")
    print("=" * 60)

    # ── Save metrics JSON ──────────────────────────────────────────────────────
    metrics = {
        "test_count": test_count,
        "accuracy":   round(accuracy, 6),
        "f1_score":   round(f1, 6),
        "precision":  round(precision, 6),
        "recall":     round(recall, 6),
        "confusion_matrix": cm,
        "class_distribution": {
            "actual_on_time": on_time_actual,
            "actual_delayed": delayed_actual,
            "predicted_on_time": on_time_predicted,
            "predicted_delayed": delayed_predicted
        },
        "dataset": "SYNTHETIC — for educational purposes only",
        "model": "Decision Tree (PySpark MLlib)",
        "split": "80% train / 20% test (seed=42)"
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved to: {METRICS_PATH}")

    # ── Save predictions CSV ───────────────────────────────────────────────────
    pred_export = (
        predictions
        .select(
            "flight_id",
            "flight_date",
            "airline",
            "origin",
            "destination",
            TARGET_COLUMN,
            "prediction",
            "probability"
        )
        .withColumnRenamed(TARGET_COLUMN, "actual_label")
        .withColumnRenamed("prediction", "predicted_label")
    )

    # Convert to pandas and extract probability without Python UDF worker
    pred_pandas = pred_export.toPandas()
    pred_pandas["prob_delayed"] = pred_pandas["probability"].apply(lambda v: float(v[1]) if v is not None else None)
    pred_pandas = pred_pandas.drop(columns=["probability"])
    pred_pandas.to_csv(PREDICTIONS_PATH, index=False)
    print(f"[INFO] Predictions saved to: {PREDICTIONS_PATH}")

    # ── Save confusion matrix image ────────────────────────────────────────────
    plot_confusion_matrix(cm, CM_IMG_PATH)

    return metrics


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    spark = create_spark_session("FlightDelayPrediction-Evaluation")
    metrics = evaluate(spark)
    print("\n[DONE] Evaluation complete.")
    spark.stop()
    return metrics


if __name__ == "__main__":
    main()
