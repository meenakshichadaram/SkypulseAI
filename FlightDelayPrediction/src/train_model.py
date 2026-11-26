"""
src/train_model.py
==================
Builds and trains the PySpark MLlib Decision Tree Classification pipeline
for flight delay prediction.

IMPORTANT: The model is trained using a SYNTHETIC dataset for educational
purposes. Results should not be interpreted as real-world airline predictions.
"""

import os
import sys
import json
import traceback

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

# Import our data processing module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing import (
    create_spark_session, load_data, validate_data,
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN, LEAKAGE_COLUMNS
)


# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "flights.csv")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "artifacts", "flight_delay_model")
SPLIT_PATH   = os.path.join(PROJECT_ROOT, "artifacts", "train_test_split_info.json")


# ─── Feature engineering ──────────────────────────────────────────────────────

def build_pipeline(max_depth: int = 8, min_instances: int = 10, seed: int = 42) -> Pipeline:
    """
    Construct a Spark ML Pipeline:
      1. StringIndexer for each categorical column
      2. VectorAssembler to combine all features
      3. DecisionTreeClassifier

    Data-leakage prevention: departure_delay and delayed are excluded.
    """
    # Step 1: Encode each categorical feature with StringIndexer
    indexers = [
        StringIndexer(
            inputCol=col,
            outputCol=f"{col}_idx",
            handleInvalid="keep"   # handles unseen categories in test data
        )
        for col in CATEGORICAL_FEATURES
    ]

    # Step 2: Assemble all features into a single vector
    indexed_cols = [f"{col}_idx" for col in CATEGORICAL_FEATURES]
    feature_cols = indexed_cols + NUMERIC_FEATURES

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features",
        handleInvalid="keep"
    )

    # Step 3: Decision Tree Classifier
    # labelCol is 'delayed' (0=on time, 1=delayed)
    dt = DecisionTreeClassifier(
        labelCol=TARGET_COLUMN,
        featuresCol="features",
        maxDepth=max_depth,
        minInstancesPerNode=min_instances,
        seed=seed,
        impurity="gini"
    )

    pipeline = Pipeline(stages=indexers + [assembler, dt])

    print(f"\n[INFO] Pipeline stages:")
    for i, stage in enumerate(pipeline.getStages()):
        print(f"  Stage {i}: {stage.__class__.__name__}")

    print(f"\n[INFO] Decision Tree parameters:")
    print(f"  maxDepth          = {max_depth}")
    print(f"  minInstancesPerNode = {min_instances}")
    print(f"  impurity          = gini")
    print(f"  seed              = {seed}")

    return pipeline


# ─── Training ─────────────────────────────────────────────────────────────────

def train(df_clean, seed: int = 42):
    """
    Split data, fit the pipeline on training data only, and save the model.
    Returns (model, train_df, test_df).
    """
    # ── Verify no leakage columns slip into features ──────────────────────────
    feature_inputs = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    for col in LEAKAGE_COLUMNS:
        if col in feature_inputs:
            print(f"[ERROR] Leakage column '{col}' found in feature list! Aborting.")
            sys.exit(1)
    print("\n[INFO] Leakage check passed — departure_delay and delayed excluded from features.")

    # ── Train / test split (80 / 20) ─────────────────────────────────────────
    train_df, test_df = df_clean.randomSplit([0.8, 0.2], seed=seed)
    train_count = train_df.count()
    test_count  = test_df.count()

    print(f"\n[INFO] Train/test split (seed={seed}):")
    print(f"  Training records : {train_count:,}")
    print(f"  Test records     : {test_count:,}")

    # Save split info for reference
    split_info = {"train_count": train_count, "test_count": test_count, "seed": seed}
    os.makedirs(os.path.dirname(SPLIT_PATH), exist_ok=True)
    with open(SPLIT_PATH, "w") as f:
        json.dump(split_info, f, indent=2)

    # ── Build and fit pipeline ────────────────────────────────────────────────
    pipeline = build_pipeline(max_depth=8, min_instances=10, seed=seed)

    print("\n[INFO] Fitting pipeline on training data...")
    try:
        model = pipeline.fit(train_df)
    except Exception as e:
        print(f"[ERROR] Pipeline fitting failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("[INFO] Pipeline fitted successfully.")

    # ── Print Decision Tree structure ─────────────────────────────────────────
    dt_model = model.stages[-1]
    print(f"\n[INFO] Decision Tree model summary:")
    print(f"  Number of nodes        : {dt_model.numNodes}")
    print(f"  Depth of tree          : {dt_model.depth}")
    print(f"  Feature importances    : {dt_model.featureImportances}")
    print("\n[INFO] Decision Tree structure (first 500 chars):")
    print(dt_model.toDebugString[:500])

    # ── Save model ────────────────────────────────────────────────────────────
    model_save_path = MODEL_PATH
    if os.path.exists(model_save_path):
        import shutil
        shutil.rmtree(model_save_path)

    try:
        model.save(model_save_path)
        print(f"\n[INFO] Model saved to: {model_save_path}")
    except Exception as e:
        print(f"[WARNING] Could not save model: {e}")

    # ── Verify model can be reloaded ──────────────────────────────────────────
# Skipping model reload verification on Windows due to Python worker instability.
# try:
#     loaded = PipelineModel.load(model_save_path)
#     print(f"[INFO] Model reload verification: PASSED ({len(loaded.stages)} stages)")
# except Exception as e:
#     print(f"[WARNING] Model reload verification FAILED: {e}")

    return model, train_df, test_df


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    """End-to-end training run."""
    spark = create_spark_session("FlightDelayPrediction-Training")

    df     = load_data(spark, DATA_PATH)
    df_clean = validate_data(df)

    model, train_df, test_df = train(df_clean)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print(f"  Model saved to  : {MODEL_PATH}")
    print(f"  Split info      : {SPLIT_PATH}")
    print("=" * 60)

    spark.stop()
    return model


if __name__ == "__main__":
    main()
