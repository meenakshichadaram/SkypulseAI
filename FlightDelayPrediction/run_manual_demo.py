"""
run_manual_demo.py
===================
Interactive step-by-step PySpark script designed for manual execution
and report screenshots.
"""

import os
import sys

# Ensure clean Spark & Java environment on Windows
for _var in ("SPARK_HOME", "HADOOP_HOME"):
    if _var in os.environ:
        os.environ.pop(_var)

_java_candidates = [
    r"C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot",
    r"C:\Program Files\Microsoft\jdk-17.0.14.7-hotspot",
    r"C:\Program Files\Java\jdk-17",
    r"C:\Program Files\Java\jdk-11",
]
if not os.environ.get("JAVA_HOME"):
    for _cand in _java_candidates:
        if os.path.isdir(_cand):
            os.environ["JAVA_HOME"] = _cand
            break

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def main():
    print("=" * 70)
    print(">>> 1. INITIALIZING APACHE SPARK CLUSTER SESSION (local[*])")
    print("=" * 70)
    spark = (
        SparkSession.builder
        .appName("FlightDelayPrediction-ManualRun")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    print("Apache Spark Version:", spark.version)
    print("Execution Mode      : local[*] (All CPU Cores)")

    print("\n" + "=" * 70)
    print(">>> 2. INGESTING FLIGHT SCHEDULE DATASET (data/flights.csv)")
    print("=" * 70)
    df = spark.read.csv("data/flights.csv", header=True, inferSchema=True)
    print(f"Total Ingested Records: {df.count():,}")
    
    print("\n--- Spark DataFrame Schema ---")
    df.printSchema()

    print("\n--- Sample Ingested Records (First 5 Rows) ---")
    df.select(
        "flight_id", "airline", "origin", "destination",
        "weather_condition", "departure_hour", "delayed"
    ).show(5, truncate=False)

    print("\n" + "=" * 70)
    print(">>> 3. FEATURE ENGINEERING: StringIndexer & VectorAssembler")
    print("=" * 70)
    print("[INFO] Encoding categorical columns: airline, origin, destination, weather_condition")
    indexers = [
        StringIndexer(inputCol="airline", outputCol="airline_idx", handleInvalid="keep"),
        StringIndexer(inputCol="origin", outputCol="origin_idx", handleInvalid="keep"),
        StringIndexer(inputCol="destination", outputCol="dest_idx", handleInvalid="keep"),
        StringIndexer(inputCol="weather_condition", outputCol="weather_idx", handleInvalid="keep"),
    ]

    print("[INFO] Assembling feature vector (Preventing target leakage: departure_delay excluded)")
    feature_cols = [
        "airline_idx", "origin_idx", "dest_idx", "weather_idx",
        "temperature", "wind_speed", "precipitation", "departure_hour"
    ]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    print("\n" + "=" * 70)
    print(">>> 4. MODEL TRAINING: DecisionTreeClassifier via PySpark Pipeline")
    print("=" * 70)
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print(f"Training Partition Records: {train_df.count():,}")
    print(f"Held-Out Test Partition   : {test_df.count():,}")

    dt = DecisionTreeClassifier(
        labelCol="delayed",
        featuresCol="features",
        maxDepth=8,
        minInstancesPerNode=10,
        impurity="gini",
        seed=42
    )

    pipeline = Pipeline(stages=indexers + [assembler, dt])
    print("[INFO] Fitting PySpark Pipeline on training data...")
    model = pipeline.fit(train_df)
    print("[SUCCESS] Pipeline fitted successfully.")

    print("\n" + "=" * 70)
    print(">>> 5. MODEL EVALUATION & METRIC COMPUTATION (HELD-OUT TEST SET)")
    print("=" * 70)
    predictions = model.transform(test_df)

    evaluator = MulticlassClassificationEvaluator(labelCol="delayed", predictionCol="prediction")
    accuracy  = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
    f1        = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})
    precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
    recall    = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})

    print(f"Accuracy          : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"F1-Score          : {f1:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall   : {recall:.4f}")

    print("\n--- Binary Confusion Matrix Table ---")
    predictions.groupBy("delayed", "prediction").count().orderBy("delayed", "prediction").show()

    print("=" * 70)
    print(">>> 6. OPERATIONAL ALERT SIMULATION: FLIGHT RISK HIT-LIST")
    print("=" * 70)
    high_risk_flights = (
        predictions.filter(F.col("prediction") == 1.0)
        .select("flight_id", "airline", "origin", "destination", "weather_condition", "delayed")
        .limit(10)
    )
    high_risk_flights.show(truncate=False)

    spark.stop()
    print("\n[COMPLETED] Manual PySpark demonstration finished successfully.")


if __name__ == "__main__":
    main()
