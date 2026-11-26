"""
src/data_processing.py
======================
Data loading, validation, and preprocessing module for the
Flight Delay Prediction project.

IMPORTANT: Uses a SYNTHETIC dataset for educational purposes only.
All airline, route, and weather data is simulated and does not
represent real-world observations.
"""

import os
import sys
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    FloatType, DoubleType, DateType
)


# ─── Constants ────────────────────────────────────────────────────────────────

REQUIRED_COLUMNS = [
    "flight_id", "flight_date", "airline", "origin", "destination",
    "temperature", "wind_speed", "precipitation", "weather_condition",
    "departure_hour", "departure_delay", "delayed"
]

CATEGORICAL_FEATURES = ["airline", "origin", "destination", "weather_condition"]

NUMERIC_FEATURES = ["temperature", "wind_speed", "precipitation", "departure_hour"]

TARGET_COLUMN = "delayed"

# Columns that must NEVER appear in the feature vector (leakage prevention)
LEAKAGE_COLUMNS = ["delayed", "departure_delay", "flight_id"]

VALID_WEATHER_CONDITIONS = {"Clear", "Rain", "Fog", "Storm", "Cloudy", "Haze"}

VALID_TARGET_VALUES = {0, 1}


# ─── SparkSession factory ─────────────────────────────────────────────────────

def create_spark_session(app_name: str = "FlightDelayPrediction") -> SparkSession:
    """
    Create and return a SparkSession configured for local execution.

    NOTE: 'local[*]' means Spark runs on this single machine using all
    available CPU cores.  This is NOT a multi-node cluster deployment.

    IMPORTANT: This function clears SPARK_HOME and HADOOP_HOME so that
    PySpark uses the bundled JARs in the venv rather than any system
    Spark installation (which might be a different version).

    Additionally, it ensures the Python interpreter used by Spark workers
    matches the active virtual‑environment interpreter.
    """
    import os as _os
    import sys as _sys

    # ── CRITICAL: Clear system SPARK_HOME so PySpark 3.5 uses its own JARs ──
    for _env_var in ("SPARK_HOME", "HADOOP_HOME"):
        if _env_var in _os.environ:
            _os.environ.pop(_env_var)

    # ── Set JAVA_HOME if not already configured ───────────────────────────────
    java_candidates = [
        r"C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot",
        r"C:\Program Files\Microsoft\jdk-17.0.14.7-hotspot",
        r"C:\Program Files\Java\jdk-17",
        r"C:\Program Files\Java\jdk-11",
    ]
    if not _os.environ.get("JAVA_HOME"):
        for candidate in java_candidates:
            if _os.path.isdir(candidate):
                _os.environ["JAVA_HOME"] = candidate
                break

    # ── Ensure Spark workers use the same Python interpreter ──
    # PySpark looks at PYSPARK_PYTHON (worker) and PYSPARK_DRIVER_PYTHON (driver).
    # Point both to the currently running interpreter (the venv python).
    _os.environ["PYSPARK_PYTHON"] = _sys.executable
    _os.environ["PYSPARK_DRIVER_PYTHON"] = _sys.executable

    from pyspark.sql import SparkSession
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 60)
    print(f"  Apache Spark version : {spark.version}")
    print(f"  Application name     : {spark.sparkContext.appName}")
    print(f"  Master               : {spark.sparkContext.master}")
    print("  NOTE: Running in LOCAL mode (single-machine simulation).")
    print("  This is NOT a multi-node cluster deployment.")
    print("=" * 60)
    return spark
    """
    Create and return a SparkSession configured for local execution.

    NOTE: 'local[*]' means Spark runs on this single machine using all
    available CPU cores.  This is NOT a multi-node cluster deployment.

    IMPORTANT: This function clears SPARK_HOME and HADOOP_HOME so that
    PySpark uses the bundled JARs in the venv rather than any system
    Spark installation (which might be a different version).
    """
    import os as _os

    # ── CRITICAL: Clear system SPARK_HOME so PySpark 3.5 uses its own JARs ──
    # If a different Spark version is installed system-wide (e.g. Spark 4.x),
    # PySpark 3.5 will fail with a constructor mismatch error.
    for _env_var in ("SPARK_HOME", "HADOOP_HOME"):
        if _env_var in _os.environ:
            _os.environ.pop(_env_var)

    # ── Set JAVA_HOME if not already configured ───────────────────────────────
    java_candidates = [
        r"C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot",
        r"C:\Program Files\Microsoft\jdk-17.0.14.7-hotspot",
        r"C:\Program Files\Java\jdk-17",
        r"C:\Program Files\Java\jdk-11",
    ]
    if not _os.environ.get("JAVA_HOME"):
        for candidate in java_candidates:
            if _os.path.isdir(candidate):
                _os.environ["JAVA_HOME"] = candidate
                break

    from pyspark.sql import SparkSession
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 60)
    print(f"  Apache Spark version : {spark.version}")
    print(f"  Application name     : {spark.sparkContext.appName}")
    print(f"  Master               : {spark.sparkContext.master}")
    print("  NOTE: Running in LOCAL mode (single-machine simulation).")
    print("  This is NOT a multi-node cluster deployment.")
    print("=" * 60)
    return spark


# ─── Schema definition ────────────────────────────────────────────────────────

def get_schema() -> StructType:
    """Return the explicit Spark schema for flights.csv."""
    return StructType([
        StructField("flight_id",       StringType(),  nullable=False),
        StructField("flight_date",     StringType(),  nullable=True),
        StructField("airline",         StringType(),  nullable=True),
        StructField("origin",          StringType(),  nullable=True),
        StructField("destination",     StringType(),  nullable=True),
        StructField("temperature",     DoubleType(),  nullable=True),
        StructField("wind_speed",      DoubleType(),  nullable=True),
        StructField("precipitation",   DoubleType(),  nullable=True),
        StructField("weather_condition", StringType(), nullable=True),
        StructField("departure_hour",  IntegerType(), nullable=True),
        StructField("departure_delay", DoubleType(),  nullable=True),
        StructField("delayed",         IntegerType(), nullable=False),
    ])


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data(spark: SparkSession, csv_path: str) -> DataFrame:
    """
    Load the flights CSV into a Spark DataFrame with an explicit schema.
    Validates the file exists and has the required columns.
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] Dataset not found at: {csv_path}")
        print("  Please run generate_dataset.py first, or place flights.csv")
        print("  in the data/ directory.")
        sys.exit(1)

    print(f"\n[INFO] Loading dataset from: {csv_path}")

    df = (
        spark.read
        .option("header", "true")
        .schema(get_schema())
        .csv(csv_path)
    )

    # Validate required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        print(f"[ERROR] Missing columns in dataset: {missing_cols}")
        print(f"  Found columns: {df.columns}")
        sys.exit(1)

    row_count = df.count()
    if row_count < 5000:
        print(f"[WARNING] Dataset has only {row_count} rows (expected > 5,000).")
    else:
        print(f"[INFO] Dataset loaded successfully: {row_count:,} records")

    return df


# ─── Validation ───────────────────────────────────────────────────────────────

def validate_data(df: DataFrame) -> DataFrame:
    """
    Perform comprehensive data validation and cleaning.
    Returns a cleaned DataFrame and prints a detailed validation report.
    """
    print("\n" + "=" * 60)
    print("  DATA VALIDATION REPORT")
    print("=" * 60)

    original_count = df.count()
    print(f"  Original record count : {original_count:,}")

    # 1. Print schema
    print("\n[INFO] Schema:")
    df.printSchema()

    # 2. Print sample records
    print("[INFO] Sample records (5 rows):")
    df.show(5, truncate=False)

    # 3. Check missing / null values
    print("[INFO] Null value counts per column:")
    null_counts = df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in df.columns
    ])
    null_counts.show()

    # 4. Drop rows with nulls in critical columns
    critical_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET_COLUMN]
    df_clean = df.dropna(subset=critical_cols)
    dropped_nulls = original_count - df_clean.count()
    if dropped_nulls > 0:
        print(f"[INFO] Dropped {dropped_nulls:,} rows with null values in critical columns.")

    # 5. Validate target label (must be 0 or 1)
    invalid_target = df_clean.filter(~F.col(TARGET_COLUMN).isin(0, 1))
    invalid_target_count = invalid_target.count()
    if invalid_target_count > 0:
        print(f"[WARNING] Found {invalid_target_count:,} rows with invalid target labels. Removing.")
        df_clean = df_clean.filter(F.col(TARGET_COLUMN).isin(0, 1))

    # 6. Validate numeric ranges (temperature: -50 to 60, wind: 0-200, precip: 0-500)
    df_clean = df_clean.filter(
        (F.col("temperature").between(-50, 60)) &
        (F.col("wind_speed").between(0, 200)) &
        (F.col("precipitation").between(0, 500)) &
        (F.col("departure_hour").between(0, 23))
    )
    dropped_range = original_count - dropped_nulls - df_clean.count()
    if dropped_range > 0:
        print(f"[INFO] Dropped {dropped_range:,} rows with out-of-range numeric values.")

    # 7. Check for duplicate flight IDs
    total = df_clean.count()
    distinct_ids = df_clean.select("flight_id").distinct().count()
    dup_count = total - distinct_ids
    if dup_count > 0:
        print(f"[WARNING] Found {dup_count:,} duplicate flight IDs. Keeping first occurrence.")
        from pyspark.sql.window import Window
        w = Window.partitionBy("flight_id").orderBy("flight_date")
        df_clean = (
            df_clean
            .withColumn("_rank", F.row_number().over(w))
            .filter(F.col("_rank") == 1)
            .drop("_rank")
        )

    # 8. Class distribution
    print("\n[INFO] Target class distribution:")
    df_clean.groupBy(TARGET_COLUMN).count().orderBy(TARGET_COLUMN).show()

    # 9. Categorical value summaries
    for col_name in CATEGORICAL_FEATURES:
        distinct_vals = df_clean.select(col_name).distinct().count()
        print(f"[INFO] '{col_name}' — {distinct_vals} distinct values")

    final_count = df_clean.count()
    print(f"\n[INFO] Validated record count : {final_count:,}")
    print("=" * 60)

    return df_clean


# ─── Main entry point (for standalone testing) ────────────────────────────────

def main():
    """Run data loading and validation as a standalone check."""
    # Resolve path relative to project root
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(script_dir, "data", "flights.csv")

    spark = create_spark_session("FlightDelayPrediction-DataProcessing")
    df = load_data(spark, csv_path)
    df_clean = validate_data(df)

    print(f"\n[DONE] Data processing complete. {df_clean.count():,} clean records ready.")
    spark.stop()


if __name__ == "__main__":
    main()
