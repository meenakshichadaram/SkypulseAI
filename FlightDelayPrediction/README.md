# Flight Delay Prediction Using Apache Spark and Decision Tree Classification

> **Academic Project — Cluster & Distributed Computing**  
> **Synthetic Dataset Disclosure:** This project utilizes an educational synthetic dataset generated to simulate domestic airline schedules and meteorological features. All records and statistical findings are strictly for academic demonstration and do not reflect real airline operational records.

---

## 1. Project Overview

Flight delays cause major financial losses and operational disruptions for airlines and passengers. This project demonstrates how large-scale flight data can be ingested, validated, feature-engineered, and classified using **Apache Spark MLlib (PySpark)**.

A **Decision Tree Classifier** pipeline is built to classify domestic flights as either **On-Time (0)** or **Delayed (1)** based on scheduled departure hour, route, carrier, and meteorological factors (wind speed, precipitation, temperature, and general weather condition).

### Faculty Requirements Fulfilled:
1. Load flight schedule dataset into Spark DataFrame with explicit schemas.
2. Encode categorical features (`airline`, `origin`, `destination`, `weather_condition`) using `StringIndexer`.
3. Assemble feature vectors using `VectorAssembler` while strictly preventing data leakage.
4. Train a Decision Tree classifier via PySpark ML Pipeline.
5. Classify flights as delayed or on-time on held-out test data (80/20 train-test split).
6. Evaluate the model with Accuracy, F1-Score, Precision, Recall, and a 2x2 Confusion Matrix.
7. Visualize delay trends across airlines, weather categories, and departure times.
8. Build an interactive Streamlit dashboard featuring exploratory analysis and interactive flight prediction.

---

## 2. Real Evaluation Results

The model was evaluated on a held-out test dataset of **1,921 flights** (from a total of 10,000 synthetic records):

| Metric | Value | Percentage |
| :--- | :--- | :--- |
| **Accuracy** | `0.7366` | **73.66%** |
| **F1-Score** | `0.7028` | **70.28%** |
| **Weighted Precision** | `0.7094` | **70.94%** |
| **Weighted Recall** | `0.7366` | **73.66%** |
| **Test Set Size** | 1,921 records | 20% held-out |
| **Training Set Size**| 8,079 records | 80% split |

### Confusion Matrix Breakdown (Positive Class = Delayed / 1):
* **True Negatives (TN):** `1,263` (Actual On-Time, Predicted On-Time)
* **False Positives (FP):** `111` (Actual On-Time, Predicted Delayed)
* **False Negatives (FN):** `395` (Actual Delayed, Predicted On-Time)
* **True Positives (TP):** `152` (Actual Delayed, Predicted Delayed)

---

## 3. Directory Structure

```text
FlightDelayPrediction/
├── data/
│   └── flights.csv              # Synthetic flight schedule & weather dataset (10,000 records)
├── src/
│   ├── __init__.py
│   ├── data_processing.py       # SparkSession setup, schema enforcement, data validation
│   ├── train_model.py           # ML Pipeline (StringIndexer, VectorAssembler, DecisionTreeClassifier)
│   ├── evaluate_model.py        # Test set evaluation, metrics calculation, report exports
│   └── predict.py               # Inference helper for single flight prediction
├── artifacts/
│   └── flight_delay_model/      # Persisted PySpark ML PipelineModel
├── reports/
│   ├── metrics.json             # Computed metrics saved in JSON format
│   ├── test_predictions.csv     # Predictions with actual vs predicted labels and probabilities
│   └── confusion_matrix.png     # Heatmap visualization of confusion matrix
├── dashboard.py                 # Multi-tab interactive Streamlit dashboard
├── generate_dataset.py          # Synthetic dataset generator (educational reproduction)
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation & execution guide
├── PROJECT_REPORT.md            # Detailed academic project report
└── VIVA_QUESTIONS.md            # Comprehensive viva voce question bank with answers
```

---

## 4. Setup & Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Java 11 or 17 (OpenJDK / Oracle JDK) configured in `JAVA_HOME`
- Apache Spark 3.5.3 (installed via PySpark)

### Step 1: Activate Virtual Environment
Open PowerShell and navigate to the project directory:
```powershell
Set-Location "C:\Users\meena\Downloads\flightpredictionproject_spark_dataset\FlightDelayPrediction"
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies (if not already installed)
```powershell
pip install -r requirements.txt
```

### Step 3: Run Model Training & Evaluation
To run the end-to-end evaluation, train the Decision Tree, and export reports:
```powershell
python -m src.evaluate_model
```
This generates:
- `reports/metrics.json`
- `reports/test_predictions.csv`
- `reports/confusion_matrix.png`

### Step 4: Launch the Streamlit Dashboard
```powershell
streamlit run dashboard.py
```
The browser will automatically open at `http://localhost:8501`.

---

## 5. Technology Stack
- **Big Data Processing:** Apache Spark 3.5.3 (PySpark)
- **Machine Learning:** PySpark MLlib (`Pipeline`, `StringIndexer`, `VectorAssembler`, `DecisionTreeClassifier`, `MulticlassClassificationEvaluator`)
- **Dashboard & UI:** Streamlit, Plotly Express, Plotly Graph Objects
- **Scientific Computing:** Pandas, NumPy, Matplotlib, Seaborn
