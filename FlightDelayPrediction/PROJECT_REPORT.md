# PROJECT REPORT: Flight Delay Prediction Using Apache Spark and Decision Tree Classification

**Degree / Course:** B.Tech / M.Tech Computer Science & Engineering (Cluster & Cloud Computing)  
**Project Topic:** Flight Delay Prediction Using Apache Spark MLlib  
**Execution Environment:** Apache Spark 3.5.3 (Local cluster simulation via `local[*]`), Python 3.12  
**Dataset Type:** Educational Synthetic Dataset (10,000 flight records)

---

## 1. Abstract
Flight punctuality is critical in commercial aviation. This project implements a scalable machine learning workflow leveraging Apache Spark to predict flight departure delays (defined as a departure delay $\ge$ 15 minutes). Using Spark DataFrames, StringIndexer, VectorAssembler, and a Decision Tree Classifier, our pipeline preprocesses flight schedule and meteorological data, trains a predictive classification model, and delivers a web-based dashboard for interactive analytics and real-time prediction. On a held-out test dataset of 1,921 flights, the model achieved an accuracy of **73.66%** and an F1-score of **0.7028**.

---

## 2. Problem Statement & Objectives
- **Objective:** Predict binary flight status ($0 = \text{On-Time}$, $1 = \text{Delayed}$) before departure using flight metadata, route details, and weather variables.
- **Key Challenges:** Handling categorical features with variable string lengths, preventing data leakage (excluding `departure_delay` and `flight_id` from model inputs), handling class imbalance (~27% delayed vs ~73% on-time), and achieving low-latency distributed processing.

---

## 3. Dataset Characteristics
The dataset `data/flights.csv` contains 10,000 synthesized flight instances with the following attributes:
- **Identifiers:** `flight_id`, `flight_date` (excluded from training to prevent memorization)
- **Categorical Features:** `airline` (6 carriers), `origin` (10 airports), `destination` (10 airports), `weather_condition` (Clear, Fog, Rain, Thunderstorm, Snow)
- **Numerical Features:** `temperature` (°C), `wind_speed` (km/h), `precipitation` (mm), `departure_hour` (0 to 23)
- **Target Variable:** `delayed` ($1$ if departure delay $\ge$ 15 min, $0$ otherwise)
- **Excluded Attribute:** `departure_delay` (excluded to prevent target leakage)

---

## 4. Methodology & Architecture

### 4.1 Apache Spark Ingestion & Validation
A local SparkSession was instantiated using:
```python
SparkSession.builder.appName("FlightDelayPrediction").master("local[*]").getOrCreate()
```
The dataset is loaded with explicit schema definitions. Data validation ensures no null values or negative numerical measurements exist.

### 4.2 Feature Pipeline
A PySpark ML `Pipeline` was constructed with the following stages:
1. `StringIndexer` for `airline` -> `airline_idx`
2. `StringIndexer` for `origin` -> `origin_idx`
3. `StringIndexer` for `destination` -> `dest_idx`
4. `StringIndexer` for `weather_condition` -> `weather_idx`
5. `VectorAssembler` combining all 4 indexed features and 4 numerical features into a single dense vector `features`.
6. `DecisionTreeClassifier` with `maxDepth=8`, `minInstancesPerNode=10`, `impurity='gini'`, `seed=42`.

---

## 5. Experimental Results & Performance Analysis

### 5.1 Metric Summary
- **Test Set Size:** 1,921 records (20% held-out test split)
- **Accuracy:** **73.66%**
- **F1-Score:** **0.7028**
- **Weighted Precision:** **0.7094**
- **Weighted Recall:** **0.7366**

### 5.2 Confusion Matrix
```
                    Predicted On-Time (0)    Predicted Delayed (1)
Actual On-Time (0)           1,263                     111
Actual Delayed (1)             395                     152
```

- **True Negative (TN):** 1,263 on-time flights correctly identified.
- **False Positive (FP):** 111 on-time flights falsely flagged as delayed.
- **False Negative (FN):** 395 delayed flights missed by the classifier.
- **True Positive (TP):** 152 delayed flights correctly anticipated.

### 5.3 Feature Importance
1. `weather_condition` (64.5%) - Primary driver for flight delays
2. `wind_speed` (11.7%)
3. `departure_hour` (5.8%)
4. `destination` (5.3%)
5. `origin` (5.1%)

---

## 6. Streamlit Dashboard Features
- **Overview:** High-level project KPIs, target class distribution, and architecture.
- **Dataset Exploration:** Interactive filters by carrier, route, and meteorological conditions.
- **Delay Analytics:** Delay frequency by airline, weather impact heatmaps, and peak hour distributions.
- **Model Evaluation:** Real-time metrics display, confusion matrix heatmap, and prediction probability distributions.
- **Live Flight Predictor:** Interactive flight planner allowing users to input route and weather conditions to receive instant on-time/delay likelihood predictions.

---

## 7. Conclusion & Future Enhancements
The project successfully fulfilled all mandatory faculty requirements for cluster computing using PySpark MLlib. Future extensions include distributed cluster deployment (YARN/Kubernetes), hyperparameter grid search (`CrossValidator`), and ensemble algorithms such as Random Forest and GBTClassifier.
