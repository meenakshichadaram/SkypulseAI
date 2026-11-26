# Viva Voce Examination Questions & Answers
## Flight Delay Prediction Using Apache Spark and Decision Tree Classification

---

### Q1: Why did you choose Apache Spark for this project instead of standard Scikit-Learn?
**Answer:**
Scikit-Learn executes in a single-node in-memory environment, which limits scalability when dealing with tens of millions of airline records. Apache Spark is a distributed computing framework capable of distributed memory management (Resilient Distributed Datasets / DataFrames). By building our model with PySpark MLlib, the same pipeline can effortlessly scale from a single developer machine (`local[*]`) to an enterprise multi-node cluster (on YARN or Kubernetes) without altering the algorithmic code.

---

### Q2: How did you prevent data leakage in your machine learning pipeline?
**Answer:**
Data leakage occurs when information from outside the training dataset is inadvertently used to create the model. In this project:
1. `departure_delay` (the exact delay in minutes) was explicitly removed from the feature set because it mathematically defines the target variable `delayed` ($\ge 15$ minutes). Using it would cause artificial 100% accuracy.
2. `flight_id` was excluded to prevent the model from memorizing unique identifiers.
3. The train/test split (80% train, 20% test) was partitioned using a fixed seed (`seed=42`), and the transformation pipeline was fit on training records and evaluated strictly on the unseen test set.

---

### Q3: What is the purpose of `StringIndexer` and `VectorAssembler` in PySpark MLlib?
**Answer:**
- **`StringIndexer`**: PySpark classification models require categorical variables to be indexed into numeric label indices ($0, 1, 2, \dots, N-1$). We applied `StringIndexer` on `airline`, `origin`, `destination`, and `weather_condition`. We also configured `handleInvalid="keep"` so unseen categories in production do not break the pipeline.
- **`VectorAssembler`**: Unlike Scikit-Learn which accepts 2D tabular arrays, PySpark ML algorithms expect features consolidated into a single vector column (`features`). `VectorAssembler` merges the numeric columns and indexed categorical columns into one unified feature vector per row.

---

### Q4: Why is F1-score more appropriate than accuracy for evaluating this model?
**Answer:**
In our dataset, flight delays are imbalanced: approximately 73% of flights are on-time, and only 27% are delayed. A naive classifier predicting "On-Time" for every single flight would achieve 73% accuracy while failing to detect any delayed flights. F1-score is the harmonic mean of Precision and Recall, providing a balanced assessment that penalizes both False Positives (unnecessary flight cancellations or warnings) and False Negatives (unpreparedness for delays).

---

### Q5: What do the four cells of your Confusion Matrix represent?
**Answer:**
On our test set of 1,921 flights:
- **True Negative (TN = 1,263):** Flights that were on-time and correctly predicted as on-time.
- **False Positive (FP = 111):** Flights that were on-time but incorrectly flagged as delayed (Type I error).
- **False Negative (FN = 395):** Flights that were delayed but mistakenly predicted as on-time (Type II error).
- **True Positive (TP = 152):** Flights that were delayed and correctly predicted as delayed.

---

### Q6: What does `local[*]` mean in your SparkSession configuration?
**Answer:**
`local[*]` instructs Apache Spark to run locally inside the current machine using all available logical CPU cores. While it does not represent a physical multi-node cluster, it runs Spark's distributed architecture locally using multiple worker threads, simulating cluster execution on a single computer.

---

### Q7: How does a Decision Tree make classification decisions?
**Answer:**
A Decision Tree recursively splits the feature space into orthogonal subsets using an impurity metric (such as Gini impurity or Information Gain/Entropy). At each node, it selects the feature and threshold that maximizes purity gain. During inference, a flight follows decision branches until reaching a leaf node that assigns the predicted class label. In our model, `weather_condition` and `wind_speed` contributed over 75% of the total split importance.

---

### Q8: What is lazy evaluation in Apache Spark?
**Answer:**
In Apache Spark, operations are divided into **Transformations** (e.g., `filter()`, `select()`, `withColumn()`) and **Actions** (e.g., `count()`, `collect()`, `show()`). Transformations are evaluated lazily; Spark records them in a Directed Acyclic Graph (DAG) of stages without immediately executing them. Computation only triggers when an Action is requested, enabling the Catalyst Optimizer to optimize the query plan across transformations.
