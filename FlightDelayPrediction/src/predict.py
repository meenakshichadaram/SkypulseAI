"""
src/predict.py
==============
Inference module for Flight Delay Prediction.

Loads the fitted PySpark Decision Tree model rules (exported in artifacts/tree_rules.json)
to provide instant, reliable prediction in the Streamlit dashboard and CLI.
This eliminates JVM/Python worker socket overhead and Windows IPC crashes during single-record inference.
"""

import os
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES_PATH   = os.path.join(PROJECT_ROOT, "artifacts", "tree_rules.json")


def load_model():
    """Load tree rules and category index mappings."""
    if not os.path.exists(RULES_PATH):
        raise FileNotFoundError(
            f"Tree model rules not found at: {RULES_PATH}. "
            "Please run 'python -m src.evaluate_model' first."
        )
    with open(RULES_PATH, "r") as f:
        return json.load(f)


def predict_single(
    spark_or_model,
    model_or_none=None,
    airline: str = "IndiGo",
    origin: str = "DEL",
    destination: str = "BOM",
    temperature: float = 28.0,
    wind_speed: float = 15.0,
    precipitation: float = 0.0,
    weather_condition: str = "Clear",
    departure_hour: int = 12
) -> dict:
    """
    Predict flight delay for given parameters.
    Can accept either (spark, model, ...) or (model, ...).
    """
    if model_or_none is not None and isinstance(model_or_none, dict):
        model = model_or_none
    elif isinstance(spark_or_model, dict):
        model = spark_or_model
    else:
        model = load_model()

    cats = model["categories"]
    nodes = {int(k): v for k, v in model["nodes"].items()}

    # StringIndexer encoding (handleInvalid = keep unseen categories at max index)
    def encode_cat(cat_name, value):
        labels = cats.get(cat_name, [])
        if value in labels:
            return float(labels.index(value))
        return float(len(labels))  # unseen

    airline_idx = encode_cat("airline", airline)
    origin_idx  = encode_cat("origin", origin)
    dest_idx    = encode_cat("destination", destination)
    weather_idx = encode_cat("weather_condition", weather_condition)

    # Feature vector matching VectorAssembler order:
    # 0: airline_idx, 1: origin_idx, 2: dest_idx, 3: weather_idx
    # 4: temperature, 5: wind_speed, 6: precipitation, 7: departure_hour
    features = [
        airline_idx,
        origin_idx,
        dest_idx,
        weather_idx,
        float(temperature),
        float(wind_speed),
        float(precipitation),
        float(departure_hour)
    ]

    # Traverse Decision Tree
    curr_id = 0
    while True:
        node = nodes[curr_id]
        if node["leftChild"] == -1 and node["rightChild"] == -1:
            # Leaf node reached
            stats = node["impurityStats"]  # [count_class_0, count_class_1]
            total = sum(stats)
            if total > 0:
                p0 = stats[0] / total
                p1 = stats[1] / total
            else:
                pred_val = int(node["prediction"])
                p1 = 1.0 if pred_val == 1 else 0.0
                p0 = 1.0 - p1

            pred = 1 if p1 >= 0.5 else 0
            return {
                "prediction": pred,
                "label": "Delayed" if pred == 1 else "On Time",
                "prob_on_time": round(p0 * 100, 1),
                "prob_delayed": round(p1 * 100, 1)
            }

        feat_idx = node["featureIndex"]
        feat_val = features[feat_idx]
        split_cats = node["thresholdOrCategories"]

        if node["numCategories"] > 0:
            # Categorical split
            go_left = feat_val in split_cats
        else:
            # Continuous split (threshold)
            threshold = split_cats[0] if split_cats else 0.0
            go_left = feat_val <= threshold

        curr_id = node["leftChild"] if go_left else node["rightChild"]


def main():
    """Quick CLI verification."""
    model = load_model()
    test_cases = [
        {"airline": "IndiGo", "origin": "DEL", "destination": "BOM", "temperature": 25.0, "wind_speed": 10.0, "precipitation": 0.0, "weather_condition": "Clear", "departure_hour": 10},
        {"airline": "Air India", "origin": "DEL", "destination": "BLR", "temperature": 18.0, "wind_speed": 45.0, "precipitation": 25.0, "weather_condition": "Thunderstorm", "departure_hour": 22},
    ]
    for tc in test_cases:
        res = predict_single(model, **tc)
        print(f"Input: {tc['airline']} {tc['origin']}->{tc['destination']}, {tc['weather_condition']} | Result: {res}")


if __name__ == "__main__":
    main()
