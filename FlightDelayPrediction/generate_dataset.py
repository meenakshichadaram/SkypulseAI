"""
generate_dataset.py
===================
Generates a SYNTHETIC flight delay dataset with 10,000 records.

DISCLOSURE: All records are computer-generated. This dataset does NOT
represent real airline operations, real weather data, or real flight
schedules. It is intended solely for educational and demonstration purposes
in a college Cluster Computing project.

Usage:
    python generate_dataset.py
"""

import os
import random
import csv
from datetime import date, timedelta

# ─── Reproducible seed ────────────────────────────────────────────────────────
SEED        = 42
NUM_RECORDS = 10_000
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "data", "flights.csv")

random.seed(SEED)

# ─── Lookup tables ────────────────────────────────────────────────────────────
AIRLINES = ["Air India", "IndiGo", "Vistara", "SpiceJet", "GoAir", "Akasa Air"]

AIRPORTS = ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "COK", "AMD", "PNQ", "GOI"]

WEATHER_CONDITIONS = ["Clear", "Rain", "Fog", "Storm", "Cloudy", "Haze"]

WEATHER_BASE_DELAY = {
    "Clear":  0,
    "Cloudy": 5,
    "Haze":   8,
    "Fog":    20,
    "Rain":   25,
    "Storm":  45,
}

AIRLINE_RELIABILITY = {
    "Air India":  0.25,   # 25% base delay probability
    "IndiGo":     0.18,
    "Vistara":    0.20,
    "SpiceJet":   0.30,
    "GoAir":      0.28,
    "Akasa Air":  0.22,
}

START_DATE = date(2025, 1, 1)
END_DATE   = date(2025, 12, 31)
DATE_RANGE = (END_DATE - START_DATE).days


def random_date() -> str:
    delta = random.randint(0, DATE_RANGE)
    return (START_DATE + timedelta(days=delta)).strftime("%Y-%m-%d")


def generate_record(flight_id: int) -> dict:
    """Generate a single flight record with plausible simulated relationships."""
    airline  = random.choice(AIRLINES)
    origin   = random.choice(AIRPORTS)
    dest     = random.choice([a for a in AIRPORTS if a != origin])

    weather  = random.choice(WEATHER_CONDITIONS)
    temp     = round(random.uniform(15.0, 45.0), 1)
    wind     = round(random.uniform(0.0, 60.0), 1)
    precip   = round(random.uniform(0.0, 20.0) if weather in ("Rain", "Storm") else random.uniform(0.0, 2.0), 2)

    dep_hour = random.randint(0, 23)

    # Base delay influenced by weather and airline reliability
    base_delay = WEATHER_BASE_DELAY[weather]
    airline_factor = AIRLINE_RELIABILITY[airline]

    # Peak-hour effect (6-9 AM and 5-8 PM are busier)
    peak = 1 if dep_hour in range(6, 10) or dep_hour in range(17, 21) else 0

    delay_mean = base_delay + (airline_factor * 40) + (peak * 10)
    delay_mean += wind * 0.3 + precip * 0.5

    # Sample actual departure delay from a non-negative distribution
    departure_delay = max(0.0, round(random.gauss(delay_mean, 15), 1))

    # A flight is delayed if departure_delay >= 15 minutes
    delayed = 1 if departure_delay >= 15 else 0

    return {
        "flight_id":         f"FL{10000 + flight_id}",
        "flight_date":       random_date(),
        "airline":           airline,
        "origin":            origin,
        "destination":       dest,
        "temperature":       temp,
        "wind_speed":        wind,
        "precipitation":     precip,
        "weather_condition": weather,
        "departure_hour":    dep_hour,
        "departure_delay":   departure_delay,
        "delayed":           delayed,
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    if os.path.exists(OUTPUT_PATH):
        print(f"[INFO] Dataset already exists at {OUTPUT_PATH}. Skipping generation.")
        print("  Delete the file manually if you want to regenerate it.")
        return

    print(f"[INFO] Generating {NUM_RECORDS:,} synthetic flight records...")
    print("  DISCLOSURE: This is a SYNTHETIC dataset for educational use.")

    fieldnames = [
        "flight_id", "flight_date", "airline", "origin", "destination",
        "temperature", "wind_speed", "precipitation", "weather_condition",
        "departure_hour", "departure_delay", "delayed"
    ]

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, NUM_RECORDS + 1):
            writer.writerow(generate_record(i))

    print(f"[DONE] Dataset saved to: {OUTPUT_PATH}")
    print(f"  Records: {NUM_RECORDS:,}")
    print(f"  Columns: {fieldnames}")


if __name__ == "__main__":
    main()
