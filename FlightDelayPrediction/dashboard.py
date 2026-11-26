"""
dashboard.py
============
Interactive Enterprise Flight Operations & Delay Prediction Analytics Platform.
Built with Apache Spark MLlib, PySpark Decision Tree Classification, Plotly, and Streamlit.
"""

import os
import sys

# Ensure clean Spark & Java environment on Windows before any PySpark imports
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

import json
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SkyPulse | Flight Delay Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH        = os.path.join(PROJECT_ROOT, "data", "flights.csv")
METRICS_PATH     = os.path.join(PROJECT_ROOT, "reports", "metrics.json")
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "reports", "test_predictions.csv")
CM_IMG_PATH      = os.path.join(PROJECT_ROOT, "reports", "confusion_matrix.png")
MODEL_PATH       = os.path.join(PROJECT_ROOT, "artifacts", "flight_delay_model")


# ─── Professional Corporate Styling ──────────────────────────────────────────

st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
    /* Global Typography & Palette */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Top Header Branding */
    .brand-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.25rem 0 1.5rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 2rem;
    }
    .brand-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: #f8fafc;
    }
    .brand-subtitle {
        font-size: 0.875rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    /* Metric Cards */
    .metric-card-pro {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card-pro:hover {
        border-color: rgba(99, 102, 241, 0.4);
        transform: translateY(-2px);
    }
    .metric-label-pro {
        font-size: 0.8125rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .metric-value-pro {
        font-size: 1.875rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-top: 0.5rem;
    }

    /* Discreet Collapsible Note Panel */
    .note-pill {
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 1.5rem;
        color: #cbd5e1;
        font-size: 0.875rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }

    /* Section Subheadings */
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: #e2e8f0;
        margin: 1.75rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    /* Sidebar Clean Styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    /* Streamlit Radios & Widgets */
    .stRadio [role="radiogroup"] {
        gap: 0.4rem;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data loaders (cached) ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_flight_data():
    """Load the flights CSV into a Pandas DataFrame."""
    if not os.path.exists(DATA_PATH):
        return None, "Dataset not found. Please verify data/flights.csv exists."
    try:
        df = pd.read_csv(DATA_PATH, parse_dates=["flight_date"])
        return df, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def load_metrics():
    """Load evaluation metrics from JSON."""
    if not os.path.exists(METRICS_PATH):
        return None, "Metrics not found. Run python -m src.evaluate_model first."
    try:
        with open(METRICS_PATH, "r") as f:
            return json.load(f), None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def load_predictions():
    """Load test-set predictions CSV."""
    if not os.path.exists(PREDICTIONS_PATH):
        return None, "Predictions not found. Run python -m src.evaluate_model first."
    try:
        return pd.read_csv(PREDICTIONS_PATH), None
    except Exception as e:
        return None, str(e)


# ─── Sidebar navigation ───────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 0 15px 0;">
        <div style="display: flex; align-items: center; gap: 10px;">
            <i class="fa-solid fa-plane-departure" style="font-size: 24px; color: #6366f1;"></i>
            <div>
                <h3 style="margin: 0; font-size: 18px; font-weight: 700; color: #f8fafc;">SkyPulse AI</h3>
                <span style="font-size: 11px; color: #64748b; letter-spacing: 0.05em; text-transform: uppercase;">Flight Delay Intelligence</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='margin: 10px 0 18px 0; border: none; border-top: 1px solid rgba(255,255,255,0.08);'/>", unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Dataset Explorer",
            "Delay Analytics",
            "Model Evaluation",
            "Flight Predictor"
        ],
        index=0
    )

    with st.expander("Technical Architecture Notes", expanded=False):
        st.markdown("""
        <div style="font-size: 12px; color: #94a3b8; line-height: 1.5;">
            • <strong>Engine:</strong> Apache Spark 3.5.3 (Local cluster)<br>
            • <strong>Pipeline:</strong> StringIndexer → VectorAssembler → DecisionTreeClassifier<br>
            • <strong>Target:</strong> Binary Delay (≥ 15 min)<br>
            • <strong>Leakage Guard:</strong> Actual delay minutes excluded
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin: 20px 0 15px 0; border: none; border-top: 1px solid rgba(255,255,255,0.08);'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size: 12px; color: #64748b; line-height: 1.6;">
        <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10b981; margin-right: 6px;"></span>
        Spark Engine Online (PySpark MLlib)
    </div>
    """, unsafe_allow_html=True)


# ─── Load data ────────────────────────────────────────────────────────────────

df, data_error = load_flight_data()
metrics, metrics_error = load_metrics()
predictions, pred_error = load_predictions()


# ═══════════════════════════════════════════════════════════════════════════════
# A. PROJECT OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.markdown("""
    <div class="brand-header">
        <div>
            <h1 class="brand-title"><i class="fa-solid fa-chart-line" style="color: #6366f1; margin-right: 10px;"></i>Flight Delay Operations Intelligence</h1>
            <div class="brand-subtitle">Scalable predictive modeling and root-cause analysis powered by Apache Spark & Decision Tree Classification</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("System Highlights & Operational Scope", expanded=False):
        st.markdown("""
        • **Distributed Ingestion:** High-throughput schedule ingestion via PySpark DataFrame API.<br>
        • **Multi-Factor Feature Pipeline:** Encodes carrier, route origins, destinations, and meteorological attributes.<br>
        • **Leakage-Free Validation:** Strict separation between operational features and departure delay ground truth.<br>
        • **Production Serving:** Zero-overhead tree traversal engine for real-time risk assessment.
        """, unsafe_allow_html=True)

    # ── KPI Metrics ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-gauge-high"></i>Operational & Pipeline Benchmarks</div>', unsafe_allow_html=True)

    if data_error:
        st.error(f"Could not load dataset: {data_error}")
    else:
        total      = len(df)
        delayed    = df["delayed"].sum()
        on_time    = total - delayed
        delay_pct  = (delayed / total * 100) if total > 0 else 0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Flight Records", f"{total:,}")
        with c2:
            st.metric("Delayed Departures", f"{delayed:,}")
        with c3:
            st.metric("On-Time Operations", f"{on_time:,}")
        with c4:
            st.metric("Overall Delay Rate", f"{delay_pct:.1f}%")

    if metrics_error:
        st.warning("Model metrics not loaded. Please ensure evaluate_model has finished.")
    else:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Test Accuracy", f"{metrics['accuracy']*100:.2f}%")
        with m2:
            st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
        with m3:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with m4:
            st.metric("Recall", f"{metrics['recall']:.4f}")

    # ── Architecture diagram ──────────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-network-wired"></i>End-to-End Pipeline Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
    ```text
    [ Flight Schedules & Weather Records ]
                     │
                     ▼
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │                      APACHE SPARK DISTRIBUTED ENGINE                         │
    │                                                                              │
    │  Data Processing Layer                                                       │
    │  ├─ Schema enforcement, missing-value imputation & type casting               │
    │  └─ Strict data leakage exclusion (departure_delay & flight_id dropped)      │
    │                                                                              │
    │  Feature Engineering Pipeline                                                │
    │  ├─ StringIndexer: Categorical encoding (airline, origin, destination, wx)   │
    │  └─ VectorAssembler: Merges numeric features & indexed dimensions            │
    │                                                                              │
    │  Machine Learning Classification                                             │
    │  ├─ DecisionTreeClassifier (maxDepth=8, minInstancesPerNode=10)             │
    │  └─ Held-out 80/20 train-test evaluation with MulticlassClassificationEvaluator│
    └──────────────────────────────────────────────────────────────────────────────┘
                     │
                     ▼
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │                  STREAMLIT INTELLIGENCE DASHBOARD PLATFORM                   │
    │     Real-time flight risk inference • Visual trends • Performance metrics   │
    └──────────────────────────────────────────────────────────────────────────────┘
    ```
    """)

    st.markdown('<div class="section-title"><i class="fa-solid fa-layer-group"></i>Technology Stack Details</div>', unsafe_allow_html=True)
    tech_data = {
        "Platform Component": ["Apache Spark", "PySpark MLlib", "Python Core", "Streamlit", "Plotly Engine", "Pandas"],
        "Deployment Specification": ["3.5.3 (Local cluster engine)", "StringIndexer, VectorAssembler, DecisionTreeClassifier", "3.12 64-bit", "1.40 Enterprise UI", "5.x Interactive charts", "2.x High-performance tabular analytics"],
        "Role": [
            "Distributed big data processing & transformation",
            "Machine learning model training & evaluation pipeline",
            "Core execution runtime",
            "Interactive analytics dashboard",
            "Interactive operational trend visualizations",
            "Data serialization and report generation"
        ]
    }
    st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# B. DATASET EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Dataset Explorer":
    st.markdown("""
    <div class="brand-header">
        <div>
            <h1 class="brand-title"><i class="fa-solid fa-database" style="color: #6366f1; margin-right: 10px;"></i>Dataset Ingestion & Exploration</h1>
            <div class="brand-subtitle">Interactive filtering, schema validation, and statistical analysis of ingested flight records</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if data_error:
        st.error(f"Cannot load dataset: {data_error}")
        st.stop()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Ingested Records", f"{len(df):,}")
    with col2:
        st.metric("Feature Dimensions", len(df.columns))
    with col3:
        null_total = int(df.isnull().sum().sum())
        st.metric("Missing Attribute Values", null_total)

    with st.expander("Schema Definition & Variable Types", expanded=False):
        schema_df = pd.DataFrame({
            "Field Name": df.dtypes.index,
            "Storage Type": df.dtypes.values.astype(str),
            "Sample Instance": [str(df[c].dropna().iloc[0]) if not df[c].dropna().empty else "N/A" for c in df.columns]
        })
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-sliders"></i>Data Query & Multi-Attribute Filters</div>', unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        airlines_list = ["All"] + sorted(df["airline"].dropna().unique().tolist())
        sel_airline = st.selectbox("Airline Carrier", airlines_list)
    with f2:
        origins_list = ["All"] + sorted(df["origin"].dropna().unique().tolist())
        sel_origin = st.selectbox("Origin Hub", origins_list)
    with f3:
        dest_list = ["All"] + sorted(df["destination"].dropna().unique().tolist())
        sel_dest = st.selectbox("Destination Hub", dest_list)
    with f4:
        wx_list = ["All"] + sorted(df["weather_condition"].dropna().unique().tolist())
        sel_weather = st.selectbox("Weather Profile", wx_list)

    f5, f6 = st.columns(2)
    with f5:
        delay_filter = st.selectbox("Flight Status", ["All", "Delayed (1)", "On-Time (0)"])
    with f6:
        if pd.api.types.is_datetime64_any_dtype(df["flight_date"]):
            min_date = df["flight_date"].min().date()
            max_date = df["flight_date"].max().date()
            date_range = st.date_input("Schedule Window", value=(min_date, max_date),
                                       min_value=min_date, max_value=max_date)
        else:
            date_range = None

    filtered_df = df.copy()
    if sel_airline != "All":
        filtered_df = filtered_df[filtered_df["airline"] == sel_airline]
    if sel_origin != "All":
        filtered_df = filtered_df[filtered_df["origin"] == sel_origin]
    if sel_dest != "All":
        filtered_df = filtered_df[filtered_df["destination"] == sel_dest]
    if sel_weather != "All":
        filtered_df = filtered_df[filtered_df["weather_condition"] == sel_weather]
    if delay_filter == "Delayed (1)":
        filtered_df = filtered_df[filtered_df["delayed"] == 1]
    elif delay_filter == "On-Time (0)":
        filtered_df = filtered_df[filtered_df["delayed"] == 0]

    if date_range and len(date_range) == 2 and pd.api.types.is_datetime64_any_dtype(df["flight_date"]):
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered_df = filtered_df[
            (filtered_df["flight_date"] >= start_d) &
            (filtered_df["flight_date"] <= end_d)
        ]

    st.markdown(f"**Filtered Records Active:** `{len(filtered_df):,}` of `{len(df):,}` records")

    if filtered_df.empty:
        st.warning("No records match the active criteria. Please loosen filter parameters.")
    else:
        display_cols = ["flight_id", "flight_date", "airline", "origin", "destination",
                        "weather_condition", "departure_hour", "temperature",
                        "wind_speed", "precipitation", "delayed"]
        st.dataframe(
            filtered_df[display_cols].head(500),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Descriptive Statistics for Selected Segment", expanded=False):
            st.dataframe(
                filtered_df[["temperature", "wind_speed", "precipitation",
                             "departure_hour", "departure_delay"]].describe().round(2),
                use_container_width=True
            )


# ═══════════════════════════════════════════════════════════════════════════════
# C. FLIGHT-DELAY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Delay Analytics":
    st.markdown("""
    <div class="brand-header">
        <div>
            <h1 class="brand-title"><i class="fa-solid fa-chart-pie" style="color: #6366f1; margin-right: 10px;"></i>Flight Delay Root-Cause Analytics</h1>
            <div class="brand-subtitle">Investigating operational delay profiles across airlines, meteorological conditions, and departure windows</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if data_error:
        st.error(f"Cannot load dataset: {data_error}")
        st.stop()

    # ── 1. Delay % by Airline ─────────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-building"></i>Carrier Punctuality & Delay Rates</div>', unsafe_allow_html=True)
    airline_stats = (
        df.groupby("airline")
        .agg(total=("delayed", "count"), delayed=("delayed", "sum"))
        .reset_index()
    )
    airline_stats["delay_pct"] = (airline_stats["delayed"] / airline_stats["total"] * 100).round(2)
    airline_stats = airline_stats.sort_values("delay_pct", ascending=False)

    fig1 = px.bar(
        airline_stats,
        x="airline", y="delay_pct",
        color="delay_pct",
        color_continuous_scale="Purples",
        title="Delay Probability by Airline Carrier",
        labels={"airline": "Airline Carrier", "delay_pct": "Delay Rate (%)"},
        text="delay_pct"
    )
    fig1.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig1.update_layout(coloraxis_showscale=False, height=400, template="plotly_dark")
    st.plotly_chart(fig1, use_container_width=True)

    # ── 2. Weather Condition Impact ───────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-cloud-bolt"></i>Meteorological Impact Assessment</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        wx_stats = (
            df.groupby("weather_condition")
            .agg(total=("delayed", "count"), delayed=("delayed", "sum"))
            .reset_index()
        )
        wx_stats["delay_pct"] = (wx_stats["delayed"] / wx_stats["total"] * 100).round(2)
        wx_stats = wx_stats.sort_values("delay_pct", ascending=False)

        fig3 = px.bar(
            wx_stats,
            x="weather_condition", y="delay_pct",
            color="weather_condition",
            title="Delay Probability by Weather Profile",
            labels={"weather_condition": "Weather Category", "delay_pct": "Delay Rate (%)"},
            text="delay_pct"
        )
        fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig3.update_layout(showlegend=False, height=380, template="plotly_dark")
        st.plotly_chart(fig3, use_container_width=True)

    with c2:
        wx_delay = (
            df.groupby("weather_condition")["departure_delay"]
            .mean()
            .reset_index()
            .rename(columns={"departure_delay": "avg_delay_min"})
            .sort_values("avg_delay_min", ascending=False)
        )
        wx_delay["avg_delay_min"] = wx_delay["avg_delay_min"].round(1)

        fig4 = px.bar(
            wx_delay,
            x="weather_condition", y="avg_delay_min",
            color="avg_delay_min",
            color_continuous_scale="Teal",
            title="Average Departure Delay (Minutes) by Weather",
            labels={"weather_condition": "Weather Category", "avg_delay_min": "Avg Delay (min)"},
            text="avg_delay_min"
        )
        fig4.update_traces(texttemplate="%{text:.1f} m", textposition="outside")
        fig4.update_layout(coloraxis_showscale=False, height=380, template="plotly_dark")
        st.plotly_chart(fig4, use_container_width=True)

    # ── 3. Departure Hour Trend ───────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-clock"></i>Temporal Congestion: Delay Distribution by Scheduled Hour</div>', unsafe_allow_html=True)
    hour_stats = (
        df.groupby("departure_hour")
        .agg(total=("delayed", "count"), delayed=("delayed", "sum"))
        .reset_index()
    )
    hour_stats["delay_pct"] = (hour_stats["delayed"] / hour_stats["total"] * 100).round(2)

    fig5 = make_subplots(specs=[[{"secondary_y": True}]])
    fig5.add_trace(
        go.Bar(x=hour_stats["departure_hour"], y=hour_stats["total"],
               name="Total Scheduled Flights", marker_color="#6366f1", opacity=0.4),
        secondary_y=False
    )
    fig5.add_trace(
        go.Scatter(x=hour_stats["departure_hour"], y=hour_stats["delay_pct"],
                   mode="lines+markers", name="Delay Rate (%)",
                   line=dict(color="#f43f5e", width=3),
                   marker=dict(size=7)),
        secondary_y=True
    )
    fig5.update_xaxes(title_text="Departure Hour (00:00 - 23:00)", dtick=1)
    fig5.update_yaxes(title_text="Flight Traffic Volume", secondary_y=False)
    fig5.update_yaxes(title_text="Delay Percentage (%)", secondary_y=True)
    fig5.update_layout(title="Traffic Volume vs Delay Rate across Departure Windows", height=420, template="plotly_dark")
    st.plotly_chart(fig5, use_container_width=True)

    # ── 4. Cross-Factor Correlation Matrix ─────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-table-cells"></i>Cross-Interaction: Carrier vs Weather Condition Heatmap</div>', unsafe_allow_html=True)
    heatmap_df = (
        df.groupby(["airline", "weather_condition"])
        .agg(total=("delayed", "count"), delayed=("delayed", "sum"))
        .reset_index()
    )
    heatmap_df["delay_pct"] = (heatmap_df["delayed"] / heatmap_df["total"] * 100).round(1)
    heatmap_pivot = heatmap_df.pivot(index="airline", columns="weather_condition", values="delay_pct").fillna(0)

    fig7 = px.imshow(
        heatmap_pivot,
        color_continuous_scale="Magma",
        title="Delay Rate (%) Cross-Tabulation: Carrier vs Weather Condition",
        labels=dict(color="Delay %"),
        text_auto=True,
        aspect="auto"
    )
    fig7.update_layout(height=420, template="plotly_dark")
    st.plotly_chart(fig7, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# D. ML EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Model Evaluation":
    st.markdown("""
    <div class="brand-header">
        <div>
            <h1 class="brand-title"><i class="fa-solid fa-brain" style="color: #6366f1; margin-right: 10px;"></i>PySpark Machine Learning Model Evaluation</h1>
            <div class="brand-subtitle">Independent validation on held-out test partition using Apache Spark MLlib classification evaluators</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if metrics_error:
        st.error(f"Metrics not available: {metrics_error}")
        st.stop()

    st.markdown('<div class="section-title"><i class="fa-solid fa-award"></i>Key Performance Indicators (Held-out Test Partition)</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Model Accuracy", f"{metrics['accuracy']*100:.2f}%")
    with c2:
        st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
    with c3:
        st.metric("Weighted Precision", f"{metrics['precision']:.4f}")
    with c4:
        st.metric("Weighted Recall", f"{metrics['recall']:.4f}")

    col5, col6 = st.columns(2)
    with col5:
        st.metric("Evaluation Records", f"{metrics['test_count']:,} flights")
    with col6:
        st.metric("Algorithm Architecture", "Decision Tree Classifier (maxDepth=8)")

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title"><i class="fa-solid fa-square-poll-vertical"></i>Binary Confusion Matrix & Error Profiling</div>', unsafe_allow_html=True)

    cm = metrics["confusion_matrix"]
    cm_array = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]

    fig_cm = go.Figure(data=go.Heatmap(
        z=cm_array,
        x=["Predicted: On-Time (0)", "Predicted: Delayed (1)"],
        y=["Actual: On-Time (0)", "Actual: Delayed (1)"],
        colorscale="Blues",
        text=[[f"TN: {cm['TN']:,}", f"FP: {cm['FP']:,}"],
              [f"FN: {cm['FN']:,}", f"TP: {cm['TP']:,}"]],
        texttemplate="%{text}<br>Count: %{z}",
        showscale=True
    ))
    fig_cm.update_layout(
        title="Binary Confusion Matrix (Positive Class = Delayed / 1)",
        xaxis_title="Predicted Class Label",
        yaxis_title="True Ground Truth Label",
        height=420,
        template="plotly_dark"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    # ── Test predictions table ─────────────────────────────────────────────────
    if not pred_error and predictions is not None:
        st.markdown('<div class="section-title"><i class="fa-solid fa-list-check"></i>Sample Validation Predictions with Inference Probabilities</div>', unsafe_allow_html=True)
        predictions_show = predictions.copy()
        predictions_show["correct"] = (
            predictions_show["actual_label"] == predictions_show["predicted_label"]
        )
        correct_count   = int(predictions_show["correct"].sum())
        incorrect_count = len(predictions_show) - correct_count

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Correct Classifications", f"{correct_count:,}")
        with col2:
            st.metric("Classification Misses", f"{incorrect_count:,}")

        st.dataframe(
            predictions_show.head(100),
            use_container_width=True,
            hide_index=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# E. FLIGHT PREDICTION INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Flight Predictor":
    st.markdown("""
    <div class="brand-header">
        <div>
            <h1 class="brand-title"><i class="fa-solid fa-wand-magic-sparkles" style="color: #6366f1; margin-right: 10px;"></i>Operational Flight Risk Predictor</h1>
            <div class="brand-subtitle">Simulate scheduled flight parameters to estimate departure delay probability</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Feature Input Guidelines", expanded=False):
        st.markdown("""
        • **Zero Leakage:** Departure delay in minutes is intentionally excluded from model inputs.<br>
        • **Categorical Encoding:** Origin, destination, carrier, and meteorological profiles are normalized via trained StringIndexer maps.<br>
        • **Threshold:** Standard 0.5 probability decision boundary for positive delay assignment.
        """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        st.markdown('<div class="section-title" style="margin-top: 0;"><i class="fa-solid fa-plane"></i>Flight Parameters & Route Configuration</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            airlines = ["IndiGo", "Air India", "Vistara", "SpiceJet", "Air India Express", "Akasa Air"]
            pred_airline = st.selectbox("Airline Carrier", airlines)

            airports = ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "COK", "AMD", "PNQ", "GOI"]
            pred_origin = st.selectbox("Origin Airport", airports, index=0)
            pred_dest   = st.selectbox("Destination Airport", airports, index=1)

            pred_hour = st.slider("Scheduled Departure Hour (24h)", 0, 23, 11)

        with col2:
            weather_options = ["Clear", "Cloudy", "Rain", "Fog", "Thunderstorm"]
            pred_weather = st.selectbox("Weather Condition", weather_options)

            pred_temp   = st.slider("Ambient Temperature (°C)", -5.0, 48.0, 26.0, step=0.5)
            pred_wind   = st.slider("Surface Wind Speed (km/h)", 0.0, 90.0, 14.0, step=0.5)
            pred_precip = st.slider("Precipitation Volume (mm)", 0.0, 45.0, 0.0, step=0.1)

        submitted = st.form_submit_button("Compute Delay Probability", use_container_width=True)

    if submitted:
        if pred_origin == pred_dest:
            st.error("Origin and Destination airports must be distinct.")
        else:
            with st.spinner("Executing decision tree evaluation..."):
                try:
                    sys.path.insert(0, PROJECT_ROOT)
                    from src.predict import load_model, predict_single

                    model = load_model()

                    result = predict_single(
                        model,
                        airline=pred_airline,
                        origin=pred_origin,
                        destination=pred_dest,
                        temperature=float(pred_temp),
                        wind_speed=float(pred_wind),
                        precipitation=float(pred_precip),
                        weather_condition=pred_weather,
                        departure_hour=int(pred_hour)
                    )

                    st.markdown("<hr style='margin: 25px 0; border: none; border-top: 1px solid rgba(255,255,255,0.1);'/>", unsafe_allow_html=True)
                    st.markdown('<div class="section-title"><i class="fa-solid fa-bullseye"></i>Inference Assessment</div>', unsafe_allow_html=True)

                    if result["prediction"] == 1:
                        st.markdown(f"""
                        <div style='background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.4); border-radius: 12px; padding: 20px; text-align: center; margin-bottom: 20px;'>
                            <h2 style='color: #f87171; margin: 0 0 8px 0; font-size: 24px; font-weight: 700;'>HIGH DELAY PROBABILITY (≥ 15 MIN)</h2>
                            <p style='font-size: 16px; color: #fca5a5; margin: 0;'>
                                Model assessment indicates high risk of departure delay.<br>
                                Estimated Delay Probability: <strong>{result['prob_delayed']}%</strong>
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style='background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.4); border-radius: 12px; padding: 20px; text-align: center; margin-bottom: 20px;'>
                            <h2 style='color: #34d399; margin: 0 0 8px 0; font-size: 24px; font-weight: 700;'>ON-TIME OPERATION PROJECTED</h2>
                            <p style='font-size: 16px; color: #a7f3d0; margin: 0;'>
                                Flight conditions favorable for on-time departure.<br>
                                Confidence: <strong>{result['prob_on_time']}%</strong>
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Projected On-Time Confidence", f"{result['prob_on_time']}%")
                    with col2:
                        st.metric("Estimated Delay Likelihood", f"{result['prob_delayed']}%")

                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result["prob_delayed"],
                        title={"text": "Delay Probability Metric (%)"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#ef4444" if result["prediction"] == 1 else "#10b981"},
                            "steps": [
                                {"range": [0, 30],  "color": "rgba(16, 185, 129, 0.2)"},
                                {"range": [30, 60], "color": "rgba(245, 158, 11, 0.2)"},
                                {"range": [60, 100], "color": "rgba(239, 68, 68, 0.2)"},
                            ],
                            "threshold": {
                                "line": {"color": "#ffffff", "width": 3},
                                "thickness": 0.75, "value": 50
                            }
                        }
                    ))
                    fig_gauge.update_layout(height=320, template="plotly_dark")
                    st.plotly_chart(fig_gauge, use_container_width=True)

                except Exception as e:
                    st.error(f"Inference error: {e}")


# ─── Professional Minimal Footer ─────────────────────────────────────────────

st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 12px; margin-top: 50px; padding: 20px 0; border-top: 1px solid rgba(255,255,255,0.06);">
    SkyPulse Analytics Platform • Apache Spark MLlib & Distributed Computing Pipeline
</div>
""", unsafe_allow_html=True)
