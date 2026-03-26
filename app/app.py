"""
app.py
------
AI Sentinel — Streamlit Monitoring Dashboard

Main entry point for the web-based monitoring interface.
Displays fraud detection system status, model performance metrics,
and real-time anomaly alerts.

Run with:
    streamlit run app/app.py
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.monitoring.detector import detect_anomaly
from src.reporting.risk_report import generate_report, generate_detailed_report

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Sentinel",
    page_icon="🛡️",
    layout="wide"
)

# ─── Header ────────────────────────────────────────────────────────────────────
st.title("🛡️ AI Sentinel")
st.write("**Monitoring dashboard for AI systems in banking — fraud detection & adversarial attack detection.**")
st.divider()

# ─── Sidebar: Configuration ────────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")
z_threshold = st.sidebar.slider("Z-Score Anomaly Threshold", min_value=1.0, max_value=5.0, value=3.0, step=0.1)
log_path = st.sidebar.text_input("Inference Log Path", value="data/logs/inference_log.csv")
baseline_path = st.sidebar.text_input("Baseline JSON Path", value="data/logs/baseline.json")

# ─── Section 1: System Status ──────────────────────────────────────────────────
st.subheader("📡 System Status")
col1, col2, col3 = st.columns(3)

# Check if key files exist
model_exists = os.path.exists("models/basic_fraud_model.pkl")
log_exists = os.path.exists(log_path)
baseline_exists = os.path.exists(baseline_path)

col1.metric("Model Loaded", "✅ Yes" if model_exists else "❌ No")
col2.metric("Inference Logs", "✅ Found" if log_exists else "❌ Missing")
col3.metric("Baseline Profile", "✅ Found" if baseline_exists else "❌ Missing")

st.divider()

# ─── Section 2: Inference Logs ─────────────────────────────────────────────────
st.subheader("📊 Inference Log Overview")

if log_exists:
    df = pd.read_csv(log_path)
    st.write(f"Loaded **{len(df):,}** inference records.")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Avg Fraud Probability", f"{df['fraud_probability'].mean():.4f}")
    col_b.metric("Avg Confidence", f"{df['confidence'].mean():.4f}")
    col_c.metric("Avg Inference Time (ms)", f"{df['inference_time_ms'].mean():.2f}")

    with st.expander("📋 Show Raw Log Data"):
        st.dataframe(df.tail(50), use_container_width=True)

    st.line_chart(df['fraud_probability'], height=200)
    st.caption("Fraud probability over inference samples")
else:
    st.info("ℹ️ No inference logs found. Run the pipeline to generate logs.")

st.divider()

# ─── Section 3: Anomaly Detection ──────────────────────────────────────────────
st.subheader("🔍 Anomaly Detection")

if baseline_exists and log_exists:
    # Load baseline
    with open(baseline_path, 'r') as f:
        baseline = json.load(f)

    b_mean = baseline['fraud_probability_mean']
    b_std = baseline['fraud_probability_std']
    current_mean = df['fraud_probability'].mean()

    # Run anomaly detection
    is_anomaly, z_score = detect_anomaly(current_mean, b_mean, b_std, threshold=z_threshold)

    # Generate report
    report = generate_report(is_anomaly, z_score)

    col_x, col_y, col_z = st.columns(3)
    col_x.metric("Baseline Mean", f"{b_mean:.4f}")
    col_y.metric("Current Mean", f"{current_mean:.4f}")
    col_z.metric("Z-Score", f"{z_score:.4f}")

    if is_anomaly:
        st.error(f"⚠️ **ANOMALY DETECTED**\n\n{report}")
    else:
        st.success(f"✅ **System Normal**\n\n{report}")
else:
    st.info("ℹ️ Baseline and logs required for anomaly detection. Run the full pipeline first.")

st.divider()

# ─── Section 4: About ──────────────────────────────────────────────────────────
with st.expander("ℹ️ About AI Sentinel"):
    st.markdown("""
    **AI Sentinel** monitors AI models deployed in banking for:
    - 🎯 **Fraud Detection** — real-time fraud probability monitoring
    - ☣️ **Poisoning Attacks** — backdoor injection via training data manipulation
    - 💨 **Evasion Attacks** — adversarial perturbations via Fast Gradient Method
    - 📈 **Behavioral Drift** — Z-score-based anomaly detection against baselines

    Built with [scikit-learn](https://scikit-learn.org/), [ART](https://adversarial-robustness-toolbox.readthedocs.io/), and [Streamlit](https://streamlit.io/).
    """)
