# Telecom AI-Core Suite

An integrated AI platform for telecommunications operators covering:
1. **RAN & QoE Optimization (MAPK Agent):** Identifies congested cells (`PRB Utilization > 85%`) and recommends automated traffic steering (`CIO`, load balancing, and night MIMO micro-sleep).
2. **Tower Energy & Predictive Maintenance:** Uses `IsolationForest` anomaly detection to flag `BBU` thermal risks (`>= 68°C`), battery health degradation (`SOH < 62%`), and diesel consumption patterns across governorates.
3. **Fraud & Revenue Assurance AI:** Detects suspicious `SIM Box` / bypass call patterns from CDR telemetry and estimates revenue leakage.
4. **Executive ROI Simulator:** Calculates annual energy savings and fraud recovery based on operator tower count and monthly fuel/maintenance costs.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
