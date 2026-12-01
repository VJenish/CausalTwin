# CausalTwin — Causal Digital Twin & AIOps Root-Cause Engine

**CausalTwin** is an industry-oriented Causal Digital Twin AI system for Cloud Microservices AIOps. Unlike conventional predictive ML models that stop at *"failure probability is 82% because CPU & retry alerts are correlated"*, CausalTwin continuously discovers a live Structural Causal Model (SCM) from heterogeneous time-series and discrete event streams, separates correlation from intervention-based causality via Pearl's `do()`-calculus, simulates counterfactual "what-if" scenarios with bootstrap confidence intervals, and recommends the smallest actionable remediation.

---

## Architecture Overview

```text
Continuous Telemetry + Discrete Events (deploys, cache flushes, surges)
        │
        ▼
[1] Heterogeneous Aligner & CSV Parser (backend/app/ingestion.py)
        │
        ▼
[2] Dynamic Causal Discovery (backend/app/causal_discovery.py)
    - Causal-ordered nonlinear partial-correlation (PC-style) pruning
    - DirectLiNGAM residual-independence & temporal-lag orientation
    - Bootstrap edge confidence + sliding-window regime drift detection
    - Residual confounding diagnostics
        │
        ├───────────────────────────────────────┐
        ▼                                       ▼
[3A] Nonlinear Hinge-Spline SCM         [3B] Naive ML Comparator
     (backend/app/scm_engine.py)             (backend/app/baseline_ml.py)
     - Logit-space failure modeling          - Random Forest + Pearson r
     - Abduction-Action-Prediction do()      - Flags spurious symptom traps
     - 90% bootstrap CIs
        │
        ▼
[4] Minimal-Intervention Optimizer & NLG Explainer (backend/app/optimizer.py)
    - Constrained cost-minimizing search over actionable levers
    - Explicit symptom-trap counter-example + active causal path trace
```

---

## Key Capabilities

- **Heterogeneous Ingestion:** Combines continuous server metrics (`traffic_rps`, `cache_hit_rate`, `db_pool_saturation`, `api_p99_latency_ms`, `cpu_utilization`, `retry_storm_rate`, `failure_probability`) with discrete operational events (`deploy_bad_release`, `cache_flush`, `traffic_surge`), plus custom CSV upload.
- **Dynamic Causal Graph:** Interactive SVG DAG showing discovered weights, lag ticks, bootstrap confidence, newly activated drift links, and residual confounder warnings.
- **Correlation vs. Causality Proof:** Side-by-side table contrasting Random Forest feature importance & Pearson correlation against true `do()` Average Treatment Effect (ATE).
- **What-If `do()` Simulator:** Drag sliders for actionable knobs (`DB Pool Capacity`, `Redis Cache TTL`, `API Rate Limit Cap`, `Deploy Rollback`) or symptom traps (`Frontend CPU`, `Client Retry Rate`) to watch downstream causal ripples and 90% confidence intervals update live.
- **Minimal-Intervention Engine:** Computes the smallest-cost operational change to bring failure risk below SLA (`<= 15%`), with 1-click remediation applied directly to the live twin.

---

## Quick Start

### Option 1: One-Command Launch (Windows PowerShell)
```powershell
.\start_causaltwin.ps1
```
Then open **http://localhost:5173** in your browser.

### Option 2: Manual Launch

**1. Start Backend (FastAPI on port 8000):**
```powershell
cd d:\SpectoV\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**2. Start Frontend (Vite + React on port 5173):**
```powershell
cd d:\SpectoV\frontend
npm install
npm run dev
```

---

## Running Verification Tests

```powershell
python -m pytest -c d:\SpectoV\backend\pytest.ini d:\SpectoV\backend\tests\test_causal_engine.py -v
```

Tests verify:
1. Rejection of spurious downstream symptom edges (`retry_storm_rate`, `cpu_utilization`) to `failure_probability`.
2. Ground-truth oracle `do()` counterfactual agreement vs. negligible impact of symptom-trap interventions.
3. Minimal-intervention optimization and live cluster recovery on the simulator.
4. End-to-end FastAPI endpoints and heterogeneous CSV upload.
