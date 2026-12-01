<div align="center">

# CausalTwin

### AI That Discovers *Why* a System Is Failing — and the Smallest Fix That Actually Works

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](./backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](./backend/app/main.py)
[![React](https://img.shields.io/badge/React-18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](./frontend/package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](./frontend/tsconfig.json)
[![Tests](https://img.shields.io/badge/Pytest-4%2F4%20Passing-059669?style=for-the-badge)](#verification--tests)

[Overview](#the-problem-why-predictive-ai-gets-fooled) •
[Architecture](#architecture) •
[60-Second Demo](#60-second-interactive-demo) •
[Quick Start](#quick-start) •
[Custom CSV](#custom-csv-analysis) •
[API Reference](#api-reference)

</div>

---

## The Problem: Why Predictive AI Gets Fooled

Conventional ML models are great at predicting **when** a system will fail (*"82% failure probability"*), but routinely blame **correlated symptoms** rather than the true root cause:

| Approach | What It Sees During an Outage | Action Suggested | Actual Outcome |
| :--- | :--- | :--- | :--- |
| **Naive ML (Random Forest / Correlation)** | `Repeat Retries` & `Server CPU` spike alongside crashes ($r > 0.85$) | Throttle retries / scale CPU | **Fails** — those are downstream side-effects, not the cause |
| **CausalTwin (`do()`-Calculus + SCM)** | `Bad App Update v2.4` → `Cache Drops` → `DB Overloaded` → `Crash Risk` | Roll back update or increase `DB Capacity` | **Cures outage** — cuts crash risk from ~80%+ to < 5% |

---

## Architecture

```mermaid
flowchart LR
    A["Time-Series Telemetry + Discrete Events / CSV"] --> B["Heterogeneous Aligner (ingestion.py)"]
    B --> C["Dynamic Causal Discovery (causal_discovery.py)"]
    C -->|"Discovered DAG + Drift + Confounder Flags"| D["Nonlinear Hinge-Spline SCM (scm_engine.py)"]
    C -->|"Comparison"| E["Naive RF + Pearson Baseline (baseline_ml.py)"]
    D -->|"do()-Intervention Simulation + 90% CIs"| F["Minimal-Intervention Optimizer (optimizer.py)"]
    E -->|"Spurious Trap Detection"| G["FastAPI Service (main.py)"]
    F -->|"Smallest Fix + Causal Trace"| G
    G <-->|"REST API + Built UI"| H["Minimalist React Observability UI"]
```

<details>
<summary><b>Click to explore: How the Causal AI Engine works under the hood</b></summary>

1. **Heterogeneous Ingestion ([ingestion.py](./backend/app/ingestion.py)):** Aligns continuous metrics with asynchronous discrete operational events (software deploys, cache flushes, campaigns) and auto-parses custom CSV uploads (`>= 25` rows, `>= 3` columns).
2. **Dynamic Causal Discovery ([causal_discovery.py](./backend/app/causal_discovery.py)):** Uses causal-ordered nonlinear partial-correlation pruning (PC-style), DirectLiNGAM residual-independence + lag orientation, bootstrap edge stability scores, sliding-window drift detection, and residual confounder diagnostics.
3. **Nonlinear Structural Causal Model ([scm_engine.py](./backend/app/scm_engine.py)):** Fits hinge-spline + quadratic structural equations (and logit-space modeling for bounded failure probabilities) to run Pearl's *Abduction–Action–Prediction* `do()`-interventions with 90% bootstrap confidence intervals.
4. **Correlation vs. Causality Comparator ([baseline_ml.py](./backend/app/baseline_ml.py)):** Runs `RandomForestRegressor` + Pearson correlation alongside `do()` Average Treatment Effects (`estimate_ate_10pct`) to automatically flag spurious symptom traps.
5. **Minimal-Fix Optimizer ([optimizer.py](./backend/app/optimizer.py)):** Searches only controllable levers for the lowest-cost change that lowers failure risk below the SLA threshold (`<= 15%`), paired with an ineffective symptom counter-example and active causal trace.

</details>

---

## 60-Second Interactive Demo

Try these steps in order once the dashboard is open:

- [ ] **1. Inspect Baseline:** Observe the live Cloud Microservices twin running healthy (`< 5%` crash risk).
- [ ] **2. Inject a Realistic Outage:** Click **`Simulate Bad Update`** (or **`Traffic Spike`**) in the top bar and watch crash risk surge.
- [ ] **3. Catch the False Alarm:** Open the **`Why Normal AI Gets Fooled`** tab to see predictive ML flagging downstream side-effects (`Repeat Retries`, `Server CPU Usage`) while CausalTwin isolates the true upstream controls.
- [ ] **4. Test "What-If" Sliders:** Drag **`Repeat Retries`** down — predicted risk barely moves. Now turn off **`App Update v2.4`** or increase **`Database Capacity`** — predicted risk drops sharply with confidence bounds.
- [ ] **5. Cure the System:** Click **`Apply Recommended Fix`** and watch the **Live Timeline** recover back to green.

---

## Quick Start

### Option A: Single-Command Launch *(Recommended)*

Because the production React bundle is served directly by FastAPI, you only need **one terminal**:

```powershell
cd d:\SpectoV\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### Option B: Dev Mode (Hot-Reload Frontend + Backend)

```powershell
cd d:\SpectoV
.\start_causaltwin.ps1
```

Open **http://localhost:5173** in your browser.

<details>
<summary><b>Click to explore: First-time dependency setup (if running on a fresh machine)</b></summary>

```powershell
# Backend dependencies
cd d:\SpectoV\backend
pip install -r requirements.txt

# Frontend dependencies & build
cd d:\SpectoV\frontend
npm install
npm run build
```

</details>

---

## Custom CSV Analysis

Click **`Upload CSV`** in the UI to test CausalTwin on your own data—or upload the included realistic e-commerce checkout outage dataset:

- Included sample: [`realistic_checkout_incident.csv`](./realistic_checkout_incident.csv) (**120 rows**, 5-minute intervals modeling a marketing traffic surge + buggy promo release, where `support_ticket_volume` and `cart_abandonment_pct` act as correlated traps while scaling `db_read_replicas` drops failure risk from `94%` to `12.8%`).

<details>
<summary><b>Click to explore: CSV format requirements & limitations</b></summary>

- **Minimum size:** At least `25` time-ordered rows and `3+` non-constant numeric or event columns (capped at `14` columns for graph clarity).
- **Recommended columns:** Include an optional `timestamp` / `step` column, continuous metrics, optional `0/1` or categorical event columns, controllable setting columns (with historical variation!), and one target/failure column.
- **Causal assumptions:** Actionable knobs must vary in historical data to estimate interventional slopes; unmeasured external confounders are flagged via residual correlation warnings (`ConfounderWarning`) rather than guaranteed identifiable.

</details>

---

## API Reference

<details>
<summary><b>Click to expand: FastAPI REST Endpoints</b></summary>

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, active scenario, and row count |
| `GET` | `/api/telemetry` | Recent continuous telemetry ticks and discrete event log |
| `GET` | `/api/causal-graph` | Discovered DAG nodes, weighted edges, drift status, and confounder warnings |
| `GET` | `/api/baseline-comparison` | Random Forest + Pearson correlation vs. causal `do()` ATE table |
| `GET` | `/api/recommendations` | Minimal-cost actionable fix, alternatives, and symptom counter-example |
| `POST` | `/api/simulate` | Run custom `do()` counterfactual interventions with bootstrap CIs |
| `POST` | `/api/scenario` | Trigger `bad_deploy`, `traffic_surge`, `cache_stampede`, `healthy_baseline`, or `apply_recommended_fix` |
| `POST` | `/api/upload-csv` | Ingest custom CSV text (`{ filename, csv_text }`) and re-fit the twin |
| `POST` | `/api/custom-config` | Reassign target column and actionable levers on an uploaded CSV |
| `POST` | `/api/reset-cloud` | Restore the built-in Cloud Microservices AIOps digital twin |

</details>

---

## Verification & Tests

Run the automated test suite verifying DAG recovery, oracle `do()` counterfactual accuracy, minimal-intervention remediation, and FastAPI + CSV endpoints:

```powershell
python -m pytest -c d:\SpectoV\backend\pytest.ini d:\SpectoV\backend\tests\test_causal_engine.py -v
```

<details>
<summary><b>Click to explore: Repository Structure</b></summary>

```text
d:\SpectoV\
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI REST API + static UI mount
│   │   ├── schemas.py           # Typed Pydantic v2 contracts
│   │   ├── simulator.py         # Cloud AIOps SCM simulator + ground-truth oracle
│   │   ├── ingestion.py         # Heterogeneous time-series/event & CSV parser
│   │   ├── causal_discovery.py  # Dynamic DAG learner, drift & confounder checks
│   │   ├── scm_engine.py        # Nonlinear hinge-spline SCM + do() + bootstrap CIs
│   │   ├── baseline_ml.py       # Random Forest + Pearson comparator
│   │   └── optimizer.py         # Cost-minimizing intervention solver + explainer
│   ├── tests/
│   │   └── test_causal_engine.py
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/          # CausalGraphView, WhatIfSimulator, RecommendationPanel, etc.
│   │   ├── plainLabels.ts       # Human-readable labels & beginner descriptions
│   │   ├── api.ts
│   │   ├── types.ts
│   │   └── App.tsx
│   └── package.json
├── realistic_checkout_incident.csv
├── start_causaltwin.ps1
└── README.md
```

</details>
