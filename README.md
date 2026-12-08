<div align="center">

# CausalTwin

### AI That Discovers *Why* a System Is Failing — and the Smallest Fix That Actually Works

[![Hackathon](https://img.shields.io/badge/SNH'26-SNH--AI--01-0F172A?style=for-the-badge)](./CausalTwin_SNH26_Presentation.pptx)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](./backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](./backend/app/main.py)
[![React](https://img.shields.io/badge/React-18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](./frontend/package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](./frontend/tsconfig.json)
[![Pytest](https://img.shields.io/badge/Pytest-11%2F11%20Passing-059669?style=for-the-badge)](#benchmark--validation)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0F172A)](https://causaltwin-7ixi.onrender.com)

### **[Open Live Web App → `https://causaltwin-7ixi.onrender.com`](https://causaltwin-7ixi.onrender.com)**

*(Hosted on Render Free Tier — allow ~30–40 seconds on cold start if the instance slept after inactivity.)*

[The Problem](#the-problem-correlation--intervention) •
[Architecture](#architecture) •
[Causal Map Example](#how-causaltwin-separates-causes-from-false-alarms) •
[Interactive Demo Checklist](#interactive-demo-checklist) •
[Benchmark & Validation](#benchmark--validation) •
[Quick Start & Deploy](#quick-start--deployment) •
[API Reference](#api-reference)

</div>

---

> [!IMPORTANT]
> **Smoke alarms correlate strongly with house fires — turning off the alarm does not put out the fire.**
> CausalTwin goes beyond failure prediction (`P(Failure | X)`) to **intervention causality** (`P(Failure | do(X = x))`), isolating the smallest actionable change that prevents outages with confidence bounds and closed-loop verification.

---

## The Problem: Correlation $\ne$ Intervention

| Approach | Signal Detected During Outage | Action Suggested | Real-World Result |
| :--- | :--- | :--- | :--- |
| **Conventional ML (Random Forest / Correlation)** | `Repeat Retries` & `Server CPU` spike alongside crashes ($r > 0.80$) | Throttle retries / scale frontend CPU | **Ineffective (`0 pts` drop)** — symptoms react to slowdowns, they don't cause them |
| **CausalTwin (`do()`-Calculus + Vectorized SCM)** | `App Update v2.4` → `Cache Drops` → `DB Overloaded` → `Crash Risk` | Roll back update or expand `DB Capacity` | **Cures outage** — validated with `90%` bootstrap CIs & closed-loop recovery |

---

## Architecture

```mermaid
flowchart LR
    A["Continuous Metrics + Discrete Events / CSV"] --> B["Heterogeneous Aligner (ingestion.py)"]
    B --> C["Dynamic Causal Discovery (causal_discovery.py)"]
    C -->|"DAG + Drift + Early-Warning Leads"| D["Vectorized Hinge-Spline SCM (scm_engine.py)"]
    C -->|"Comparison & Audit"| E["RF Baseline + Holdout + Placebo Refuter (baseline_ml.py)"]
    D -->|"do()-Simulations + 90% CIs"| F["Single & 2-Knob Pareto Optimizer (optimizer.py)"]
    E -->|"Spurious Trap Flags"| G["FastAPI Service + RCA Exporter (main.py)"]
    F -->|"Smallest Safe Fix"| G
    G <-->|"Single-Container Static UI + REST"| H["Minimalist React Observability UI"]
```

## How CausalTwin Separates Causes From False Alarms

```mermaid
flowchart LR
    U["Website Visitors (External Confounder)"] --> DB["Database Workload"]
    U --> CPU["Server CPU Usage (Side-Effect Trap)"]
    V["App Update v2.4 (Actionable Event)"] --> CACHE["Fast-Memory Hits"]
    CAP["Database Capacity (Actionable Lever)"] --> DB
    CACHE --> DB
    DB --> LAT["Page Load Delay"]
    LAT --> FAIL["Crash Risk (Target)"]
    LAT --> CPU
    LAT --> RET["Repeat Retries (Side-Effect Trap)"]
```

---

## Interactive Demo Checklist

Check off each step as you explore the live dashboard:

- [ ] **1. Healthy Baseline:** Inspect **User Crash Risk**, **Wait Time**, **Database Workload**, and the plain-English **Cause & Effect Map**.
- [ ] **2. Fault Injection + Live Drift:** Click **`Simulate Bad Update`** (or **`Traffic Spike`**) to watch red dashed **`New Causal Drift`** links and **`Early-Warning Lead`** pills activate.
- [ ] **3. Live Auto-Streaming:** Toggle **`Live Stream`** in the header to step telemetry every `2.5s` and watch the DAG update continuously.
- [ ] **4. Why Normal AI Gets Fooled:** Open the tab to compare *Normal AI Alarm Level* (`False Alarm` on retries/CPU) against *Real Fix Power* (`Real Lever`).
- [ ] **5. What-If `do()` Simulator:** Drag a side-effect slider (`Repeat Retries` / `Server CPU`) — risk barely moves. Drag a real control (`Database Capacity` / `App Update v2.4`) — risk drops with `90%` bootstrap confidence intervals.
- [ ] **6. Cost vs. Risk Options:** Compare **Single Fixes** vs. **Combined 2-Knob Fixes** on the Pareto trade-off chart and deploy any option with 1 click.
- [ ] **7. Closed-Loop Verification:** After clicking **`Apply Recommended Fix`**, inspect **Predicted vs. Actual Outcome**, **Prediction Error**, and **Session MAE**.
- [ ] **8. Technical Diagnostics & Placebo Audit:** Check the **Chronological 75/25 Holdout (`SCM R²`, `RMSE`, `Brier`)** and **`Placebo Causal Refutation: PASSED`**.
- [ ] **9. Multi-Domain Switcher & CSV Upload:** Switch between **`Cloud App` · `Factory Line` · `E-Commerce`**, or upload [`test_cloud_app_outage.csv`](./test_cloud_app_outage.csv), [`test_factory_cnc_line.csv`](./test_factory_cnc_line.csv), or [`test_ecommerce_checkout.csv`](./test_ecommerce_checkout.csv).
- [ ] **10. Export Post-Mortem:** Click **`Export RCA`** to download a full **Markdown (`.md`)** or **JSON (`.json`)** root-cause report.

---

## Deep-Dive Technical Explorer

<details>
<summary><b>1. How the Causal Math Pipeline Works (5 Stages)</b></summary>

1. **Heterogeneous Ingestion ([`ingestion.py`](./backend/app/ingestion.py)):** Aligns continuous metrics with asynchronous discrete events (deploys, flushes, maintenance alerts) and auto-classifies columns (`target`, `event`, `lever`, `mediator`, `exogenous`, `symptom_trap`) on custom CSV uploads.
2. **Dynamic Causal Discovery ([`causal_discovery.py`](./backend/app/causal_discovery.py)):** Performs causal-ordered nonlinear partial-correlation pruning (quadratic + hinge basis), DirectLiNGAM residual-independence & lag orientation, `16x` bootstrap edge confidence, sliding-window drift detection, `ConfounderWarning` residual checks, and lagged early-warning lead scoring (`compute_early_warnings`).
3. **Vectorized Nonlinear SCM ([`scm_engine.py`](./backend/app/scm_engine.py)):** Fits closed-form NumPy Ridge regressions over hinge-spline features (`[-3.5, 3.5]` clamped out-of-distribution safety) with logit-space probability modeling and Pearl's *Abduction–Action–Prediction* `do()`-interventions (`43.77 ms` primary + `25x` bootstrap fit).
4. **Validation & Placebo Refutation ([`baseline_ml.py`](./backend/app/baseline_ml.py)):** Evaluates chronological 75% train / 25% holdout accuracy for both SCM and Random Forest, and runs DoWhy-style refutation checks (synthetic random-noise placebo + permuted top causal lever).
5. **Single & Joint Minimal-Cost Optimizer ([`optimizer.py`](./backend/app/optimizer.py)):** Searches individual controls and 2-lever combinations to minimize operational cost while keeping `P(Failure | do(x)) <= 15%`.

</details>

<details>
<summary><b>2. Built-In Industry Presets & Included Sample CSVs</b></summary>

| Mode / Dataset | Key Variables | Correlation Trap | Root Cause Fix |
| :--- | :--- | :--- | :--- |
| **Cloud App** *(built-in)* | Traffic, Deploy v2.4, DB Pool, Cache TTL, Latency | `Repeat Retries`, `Server CPU Usage` | Roll back `App Update v2.4` / expand `DB Capacity` |
| **Factory Line** *(built-in)* | Ambient Temp, Coolant Pressure, Spindle RPM, Friction, Machine Temp | `Outer Fan Speed`, `Vibration Alert` | Restore `Coolant Pressure` / `Lubrication` |
| **E-Commerce** *(built-in)* | Shopper Traffic, Promo Bug v3.1, DB Replicas, Payment Timeout | `Support Tickets`, `Cart Abandonment` | Scale `DB Replicas` / roll back `Promo Bug` |
| [`test_cloud_app_outage.csv`](./test_cloud_app_outage.csv) | 200 rows · K8s API cache bug + DB queue saturation | `cpu_util_pct`, `retry_alert_rate` | Roll back `release_event_active` (`98.5% -> 19.0%`) |
| [`test_factory_cnc_line.csv`](./test_factory_cnc_line.csv) | 200 rows · CNC line coolant drop + ambient heat | `housing_fan_alert_pct`, `vibration_alert_pct` | Joint `coolant_pressure_bar + spindle_speed_rpm` (`88.2% -> 28.2%`) |
| [`test_ecommerce_checkout.csv`](./test_ecommerce_checkout.csv) | 200 rows · Flash-sale promo bug + DB replicas | `support_ticket_volume`, `cart_abandonment_pct` | Roll back `ops_event_active` (`98.5% -> 8.5%`) |
| [`fintech_payment_cluster_test.csv`](./fintech_payment_cluster_test.csv) | 200 rows · FinTech API cluster outage with drift & 1-step lag | `cpu_util_pct`, `retry_alert_rate` | Roll back `ops_event_active` or joint `db_pool + rate_limit` |
| [`realistic_checkout_incident.csv`](./realistic_checkout_incident.csv) | 120 rows · E-Commerce checkout campaign surge + promo bug | `support_ticket_volume`, `cart_abandonment_pct` | Scale `db_read_replicas` (`94% -> 12.8%`) |

</details>

---

## Benchmark & Validation

<details open>
<summary><b>3. Observed Quantitative Benchmark & Test Results (<code>benchmark.py</code> &amp; <code>pytest</code>)</b></summary>

Run the quantitative benchmark against ground-truth simulator DAG & 30 randomized oracle `do()` interventions:

```bash
cd backend
python benchmark.py
```

| Metric | Observed Value | What It Measures |
| :--- | :---: | :--- |
| **`scm_fit_ms`** | **`43.77 ms`** | Vectorized primary + 25-bootstrap nonlinear SCM fit |
| **`discovery_ms`** | **`1289.06 ms`** | Dynamic DAG discovery + 16-bootstrap edge stability |
| **`edge_f1`** | **`0.645`** | Directed graph recovery (`precision: 0.588`, `recall: 0.714`, `shd: 10`) |
| **`spurious_trap_rejected`** | **`True`** | Rejects direct `retry_storm_rate` / `cpu_utilization` → `failure` links |
| **`cf_mae` / `cf_rmse`** | **`0.0788` / `0.1221`** | Counterfactual error vs. ground-truth oracle across 30 `do()` queries |
| **Closed-Loop Post-Fix Error** | **`1.2 pts`** | Live demo check: predicted `3.1%` vs. actual measured `4.3%` (within 90% CI) |
| **Chronological 75/25 Holdout** | **`R² 1.00 · RMSE 0.014`** | Out-of-sample SCM target fit (Brier `0.0002`, Placebo Refutation: `PASSED`) |
| **Automated Test Suite** | **`11 / 11 Passed`** | `pytest` end-to-end suite completed in **`53.61s`** |

```bash
python -m pytest -c backend/pytest.ini backend/tests/test_causal_engine.py -v
```

</details>

---

## Quick Start & Deployment

<details>
<summary><b>4A. Run Locally (Single-Command Production Mode — Recommended)</b></summary>

FastAPI serves both the REST API and the pre-built React bundle on **port 8000** (from the repository root):

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

</details>

<details>
<summary><b>4B. Run Locally (2-Window Dev Mode with Hot-Reload on Windows)</b></summary>

```powershell
# Run from the repository root
.\start_causaltwin.ps1
```

Open **http://localhost:5173** (Vite dev server forwards `/api` requests to FastAPI on port `8000`).

</details>

<details>
<summary><b>4C. Run with Docker or Deploy to Render (1-Click Blueprint)</b></summary>

The multi-stage [`Dockerfile`](./Dockerfile) builds `frontend/dist` with Node 22 and runs FastAPI on Python 3.12 (`--workers 1` to preserve in-memory `TwinState`):

```bash
# Local Docker run
docker build -t causaltwin:local .
docker run -p 8000:8000 causaltwin:local
```

**Deploy free on Render using [`render.yaml`](./render.yaml):**
1. Push this repository to GitHub (`.gitignore` & `.dockerignore` are already configured).
2. In **Render Dashboard** → **New + → Blueprint**, connect your GitHub repo.
3. Click **Apply** — Render builds the Docker service and monitors `/api/health`.

> [!TIP]
> Free Render services sleep after 15 minutes of inactivity (~30–50s wake-up). Open your live URL 1 minute before interviews or demos.

</details>

---

## API Reference

<details>
<summary><b>5. Complete FastAPI REST Endpoints (14 Routes)</b></summary>

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, active scenario, custom mode flag, and step count |
| `GET` | `/api/telemetry` | Recent time-series ticks, active regime, variable specs, and event log |
| `GET` | `/api/causal-graph` | Discovered DAG nodes, weighted edges, drift status, confounder & early-warning alerts |
| `GET` | `/api/baseline-comparison` | Naive Random Forest vs. `do()` ATE table, walk-forward holdout, and placebo refutation |
| `GET` | `/api/recommendations` | Smallest single & 2-knob Pareto options + symptom-trap counter-example |
| `GET` | `/api/verification-scorecard` | Session history of predicted vs. actual post-fix accuracy & CI calibration |
| `GET` | `/api/export-rca` | Downloadable Incident Root-Cause Analysis (`?format=markdown` or `?format=json`) |
| `POST` | `/api/simulate` | Execute counterfactual `do()`-interventions with bootstrap confidence intervals |
| `POST` | `/api/scenario` | Trigger `bad_deploy`, `traffic_surge`, `cache_stampede`, `healthy_baseline`, `apply_recommended_fix`, or `step_tick` |
| `POST` | `/api/apply-intervention` | Apply any chosen single or joint option from the Pareto chart to the live twin |
| `POST` | `/api/switch-preset` | Switch live preset between `cloud_aiops`, `smart_manufacturing`, and `ecommerce_ops` |
| `POST` | `/api/upload-csv` | Ingest custom CSV text (`{ filename, csv_text }`) and fit a new CausalTwin |
| `POST` | `/api/custom-config` | Reassign outcome column and controllable levers on an uploaded CSV |
| `POST` | `/api/reset-cloud` | Restore the default Cloud Microservices AIOps digital twin |

</details>

<details>
<summary><b>6. Repository Structure &amp; Presentation Deck</b></summary>

```text
CausalTwin/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI REST API + static UI serving
│   │   ├── schemas.py           # Typed Pydantic v2 data contracts
│   │   ├── simulator.py         # Cloud AIOps SCM simulator + ground-truth oracle
│   │   ├── presets.py           # Smart Manufacturing & E-Commerce live simulators
│   │   ├── ingestion.py         # Heterogeneous time-series/event & CSV parser
│   │   ├── causal_discovery.py  # Dynamic DAG, drift, confounder & early-warning engine
│   │   ├── scm_engine.py        # Vectorized hinge-spline SCM + do() + bootstrap CIs
│   │   ├── baseline_ml.py       # RF comparator, 75/25 walk-forward & placebo refutation
│   │   ├── optimizer.py         # Single & 2-lever minimal-cost optimizer + explainer
│   │   └── reporting.py         # Markdown & JSON RCA post-mortem generator
│   ├── tests/
│   │   └── test_causal_engine.py # 11 automated verification & benchmark tests
│   ├── benchmark.py             # Ground-truth Edge F1, SHD & counterfactual MAE runner
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/          # CausalGraphView, WhatIfSimulator, CostRiskChart, VerificationScorecard, etc.
│   │   ├── plainLabels.ts       # Non-technical friendly labels & descriptions
│   │   ├── api.ts
│   │   ├── types.ts
│   │   └── App.tsx
│   └── package.json
├── CausalTwin_SNH26_Presentation.pptx   # 16-slide SNH'26 hackathon deck
├── test_cloud_app_outage.csv            # 200-row Cloud App test CSV
├── test_factory_cnc_line.csv            # 200-row Factory CNC Line test CSV
├── test_ecommerce_checkout.csv          # 200-row E-Commerce Checkout test CSV
├── fintech_payment_cluster_test.csv     # 200-row FinTech payment cluster test CSV
├── realistic_checkout_incident.csv      # 120-row checkout incident CSV
├── Dockerfile                           # Multi-stage Node + Python container
├── render.yaml                          # Render Blueprint config
├── start_causaltwin.ps1                 # Local 2-window dev launcher
└── README.md
```

</details>

<details>
<summary><b>7. Honest Engineering Assumptions &amp; Limitations</b></summary>

- **Historical Variation Required:** If an actionable setting remained 100% constant throughout history, its interventional slope cannot be learned from observational data alone.
- **Unobserved Confounders:** External unmeasured drivers cannot be directly controlled; CausalTwin flags suspicious correlated residuals via `ConfounderWarning`.
- **Acyclic DAG Assumption:** Ultra-fast bidirectional feedback within a single sampling tick is oriented along the dominant causal direction.
- **Custom CSV Scope:** Expects `>= 25` time-ordered rows and `3–14` non-constant numeric or event columns.
- **Single-Instance Session State:** `TwinState` is stored in memory for fast single-container demos (clicking **`Reset Healthy`** restores baseline anytime).

</details>

---

<div align="center">

Built by **Jenish Vasani** for **SNH'26 (SpectoV National Hackathon)** — Problem **`SNH-AI-01`**

</div>
