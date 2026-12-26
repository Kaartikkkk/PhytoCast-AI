# 🌿 PhytoCast AI

### **PhytoCast AI: An AI-Driven Time Series Forecasting and Early Warning Framework for Plant Pathogen Occurrences Using Historical and Climate Data**

[![Project](https://img.shields.io/badge/Project-PhytoCast%20AI-102C26.svg)](https://github.com/Kaartikkkk/PhytoCast-AI)
[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Statistical Suite](https://img.shields.io/badge/Statsmodels-0.14+-brightgreen.svg)](https://www.statsmodels.org/)
[![Machine Learning](https://img.shields.io/badge/Scikit--Learn%20%7C%20XGBoost-1.5+-orange.svg)](https://xgboost.readthedocs.io/)
[![Deep Learning](https://img.shields.io/badge/PyTorch-Transformer%20%7C%20LSTM%20%7C%20GRU-red.svg)](https://pytorch.org/)
[![Probabilistic](https://img.shields.io/badge/Meta%20Prophet-Bayesian-informational.svg)](https://facebook.github.io/prophet/)
[![Volatility](https://img.shields.io/badge/ARCH%20%7C%20GARCH-Econometrics-527A50.svg)](https://arch.readthedocs.io/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-PhytoCast--AI-181717.svg?logo=github)](https://github.com/Kaartikkkk/PhytoCast-AI)
[![License](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> An AI-driven time series forecasting and early warning framework for plant pathogen occurrences using historical disease data and climate information.
>
> Built on **100% real, publicly available surveillance and agro-meteorological data** from the **Global Biodiversity Information Facility (GBIF)**, **NASA POWER**, and the **European and Mediterranean Plant Protection Organization (EPPO)**.

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Dataset Overview](#-dataset-overview)
3. [Key Forecasting Models](#-key-forecasting-models)
4. [Technology Stack](#-technology-stack)
5. [Architecture & Workflow](#-architecture--workflow)
6. [Directory Structure](#-directory-structure)
7. [Evaluation Methodology & Benchmark Summary](#-evaluation-methodology--benchmark-summary)
8. [Installation & Execution Instructions](#-installation--execution-instructions)
9. [Screenshots](#-screenshots)
10. [Testing & Verification](#-testing--verification)
11. [Deployment Notes](#-deployment-notes)
12. [Scientific Governance & Attributions](#-scientific-governance--attributions)

---

## 🔬 Project Overview

Plant pathogens cause severe harvest losses and biosecurity threats across India's cereal, pulse, oilseed, and horticultural crop belts. Timely, multi-step epidemiological forecasting enables agricultural departments, research institutions, extension officers, and farming cooperatives to take preventative action prior to outbreak peaks.

**PhytoCast AI** delivers an end-to-end, leakage-free forecasting and early warning platform:

- **Real-World Surveillance Data:** Grounded exclusively in verified, publicly available historical disease occurrence records across 10 major Indian plant pathogens (132 unbroken monthly steps, January 2015 – December 2025).
- **Leakage-Free Climate Conditioning:** NASA POWER meteorological covariates (temperature, relative humidity, precipitation, and derived climate indicators) are strictly lagged so future weather information never leaks into model training.
- **Multi-Paradigm Model Suite:** Benchmarks classical Box-Jenkins & multivariate econometric models, machine learning regressors & two-stage hurdle models, AutoTS AutoML, deep learning sequence & Transformer models, Bayesian additive forecasting, and ARCH/GARCH volatility modeling.
- **Strict Chronological Evaluation:** Uses expanding walk-forward validation across 4 cutoff origins (Sep 2022 – Apr 2024; 240 pathogen-origin-horizon steps) and an isolated 20-month holdout test window (May 2024 – Dec 2025; 200 pathogen-month observations).
- **Interactive Web Platform:** Multi-page Streamlit dashboard for surveillance exploration, statistical diagnostics, head-to-head model comparison, future forecasting with uncertainty intervals, and methodology auditing.

---

## 📊 Dataset Overview

### Authoritative Master Dataset
- **File:** `data/disease_timeseries_master.csv`
- **Coverage:** January 2015 – December 2025 (`132` monthly observations per pathogen)
- **Shape:** `1,320` rows × `43` columns (`10` pathogens × `132` months)
- **Primary Target:** `documented_occurrence_count` (verified monthly occurrence count per pathogen)
- **Sparsity / Zero-Inflation:** `71.82%` zero-count months (reflecting seasonal dormancy and off-season weather constraints)
- **Sources:**
  - **GBIF Occurrence API** (`https://api.gbif.org/v1/occurrence/search`) — georeferenced plant pathogen records in India (`country=IN`)
  - **NASA POWER Agroclimatology API** (`https://power.larc.nasa.gov/`) — monthly temperature, relative humidity, precipitation, and dew point
  - **EPPO Global Database** (`https://gd.eppo.int/`) — taxonomic and phytosanitary metadata

### Monitored Plant Pathogens (10 Taxa)

| # | Common Name | Scientific Name | Slug |
|:---:|---|---|---|
| 1 | Rice Blast | *Pyricularia oryzae* | `pyricularia_oryzae` |
| 2 | Brown Spot of Rice | *Bipolaris oryzae* | `bipolaris_oryzae` |
| 3 | Sheath Blight of Rice | *Rhizoctonia solani* | `rhizoctonia_solani` |
| 4 | Bacterial Blight of Rice | *Xanthomonas oryzae* | `xanthomonas_oryzae` |
| 5 | Yellow / Stripe Rust of Wheat | *Puccinia striiformis* | `puccinia_striiformis` |
| 6 | Fusarium Wilt | *Fusarium oxysporum* | `fusarium_oxysporum` |
| 7 | Bacterial Wilt | *Ralstonia solanacearum* | `ralstonia_solanacearum` |
| 8 | Dry Root Rot / Charcoal Rot | *Macrophomina phaseolina* | `macrophomina_phaseolina` |
| 9 | Early Blight of Potato/Tomato | *Alternaria solani* | `alternaria_solani` |
| 10 | Late Blight of Potato | *Phytophthora infestans* | `phytophthora_infestans` |

---

## 🤖 Key Forecasting Models

PhytoCast AI implements models across five complementary paradigms under a shared interface (`src/models/`):

| Paradigm | Models | Module Path | Notes |
|---|---|---|---|
| **Classical & Multivariate Econometrics** | Seasonal Naive, AR(1), MA(1), ARIMA, SARIMA, ARIMAX, SARIMAX, Holt-Winters, VAR, VARIMA | `src/models/classical/` | Interpretable baselines, differenced dynamics, lagged climate regressors, and joint pathogen-weather systems. |
| **Machine Learning & AutoML** | Local/Global Random Forest, Local/Global XGBoost, Gradient Boosting, Two-Stage Hurdle XGBoost, AutoTS (AutoML Benchmark) | `src/models/machine_learning/` | Non-linear lag/weather learning, cross-pathogen panel models, zero-inflation handling via hurdle architecture, and automated model search. |
| **Deep Learning** | PyTorch LSTM, PyTorch GRU, Temporal Transformer (PatchTST) | `src/models/deep_learning/` | Sequence modeling and patched self-attention for complex multi-step temporal dependencies. |
| **Probabilistic** | Meta Prophet | `src/models/probabilistic/` | Bayesian additive trend + Fourier seasonality with uncertainty intervals. |
| **Volatility Modeling** | ARCH(1/2/5), GARCH(1,1 / 1,2 / 2,1 / 2,2) | `src/models/volatility/` | Engle ARCH-LM diagnostics and conditional variance modeling (Normal & Student's *t* errors) for outbreak risk cones. |

---

## 🧰 Technology Stack

- **Language:** Python 3.11+ (tested on Python 3.11–3.14)
- **Web Interface & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Classical Econometrics & Statistics:** Statsmodels, SciPy, `arch`
- **Machine Learning & AutoML:** Scikit-learn, XGBoost, AutoTS
- **Deep Learning:** PyTorch
- **Probabilistic Forecasting:** Meta Prophet
- **Data Engineering:** Pandas, NumPy, PyYAML, Requests
- **Testing & Packaging:** Pytest, Joblib, ReportLab
- **Deployment:** Streamlit Community Cloud, Docker

---

## 🏛️ Architecture & Workflow

```text
┌────────────────────────────────────────────────────────────────────────┐
│               HISTORICAL SURVEILLANCE & CLIMATE INGESTION              │
│       GBIF Occurrence API   │   NASA POWER Meteorology   │   EPPO DB   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                  CLEANING, VALIDATION & MONTHLY PANEL                  │
│   src/data/ (deduplication, geofencing, monthly grid, lagged weather)  │
│              Authoritative Store: data/disease_timeseries_master.csv   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     MODULAR FORECASTING MODEL SUITE                    │
│                        (src/models/common/base.py)                     │
│                                                                        │
│  Classical/Multivariate   Machine Learning     Deep Learning           │
│  • Seasonal Naive         • Local/Global RF    • PyTorch LSTM          │
│  • AR, MA, ARIMA          • Local/Global XGB   • PyTorch GRU           │
│  • SARIMA, ARIMAX         • Hurdle XGBoost     • Temporal Transformer  │
│  • SARIMAX, Holt-Winters  • AutoTS (AutoML)                            │
│  • VAR, VARIMA                                 Probabilistic/Risk      │
│                                                • Meta Prophet          │
│                                                • ARCH / GARCH          │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│              WALK-FORWARD VALIDATION & HOLDOUT BENCHMARKING            │
│   src/forecasting.py & src/evaluation.py (4 Origins, 240 Eval Steps)   │
│   Untouched Holdout Test Window: May 2024 – Dec 2025 (200 Records)     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                PHYTOCAST AI STREAMLIT WEB APPLICATION                  │
│   app.py + pages/ (Overview, Explorer, Analysis, Benchmark, Forecasts) │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Directory Structure

```text
PhytoCast-AI/
├── app.py                                     # PhytoCast AI Executive Overview page
├── pages/                                     # Streamlit multi-page interface
│   ├── 1_Disease_Explorer.py                  # Surveillance records, filters & spatial views
│   ├── 2_Time_Series_Analysis.py              # ADF/KPSS, ACF/PACF, STL & ARCH/GARCH diagnostics
│   ├── 3_Model_Comparison.py                  # Classical, ML/DL/Prophet & AutoTS benchmarks
│   ├── 4_Future_Forecasts.py                  # Multi-step projections & monthly risk outlook
│   └── 5_Data_and_Methodology.py              # Data provenance, governance & methodology
├── config/                                    # Project settings & evaluation policies
│   └── settings.yaml                          # Central PhytoCast AI & pathogen metadata
├── data/
│   ├── disease_timeseries_master.csv          # Master monthly panel (1,320 × 43)
│   └── processed/                             # Benchmark outputs & prediction tables
├── artifacts/                                 # Serialized models, metrics & tuning logs
├── notebooks/                                 # Pre-run Jupyter notebooks (EDA, M2, M3)
│   ├── 01_data_acquisition_and_eda.ipynb
│   ├── Milestone_2_Classical_Econometrics.ipynb
│   └── Milestone_3_Machine_Learning_and_AutoTS.ipynb
├── scripts/                                   # Training, audit, packaging & verification scripts
├── src/                                       # Core modules (data, models, UI, evaluation)
├── tests/                                     # Automated unit & integration test suite
├── docs/                                      # Report sources & viva guide
├── assets/                                    # Visual assets used by the dashboard
├── Dockerfile                                 # Containerized deployment configuration
├── DEPLOYMENT_GUIDE.md                        # Streamlit Cloud, HF Spaces, Docker & tunnel guide
└── requirements.txt                           # Python dependencies
```

---

## 📈 Evaluation Methodology & Benchmark Summary

1. **Multi-Origin Expanding Walk-Forward Validation:**
   - **Period:** September 2022 – April 2024 (20 months)
   - **Origins:** 4 chronological cutoff dates across horizons 1–6 months ahead (`240` evaluation steps)
2. **Untouched Final Holdout Test Set:**
   - **Period:** May 2024 – December 2025 (20 months; `200` pathogen-month observations)
3. **Key Rice Blast Audit Results (`scripts/run_varima_autots_audit.py`):**
   - **VARIMA(1,1,1)** (Test 20 mo): RMSE `2.613` · MAE `1.863` · MAPE (active months) `47.4%`
   - **AutoTS Ensemble** (Test 20 mo, 579 candidates evaluated): RMSE `2.882` · MAE `1.642` · MAPE (active months) `81.3%`

Full validation leaderboards, holdout evaluations, and tuning logs are stored in `artifacts/metrics/`, `data/processed/`, and `results_varima_autots_audit.json`.

---

## 💻 Installation & Execution Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/Kaartikkkk/PhytoCast-AI.git
cd PhytoCast-AI
```

### 2. Create & Activate a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the PhytoCast AI Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 5. Optional: Run via Docker
```bash
docker build -t phytocast-ai:latest .
docker run -d -p 8501:8501 --name phytocast_ai_app phytocast-ai:latest
```

### 6. Run the VARIMA & AutoTS Audit Script
```bash
python scripts/run_varima_autots_audit.py
```

---

## 🖼️ Screenshots

Add captured dashboard screenshots inside `docs/screenshots/` and they will render automatically here:

| Page | Preview |
|---|---|
| **Executive Overview** (`app.py`) | *Screenshot placeholder — `docs/screenshots/overview.png`* |
| **Disease Explorer** (`pages/1_Disease_Explorer.py`) | *Screenshot placeholder — `docs/screenshots/disease_explorer.png`* |
| **Time Series Analysis & ARCH/GARCH** (`pages/2_Time_Series_Analysis.py`) | *Screenshot placeholder — `docs/screenshots/time_series_analysis.png`* |
| **Model Comparison & AutoTS Benchmark** (`pages/3_Model_Comparison.py`) | *Screenshot placeholder — `docs/screenshots/model_comparison.png`* |
| **Future Forecasts & Risk Outlook** (`pages/4_Future_Forecasts.py`) | *Screenshot placeholder — `docs/screenshots/future_forecasts.png`* |

---

## 🧪 Testing & Verification

Run the full automated test suite:
```bash
pytest tests/ -v
```

---

## ☁️ Deployment Notes

See [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) for deployment instructions on **Streamlit Community Cloud**, **Hugging Face Spaces**, **Docker / Cloud Run / Render**, and local network tunneling.

> **Repository Rename Note:** If you rename the GitHub repository from `Disease_time_series` to `PhytoCast-AI`, verify and re-link your Streamlit Community Cloud deployment (previously deployed at `https://kaartikkk-disease-time-series-app-bfmqmd.streamlit.app`) if auto-deploy triggers or app links require updating.

---

## 📜 Scientific Governance & Attributions

- **GBIF.org:** Global Biodiversity Information Facility ([CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **NASA POWER:** Atmospheric Science Data Center at NASA Langley Research Center.
- **EPPO:** European and Mediterranean Plant Protection Organization Global Database.
- **License:** Creative Commons Attribution 4.0 International ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).
