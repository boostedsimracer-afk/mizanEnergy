# MizanEnergy

**AI & Mathematical Optimization for Bahraini SME Utility Bills**  
*AIDTC 2027 — Gulf University, Bahrain (Track: Design Optimization through Data-Driven Insights)*

---

## The Problem

Effective **January 1, 2026** (Ministerial Decision No. 2 of 2025), non-domestic commercial businesses in Bahrain—cafés, clinics, barbershops, and retail shops—face a sharp **45% electricity tariff cliff**:

- **Electricity Tier 1:** `0.022 BHD/kWh` (`22 fils/kWh`) for the first `5,000 kWh/month`
- **Electricity Tier 2:** `0.032 BHD/kWh` (`32 fils/kWh`) for every kWh above `5,000 kWh/month`
- **Water:** `0.775 BHD/m³` (`775 fils/m³`) flat
- **Sewage (Non-Domestic):** `20%` fee on water charges
- **Admin Fee:** `1.000 BHD/month` per active service account (VAT included)

In Bahrain's extreme summer heat, air conditioning pushes SMEs past `5,000 kWh/month`, triggering Tier 2 charges. Existing utility apps only show past bills—they don't tell a business owner which energy upgrades to buy on a limited BHD budget.

---

## System Architecture

MizanEnergy is **100% software-only** (no IoT/hardware dependencies, no LLM wrapper). It combines deterministic billing math, machine learning, and mixed-integer linear programming:

| Module | Purpose | Status |
| --- | --- | --- |
| [`src/ewa_tariff.py`](src/ewa_tariff.py) | Deterministic 2026 EWA billing engine, tariff-cliff penalty tracking, and marginal savings | Complete |
| [`src/weather.py`](src/weather.py) | Open-Meteo ERA5 Bahrain weather pipeline (`2023-2025` Manama) and CDD aggregator | Complete |
| [`src/forecast.py`](src/forecast.py) | `scikit-learn` cooling-load forecaster separating baseload from weather-driven summer AC load | Complete |
| [`src/optimizer.py`](src/optimizer.py) | `PuLP` MILP optimizer selecting the best upgrade bundle within a BHD budget and computing payback months | Complete |
| [`src/charts.py`](src/charts.py) | High-resolution Matplotlib proposal charts (tariff-cliff before/after & budget ROI sweep) | Complete |
| Web Dashboard | Interactive "What-If" simulator for budgets, AC setpoints, monthly bill charts, and payback timelines | Planned |

---

## Project Structure

```text
mizanEnergy/
├── data/
│   ├── sme_profiles_mock.json   # 12-month mock SME profiles (cafe, clinic, barbershop)
│   ├── upgrades_bahrain.json    # Verified Bahrain v2 energy upgrade catalog (U1-U8)
│   ├── upgrades_mock.json       # Original Day 1 mock upgrade contract
│   └── weather_bahrain.csv      # Monthly Manama ERA5 weather & CDD (2023-2025)
├── docs/
│   └── MizanEnergy — Bahrain Upgrade Database (v2).pdf
├── outputs/
│   ├── chart1_tariff_cliff_cafe.png  # Before vs. After 12-month kWh & 5,000 kWh cliff
│   └── chart2_budget_roi_curve.png   # Budget vs. Net Annual BHD Savings ROI curve
├── src/
│   ├── __init__.py
│   ├── charts.py                # Proposal-ready Matplotlib chart generator
│   ├── ewa_tariff.py            # 2026 EWA non-domestic billing engine
│   ├── forecast.py              # Physics-constrained ML cooling-load forecaster
│   ├── optimizer.py             # Constrained tariff-cliff MILP optimizer (PuLP)
│   └── weather.py               # Open-Meteo ERA5 weather fetcher & offline loader
├── tests/
│   ├── __init__.py
│   ├── test_ewa_tariff.py       # Unit tests for billing math, cliff crossings, and validation
│   ├── test_forecast.py         # Unit & integration tests for weather CDD and forecaster
│   └── test_optimizer.py        # Unit & integration tests for MILP optimizer & constraints
├── GEMINI.md                    # Engineering rules & competition context
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.optimizer
python -m src.charts
```

---

## Build Log & Milestones

- **Dec 21, 2026 — Day 1:** Initialized project structure, implemented the deterministic 2026 EWA billing engine (`src/ewa_tariff.py`), defined contract-first JSON mock schemas (`data/`), and verified 11 `pytest` unit tests.
- **Dec 23, 2026 — Day 2:** Built the Open-Meteo ERA5 Bahrain weather pipeline (`src/weather.py`, `data/weather_bahrain.csv`) and physics-constrained ML cooling-load forecaster (`src/forecast.py`), expanding the suite to 19 passing `pytest` tests.
- **Dec 24, 2026 — Day 3:** Encoded the verified Bahrain v2 upgrade catalog (`data/upgrades_bahrain.json`), implemented the `PuLP` MILP tariff-cliff optimizer (`src/optimizer.py`) with vintage/eligibility/exclusivity constraints, generated both proposal PNGs (`outputs/`), and reached 27 passing `pytest` tests.
- **Jan 10, 2027 (Deadline):** Submit AIDTC 2027 proposal (6-slide deck + abstract with proof-of-concept simulation charts).
- **Feb 3, 2027 (Finals):** Live demo at Gulf University, Bahrain.
