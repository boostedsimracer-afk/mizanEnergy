# MizanEnergy — Project Context & Engineering Rules

**Competition:** AIDTC 2027 (Gulf University, Bahrain) — Track: *Design Optimization through Data-Driven Insights*  
**Scope:** 100% software-only AI & mathematical optimization tool for Bahraini SMEs (cafés, clinics, shops). Zero LLM brain, zero IoT/hardware dependencies.

---

## 2026 Bahrain EWA Commercial Tariff (Ministerial Decision No. 2 of 2025)

Effective **January 1, 2026** (`1 BHD = 1,000 fils`):

- **Electricity:** `22 fils/kWh` (`0.022 BHD/kWh`) for the first `5,000 kWh/month`; `32 fils/kWh` (`0.032 BHD/kWh`, +45% tariff cliff) for every kWh above `5,000 kWh/month`.
- **Water:** `775 fils/m³` (`0.775 BHD/m³`) flat.
- **Sewage (non-domestic):** `20%` fee.
- **Admin Fee:** `1.000 BHD/month` per service account (VAT included).

---

## System Architecture

1. **`src/ewa_tariff.py` — Deterministic 2026 EWA Billing Engine**
   - Exact BHD billing math, tariff-cliff penalty tracking, and marginal savings calculations.
2. **`src/forecast.py` — ML Cooling-Load Forecaster**
   - Uses `scikit-learn` with Bahrain weather data (temperature/humidity) + 12-month SME bills to separate steady baseload (fridges, lights) from weather-driven summer AC cooling load.
3. **`src/optimizer.py` — Constrained Tariff-Cliff Optimizer**
   - Uses Mixed-Integer Linear Programming (`PuLP`) to select the optimal combination of Bahraini energy upgrades within a business's BHD budget—maximizing annual BHD saved (prioritizing 32-fils cliff reduction) and computing exact payback timelines in months.
4. **Interactive "What-If" Web Dashboard**
   - Lets SME owners adjust budgets/AC settings and view before-vs-after monthly bill charts and BHD payback timelines.

---

## Engineering Rules & Constraints

- **Contract-First Data Design:** Define clean JSON/CSV schemas and build with mock data now so verified Bahraini BHD upgrade costs and SME profiles (due Dec 24) can be swapped in with zero refactors.
- **Code Quality:** Modular, strongly typed, cleanly documented Python.
- **Testing:** Unit-tested with `pytest`.
- **Currency Precision:** All currency values in **BHD**, rounded to **3 decimal places**.
- **Software-Only:** No hardware/IoT dependencies and no LLM wrapper logic.

---

## Key Deadlines

- **Dec 24, 2026:** Verified Bahraini BHD upgrade costs and SME profiles from teammates.
- **Jan 10, 2027:** Proposal submission (6-slide PPT + abstract with proof-of-concept simulation charts).
- **Feb 3, 2027:** Live finals demo.
