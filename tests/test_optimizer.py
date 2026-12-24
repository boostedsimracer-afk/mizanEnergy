"""Unit and integration tests for the PuLP tariff-cliff MILP optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.forecast import CoolingForecastResult, MonthlyLoadSplit, forecast_cooling_load
from src.optimizer import (
    DEFAULT_UPGRADES_JSON,
    ShopConstraints,
    load_upgrades,
    optimize_budget_curve,
    optimize_upgrades,
)
from src.weather import DEFAULT_WEATHER_CSV, load_monthly_weather


def _make_synthetic_forecast(monthly_kwh: list[float], baseload: float = 3000.0) -> CoolingForecastResult:
    """Build a deterministic CoolingForecastResult for synthetic optimizer unit tests."""
    splits: list[MonthlyLoadSplit] = []
    for idx, kwh in enumerate(monthly_kwh):
        cooling = max(0.0, kwh - baseload)
        base = min(kwh, baseload)
        share = (100.0 * cooling / kwh) if kwh > 0 else 0.0
        splits.append(
            MonthlyLoadSplit(
                month=idx + 1,
                actual_kwh=kwh,
                baseload_kwh=base,
                cooling_kwh=cooling,
                predicted_kwh=kwh,
                residual_kwh=0.0,
                effective_cooling_share_pct=round(share, 2),
            )
        )
    total_kwh = sum(monthly_kwh)
    total_cool = sum(s.cooling_kwh for s in splits)
    total_base = sum(s.baseload_kwh for s in splits)
    return CoolingForecastResult(
        model_name="synthetic",
        base_temp_c=18.0,
        base_dew_point_c=12.0,
        baseload_monthly_kwh=baseload,
        cooling_sensitivity_kwh_per_cdd=1.0,
        dew_point_sensitivity=0.0,
        loocv_mae_kwh=0.0,
        loocv_rmse_kwh=0.0,
        in_sample_r2=1.0,
        monthly_splits=splits,
        total_annual_kwh=total_kwh,
        total_cooling_kwh=total_cool,
        total_baseload_kwh=total_base,
        cooling_share_annual_pct=round(100.0 * total_cool / total_kwh, 2),
    )


def test_zero_budget_selects_no_upgrades() -> None:
    """Budget of 0 BHD selects no upgrades and produces zero savings."""
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    forecast = _make_synthetic_forecast(
        [3400, 3250, 3800, 4700, 5850, 7100, 8200, 8450, 7600, 6100, 4500, 3600]
    )
    res = optimize_upgrades(forecast, upgrades, ShopConstraints(budget_bhd=0.0))
    assert res.solver_status == "Optimal"
    assert res.selected_upgrades == []
    assert res.total_capex_bhd == 0.0
    assert res.total_annual_opex_bhd == 0.0
    assert res.net_annual_savings_bhd == 0.0
    assert res.payback_months is None


def test_tariff_cliff_prioritization_summer_beats_flat() -> None:
    """With equal BD 600 cost and 6,000 kWh/yr saved, summer-only beats flat by BD 30/yr."""
    # 6 winter months in Tier 1 (3,500 kWh), 6 summer months deep in Tier 2 (7,000 kWh)
    monthly_kwh = [
        3500, 3500, 3500, 3500,
        7000, 7000, 7000, 7000, 7000, 7000,
        3500, 3500,
    ]
    forecast = _make_synthetic_forecast(monthly_kwh, baseload=3500.0)

    flat_upgrade = {
        "id": "FLAT_6000",
        "name": "Flat Year-Round 500 kWh/mo",
        "capex_bhd": 600.0,
        "annual_opex_bhd": 0.0,
        "lifespan_years": 10,
        "target": "fixed_kwh",
        "active_months": list(range(1, 13)),
        "monthly_kwh_offset": 500.0,
    }
    summer_upgrade = {
        "id": "SUMMER_6000",
        "name": "Summer-Only 1,000 kWh/mo (May-Oct)",
        "capex_bhd": 600.0,
        "annual_opex_bhd": 0.0,
        "lifespan_years": 10,
        "target": "fixed_kwh",
        "active_months": [5, 6, 7, 8, 9, 10],
        "monthly_kwh_offset": 1000.0,
    }

    res_both = optimize_upgrades(
        forecast, [flat_upgrade, summer_upgrade], ShopConstraints(budget_bhd=600.0)
    )
    res_flat_only = optimize_upgrades(
        forecast, [flat_upgrade], ShopConstraints(budget_bhd=600.0)
    )

    assert [u.id for u in res_both.selected_upgrades] == ["SUMMER_6000"]
    assert res_both.net_annual_savings_bhd == pytest.approx(192.000, abs=1e-3)
    assert res_flat_only.net_annual_savings_bhd == pytest.approx(162.000, abs=1e-3)
    assert (res_both.net_annual_savings_bhd - res_flat_only.net_annual_savings_bhd) == pytest.approx(
        30.000, abs=1e-3
    )


def test_budget_constraint_strictly_respected() -> None:
    """Year-1 spend (CapEx + OpEx) never exceeds budget across sweep."""
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    forecast = _make_synthetic_forecast(
        [3400, 3250, 3800, 4700, 5850, 7100, 8200, 8450, 7600, 6100, 4500, 3600]
    )
    budgets = [0, 50, 150, 350, 500, 1000, 1500, 2500, 3500]
    sweep = optimize_budget_curve(
        forecast, upgrades, budgets, ShopConstraints(budget_bhd=0.0)
    )
    for res in sweep:
        assert res.solver_status == "Optimal"
        assert (res.total_capex_bhd + res.total_annual_opex_bhd) <= res.budget_bhd + 1e-6


def test_mutual_exclusivity_ac_swap() -> None:
    """U7a and U7b share mutually_exclusive_group='ac_swap' and are never both picked."""
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    forecast = _make_synthetic_forecast(
        [4100, 3950, 4450, 5300, 6700, 7950, 9100, 9300, 8350, 6800, 4900, 4250]
    )
    res = optimize_upgrades(forecast, upgrades, ShopConstraints(budget_bhd=5000.0))
    selected_ids = {u.id for u in res.selected_upgrades}
    assert not ({"U7a", "U7b"}.issubset(selected_ids))
    assert "U7b" in selected_ids


def test_eligibility_gates_roof_and_door() -> None:
    """has_roof_access=False excludes U6/U8; has_high_traffic_door=False excludes U4."""
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    forecast = _make_synthetic_forecast(
        [4100, 3950, 4450, 5300, 6700, 7950, 9100, 9300, 8350, 6800, 4900, 4250]
    )

    no_roof = optimize_upgrades(
        forecast,
        upgrades,
        ShopConstraints(budget_bhd=5000.0, has_roof_access=False),
    )
    no_roof_ids = {u.id for u in no_roof.selected_upgrades}
    assert "U6" not in no_roof_ids
    assert "U8" not in no_roof_ids

    no_door = optimize_upgrades(
        forecast,
        upgrades,
        ShopConstraints(budget_bhd=5000.0, has_high_traffic_door=False),
    )
    no_door_ids = {u.id for u in no_door.selected_upgrades}
    assert "U4" not in no_door_ids


def test_vintage_gate_post_2017_ac_reduces_u7b_savings() -> None:
    """Post-2017 AC vintage produces strictly smaller U7b savings than pre-2017 AC."""
    upgrades = [u for u in load_upgrades(DEFAULT_UPGRADES_JSON) if u["id"] == "U7b"]
    forecast = _make_synthetic_forecast(
        [3400, 3250, 3800, 4700, 5850, 7100, 8200, 8450, 7600, 6100, 4500, 3600]
    )

    pre_2017 = optimize_upgrades(
        forecast,
        upgrades,
        ShopConstraints(budget_bhd=1500.0, has_pre_2017_ac=True),
    )
    post_2017 = optimize_upgrades(
        forecast,
        upgrades,
        ShopConstraints(budget_bhd=1500.0, has_pre_2017_ac=False),
    )

    assert [u.id for u in pre_2017.selected_upgrades] == ["U7b"]
    assert [u.id for u in post_2017.selected_upgrades] == ["U7b"]
    assert post_2017.net_annual_savings_bhd < pre_2017.net_annual_savings_bhd


def test_negative_budget_raises_value_error() -> None:
    """Negative budget must raise ValueError."""
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    forecast = _make_synthetic_forecast([4000.0] * 12)
    with pytest.raises(ValueError):
        optimize_upgrades(forecast, upgrades, ShopConstraints(budget_bhd=-100.0))


def test_integration_all_mock_smes_with_verified_catalog() -> None:
    """Run full Day 2 + Day 3 pipeline on all 3 mock SMEs with verified v2 catalog."""
    if not Path(DEFAULT_WEATHER_CSV).exists():
        pytest.skip("data/weather_bahrain.csv not available.")

    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    profiles_path = (
        Path(__file__).resolve().parent.parent / "data" / "sme_profiles_mock.json"
    )
    with profiles_path.open("r", encoding="utf-8") as fh:
        profiles = json.load(fh)

    for profile in profiles:
        forecast = forecast_cooling_load(profile["monthly_kwh"], weather_df)
        res = optimize_upgrades(
            forecast_result=forecast,
            upgrades=upgrades,
            constraints=ShopConstraints(budget_bhd=1500.0),
            monthly_water_m3=profile.get("monthly_water_m3"),
        )
        assert res.solver_status == "Optimal"
        assert res.net_annual_savings_bhd >= 0.0
        expected_5yr = round(5.0 * res.net_annual_savings_bhd - res.total_capex_bhd, 3)
        assert res.five_year_net_profit_bhd == pytest.approx(expected_5yr, abs=1e-3)
