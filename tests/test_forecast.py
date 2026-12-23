"""Unit and integration tests for Bahrain weather pipeline and cooling forecaster."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import forecast_cooling_load
from src.weather import DEFAULT_WEATHER_CSV, compute_monthly_cdd, load_monthly_weather


def _make_bahrain_like_weather() -> pd.DataFrame:
    """Create a realistic 12-month Bahrain weather fixture for deterministic tests."""
    return pd.DataFrame(
        {
            "month": list(range(1, 13)),
            "avg_temp_c": [17.5, 18.8, 22.1, 26.8, 31.5, 34.4, 36.2, 36.5, 34.1, 30.2, 24.8, 19.6],
            "avg_dew_point_c": [11.0, 11.5, 13.0, 15.2, 17.5, 19.0, 21.8, 23.5, 22.0, 18.5, 14.8, 12.0],
            "monthly_cdd_18": [12.0, 30.0, 125.0, 264.0, 418.0, 492.0, 564.0, 573.0, 483.0, 378.0, 204.0, 55.0],
        }
    )


def test_compute_monthly_cdd() -> None:
    """Temperatures <= base_temp contribute 0; warmer days sum exact excess."""
    daily_temps = [15.0, 18.0, 20.5, 25.0]
    assert compute_monthly_cdd(daily_temps, base_temp_c=18.0) == 9.5


def test_synthetic_recovery_cdd_only() -> None:
    """Zero-noise linear CDD signal recovers exact baseload, slope, and cdd_only."""
    weather_df = _make_bahrain_like_weather()
    true_baseload = 3200.0
    true_slope = 8.0
    monthly_kwh = (
        true_baseload + true_slope * weather_df["monthly_cdd_18"].to_numpy()
    ).tolist()

    result = forecast_cooling_load(monthly_kwh, weather_df)
    assert result.model_name == "cdd_only"
    assert result.baseload_monthly_kwh == pytest.approx(true_baseload, abs=1e-2)
    assert result.cooling_sensitivity_kwh_per_cdd == pytest.approx(true_slope, abs=1e-3)
    assert result.loocv_mae_kwh == pytest.approx(0.0, abs=1e-2)
    assert result.in_sample_r2 == pytest.approx(1.0, abs=1e-4)


def test_physics_invariant_nonnegative_with_noise() -> None:
    """Baseload and cooling slope remain non-negative under mild measurement noise."""
    weather_df = _make_bahrain_like_weather()
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 120.0, size=12)
    monthly_kwh = np.maximum(
        0.0, 2800.0 + 7.5 * weather_df["monthly_cdd_18"].to_numpy() + noise
    ).tolist()

    result = forecast_cooling_load(monthly_kwh, weather_df)
    assert result.baseload_monthly_kwh >= 0.0
    assert result.cooling_sensitivity_kwh_per_cdd >= 0.0
    assert result.dew_point_sensitivity >= 0.0


def test_monthly_decomposition_identity() -> None:
    """baseload_kwh + cooling_kwh + residual_kwh == actual_kwh for every month."""
    weather_df = _make_bahrain_like_weather()
    monthly_kwh = [
        3400, 3250, 3800, 4700, 5850, 7100,
        8200, 8450, 7600, 6100, 4500, 3600,
    ]
    result = forecast_cooling_load(monthly_kwh, weather_df)

    for split in result.monthly_splits:
        reconstructed = split.baseload_kwh + split.cooling_kwh + split.residual_kwh
        assert reconstructed == pytest.approx(split.actual_kwh, abs=0.01)


@pytest.mark.parametrize(
    "bad_kwh",
    [
        [3000.0] * 11,
        [3000.0] * 13,
        [3000.0] * 11 + [-10.0],
    ],
)
def test_invalid_inputs_raise_value_error(bad_kwh: list[float]) -> None:
    """Wrong length or negative kWh must raise ValueError."""
    weather_df = _make_bahrain_like_weather()
    with pytest.raises(ValueError):
        forecast_cooling_load(bad_kwh, weather_df)


def test_integration_real_weather_and_mock_profiles() -> None:
    """Run forecaster on real Bahrain CSV + all mock SME profiles when CSV exists."""
    if not Path(DEFAULT_WEATHER_CSV).exists():
        pytest.skip("data/weather_bahrain.csv not generated yet.")

    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    profiles_path = (
        Path(__file__).resolve().parent.parent / "data" / "sme_profiles_mock.json"
    )
    with profiles_path.open("r", encoding="utf-8") as fh:
        profiles = json.load(fh)

    for profile in profiles:
        result = forecast_cooling_load(profile["monthly_kwh"], weather_df)
        assert np.isfinite(result.loocv_mae_kwh)
        assert np.isfinite(result.in_sample_r2)
        assert 0.0 <= result.cooling_share_annual_pct <= 100.0
