"""ML cooling-load forecaster separating SME baseload from summer AC load.

Uses physics-constrained linear regression (non-negative baseload and cooling
slopes) with Leave-One-Out Cross-Validation (LOOCV) to select between a
CDD-only model and a CDD + dew-point latent-load model.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut

from src.weather import DEFAULT_BASE_TEMP_C, DEFAULT_WEATHER_CSV, load_monthly_weather

DEFAULT_BASE_DEW_POINT_C = 12.0
MODEL_TIE_TOLERANCE_MAE_KWH = 10.0


@dataclass(frozen=True)
class MonthlyLoadSplit:
    """Monthly decomposition of electricity demand into baseload and AC cooling."""

    month: int
    actual_kwh: float
    baseload_kwh: float
    cooling_kwh: float
    predicted_kwh: float
    residual_kwh: float
    effective_cooling_share_pct: float


@dataclass(frozen=True)
class CoolingForecastResult:
    """Selected cooling-load model diagnostics and 12-month decomposition."""

    model_name: str
    base_temp_c: float
    base_dew_point_c: float
    baseload_monthly_kwh: float
    cooling_sensitivity_kwh_per_cdd: float
    dew_point_sensitivity: float
    loocv_mae_kwh: float
    loocv_rmse_kwh: float
    in_sample_r2: float
    monthly_splits: list[MonthlyLoadSplit]
    total_annual_kwh: float
    total_cooling_kwh: float
    total_baseload_kwh: float
    cooling_share_annual_pct: float


def _fit_nonnegative_linear(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit linear regression enforcing intercept >= 0 and all slopes >= 0."""
    model = LinearRegression(positive=True, fit_intercept=True)
    model.fit(X, y)
    intercept = float(model.intercept_)
    coefs = np.maximum(0.0, np.asarray(model.coef_, dtype=float))

    if intercept < 0.0:
        no_intercept = LinearRegression(positive=True, fit_intercept=False)
        no_intercept.fit(X, y)
        intercept = 0.0
        coefs = np.maximum(0.0, np.asarray(no_intercept.coef_, dtype=float))

    return intercept, coefs


def _evaluate_loocv(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (LOOCV MAE, LOOCV RMSE) in kWh for physics-constrained linear model."""
    loo = LeaveOneOut()
    abs_errors: list[float] = []
    sq_errors: list[float] = []

    for train_idx, test_idx in loo.split(X):
        intercept, coefs = _fit_nonnegative_linear(X[train_idx], y[train_idx])
        pred = float(intercept + X[test_idx[0]] @ coefs)
        err = float(y[test_idx[0]]) - pred
        abs_errors.append(abs(err))
        sq_errors.append(err * err)

    mae = float(np.mean(abs_errors))
    rmse = float(math.sqrt(np.mean(sq_errors)))
    return mae, rmse


def _validate_inputs(monthly_kwh: Sequence[float], weather_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Validate 12-month electricity and weather inputs."""
    if len(monthly_kwh) != 12:
        raise ValueError(
            f"monthly_kwh must contain exactly 12 values, got {len(monthly_kwh)}."
        )

    y = np.asarray(monthly_kwh, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("monthly_kwh contains non-finite values.")
    if np.any(y < 0.0):
        raise ValueError("monthly_kwh values must be non-negative.")

    required_cols = {"month", "monthly_cdd_18", "avg_dew_point_c"}
    missing = required_cols - set(weather_df.columns)
    if missing:
        raise ValueError(f"weather_df missing required columns: {sorted(missing)}")
    if len(weather_df) != 12:
        raise ValueError(
            f"weather_df must contain exactly 12 monthly rows, got {len(weather_df)}."
        )

    aligned = weather_df.sort_values("month").reset_index(drop=True)
    if list(aligned["month"].astype(int)) != list(range(1, 13)):
        raise ValueError("weather_df 'month' column must contain months 1 through 12.")

    return y, aligned


def forecast_cooling_load(
    monthly_kwh: Sequence[float],
    weather_df: pd.DataFrame,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    base_dew_point_c: float = DEFAULT_BASE_DEW_POINT_C,
) -> CoolingForecastResult:
    """Decompose 12-month electricity bills into baseload and AC cooling load.

    Compares two physics-constrained models using LOOCV MAE:
      - ``cdd_only``: kWh ~ baseload + c * monthly_cdd_18
      - ``cdd_plus_dew_point``: kWh ~ baseload + c1 * monthly_cdd_18 + c2 * max(0, dew_point - base_dew_point_c)

    Defaults to ``cdd_only`` on ties or near-ties (< 10 kWh MAE improvement).
    """
    y, aligned = _validate_inputs(monthly_kwh, weather_df)

    cdd = np.maximum(0.0, aligned["monthly_cdd_18"].to_numpy(dtype=float))
    dew_excess = np.maximum(
        0.0, aligned["avg_dew_point_c"].to_numpy(dtype=float) - base_dew_point_c
    )

    X_cdd = cdd.reshape(-1, 1)
    X_cdd_dew = np.column_stack([cdd, dew_excess])

    mae_a, rmse_a = _evaluate_loocv(X_cdd, y)
    mae_b, rmse_b = _evaluate_loocv(X_cdd_dew, y)

    if mae_b + MODEL_TIE_TOLERANCE_MAE_KWH < mae_a:
        model_name = "cdd_plus_dew_point"
        X_selected = X_cdd_dew
        loocv_mae, loocv_rmse = mae_b, rmse_b
    else:
        model_name = "cdd_only"
        X_selected = X_cdd
        loocv_mae, loocv_rmse = mae_a, rmse_a

    intercept, coefs = _fit_nonnegative_linear(X_selected, y)
    cooling_sens = float(coefs[0])
    dew_sens = float(coefs[1]) if len(coefs) > 1 else 0.0

    y_pred = intercept + X_selected @ coefs
    in_sample_r2 = float(r2_score(y, y_pred))

    monthly_splits: list[MonthlyLoadSplit] = []
    for idx in range(12):
        month_num = int(aligned.loc[idx, "month"])
        actual = float(y[idx])
        baseload = float(intercept)
        cooling = float(X_selected[idx] @ coefs)
        predicted = baseload + cooling
        residual = actual - predicted
        share_pct = (100.0 * cooling / predicted) if predicted > 0.0 else 0.0

        monthly_splits.append(
            MonthlyLoadSplit(
                month=month_num,
                actual_kwh=round(actual, 3),
                baseload_kwh=round(baseload, 3),
                cooling_kwh=round(cooling, 3),
                predicted_kwh=round(predicted, 3),
                residual_kwh=round(residual, 3),
                effective_cooling_share_pct=round(share_pct, 2),
            )
        )

    total_annual = float(np.sum(y))
    total_baseload = float(intercept * 12.0)
    total_cooling = float(np.sum(X_selected @ coefs))
    total_predicted = total_baseload + total_cooling
    cooling_share_annual = (
        (100.0 * total_cooling / total_predicted) if total_predicted > 0.0 else 0.0
    )

    return CoolingForecastResult(
        model_name=model_name,
        base_temp_c=base_temp_c,
        base_dew_point_c=base_dew_point_c,
        baseload_monthly_kwh=round(intercept, 3),
        cooling_sensitivity_kwh_per_cdd=round(cooling_sens, 4),
        dew_point_sensitivity=round(dew_sens, 4),
        loocv_mae_kwh=round(loocv_mae, 2),
        loocv_rmse_kwh=round(loocv_rmse, 2),
        in_sample_r2=round(in_sample_r2, 4),
        monthly_splits=monthly_splits,
        total_annual_kwh=round(total_annual, 3),
        total_cooling_kwh=round(total_cooling, 3),
        total_baseload_kwh=round(total_baseload, 3),
        cooling_share_annual_pct=round(cooling_share_annual, 2),
    )


def _run_mock_demo() -> None:
    """Load Bahrain weather and run cooling-load decomposition on mock SMEs."""
    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    profiles_path = (
        Path(__file__).resolve().parent.parent / "data" / "sme_profiles_mock.json"
    )
    with profiles_path.open("r", encoding="utf-8") as fh:
        profiles = json.load(fh)

    rows = []
    for profile in profiles:
        res = forecast_cooling_load(profile["monthly_kwh"], weather_df)
        rows.append(
            {
                "SME": profile["name"],
                "Type": profile["business_type"],
                "Selected Model": res.model_name,
                "LOOCV MAE (kWh)": res.loocv_mae_kwh,
                "R^2": res.in_sample_r2,
                "Baseload (kWh/mo)": res.baseload_monthly_kwh,
                "Annual Cooling Share (%)": res.cooling_share_annual_pct,
            }
        )

    summary_df = pd.DataFrame(rows)
    print("\nMizanEnergy Cooling-Load Forecast Summary (2023-2025 Manama Weather):")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    _run_mock_demo()
