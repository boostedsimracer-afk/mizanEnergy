"""Bahrain historical weather pipeline and Cooling Degree Days (CDD) loader.

Data Source & Attribution:
    Historical hourly weather data for Manama, Bahrain (26.2154 N, 50.5832 E)
    is retrieved from the Open-Meteo Historical Weather API (ERA5 reanalysis),
    licensed under Creative Commons Attribution 4.0 International (CC BY 4.0):
    https://open-meteo.com/en/docs/historical-weather-api
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MANAMA_LAT = 26.2154
MANAMA_LON = 50.5832
BAHRAIN_TZ = "Asia/Bahrain"
DEFAULT_START_DATE = "2023-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_BASE_TEMP_C = 18.0
DEFAULT_WEATHER_CSV = Path(__file__).resolve().parent.parent / "data" / "weather_bahrain.csv"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
]


def compute_monthly_cdd(
    daily_temps_c: Iterable[float],
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
) -> float:
    """Compute monthly Cooling Degree Days (CDD) from daily mean temperatures.

    Each day contributes ``max(0.0, daily_temp - base_temp_c)``.
    """
    cdd = sum(max(0.0, float(temp) - base_temp_c) for temp in daily_temps_c)
    return round(cdd, 3)


def fetch_bahrain_hourly_weather(
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    latitude: float = MANAMA_LAT,
    longitude: float = MANAMA_LON,
    timezone: str = BAHRAIN_TZ,
    timeout_s: int = 30,
) -> pd.DataFrame:
    """Fetch hourly Manama weather from Open-Meteo's ERA5 archive API."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": timezone,
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()

    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError("Open-Meteo response missing 'hourly' weather payload.")

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def aggregate_hourly_to_monthly(
    hourly_df: pd.DataFrame,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
) -> pd.DataFrame:
    """Aggregate hourly weather readings into monthly Bahrain weather & CDD rows."""
    required_cols = {"time", *HOURLY_VARIABLES}
    missing = required_cols - set(hourly_df.columns)
    if missing:
        raise ValueError(f"hourly_df missing required columns: {sorted(missing)}")

    df = hourly_df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month

    daily = (
        df.groupby(["year", "month", "date"], as_index=False)
        .agg(
            daily_temp_c=("temperature_2m", "mean"),
            daily_humidity_pct=("relative_humidity_2m", "mean"),
            daily_dew_point_c=("dew_point_2m", "mean"),
            daily_apparent_temp_c=("apparent_temperature", "mean"),
        )
    )

    monthly = (
        daily.groupby(["year", "month"], as_index=False)
        .agg(
            days=("date", "count"),
            avg_temp_c=("daily_temp_c", "mean"),
            avg_humidity_pct=("daily_humidity_pct", "mean"),
            avg_dew_point_c=("daily_dew_point_c", "mean"),
            avg_apparent_temp_c=("daily_apparent_temp_c", "mean"),
            monthly_cdd_18=(
                "daily_temp_c",
                lambda s: compute_monthly_cdd(s, base_temp_c=base_temp_c),
            ),
        )
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )

    round_cols = [
        "avg_temp_c",
        "avg_humidity_pct",
        "avg_dew_point_c",
        "avg_apparent_temp_c",
        "monthly_cdd_18",
    ]
    monthly[round_cols] = monthly[round_cols].round(3)
    return monthly


def save_bahrain_weather_csv(
    csv_path: str | Path = DEFAULT_WEATHER_CSV,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
) -> pd.DataFrame:
    """Fetch 2023-2025 Manama ERA5 weather and save monthly aggregates to CSV."""
    hourly_df = fetch_bahrain_hourly_weather(start_date=start_date, end_date=end_date)
    monthly_df = aggregate_hourly_to_monthly(hourly_df, base_temp_c=base_temp_c)

    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    monthly_df.to_csv(out_path, index=False)
    return monthly_df


def load_monthly_weather(
    csv_path: str | Path = DEFAULT_WEATHER_CSV,
    year: int | None = None,
) -> pd.DataFrame:
    """Load 12-month Bahrain weather from a local CSV without internet access.

    Args:
        csv_path: Path to the monthly weather CSV file.
        year: Specific year to filter (e.g., 2024). If None, returns the
            12-month multi-year average profile across all available years.

    Returns:
        DataFrame with 12 rows sorted by month (1..12).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Weather CSV not found: {path}")

    df = pd.read_csv(path)
    if year is not None:
        filtered = df[df["year"] == year].sort_values("month").reset_index(drop=True)
        if len(filtered) != 12:
            raise ValueError(
                f"Expected 12 months for year={year}, found {len(filtered)}."
            )
        return filtered

    averaged = (
        df.groupby("month", as_index=False)
        .agg(
            days=("days", "mean"),
            avg_temp_c=("avg_temp_c", "mean"),
            avg_humidity_pct=("avg_humidity_pct", "mean"),
            avg_dew_point_c=("avg_dew_point_c", "mean"),
            avg_apparent_temp_c=("avg_apparent_temp_c", "mean"),
            monthly_cdd_18=("monthly_cdd_18", "mean"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    averaged["days"] = averaged["days"].round(1)
    averaged[
        [
            "avg_temp_c",
            "avg_humidity_pct",
            "avg_dew_point_c",
            "avg_apparent_temp_c",
            "monthly_cdd_18",
        ]
    ] = averaged[
        [
            "avg_temp_c",
            "avg_humidity_pct",
            "avg_dew_point_c",
            "avg_apparent_temp_c",
            "monthly_cdd_18",
        ]
    ].round(3)

    if len(averaged) != 12:
        raise ValueError(f"Expected 12 months in weather CSV, found {len(averaged)}.")
    return averaged


if __name__ == "__main__":
    weather_df = save_bahrain_weather_csv()
    print(
        f"Saved {len(weather_df)} monthly rows "
        f"({weather_df['year'].min()}-{weather_df['year'].max()}) to {DEFAULT_WEATHER_CSV}"
    )
    profile_12m = load_monthly_weather(DEFAULT_WEATHER_CSV)
    print("\nManama 12-Month Multi-Year Average Profile:")
    print(profile_12m.to_string(index=False))
