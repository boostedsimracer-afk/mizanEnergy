"""Deterministic 2026 Bahrain EWA non-domestic billing engine.

Implements Ministerial Decision No. 2 of 2025 (effective January 1, 2026)
for commercial SMEs in Bahrain. All currency values are in BHD rounded to
3 decimal places (1 BHD = 1,000 fils).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

TIER1_LIMIT_KWH: float = 5000.0
TIER1_RATE_BHD: float = 0.022
TIER2_RATE_BHD: float = 0.032
WATER_RATE_BHD: float = 0.775
SEWAGE_FEE_RATE: float = 0.20
ADMIN_FEE_PER_ACCOUNT_BHD: float = 1.000


def _round_bhd(value: float | Decimal) -> float:
    """Round a BHD currency value to 3 decimal places using half-up rounding."""
    quantized = Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return float(quantized)


def _electricity_cost_bhd(kwh: float) -> tuple[float, float, float, float]:
    """Return (tier1_kwh, tier2_kwh, electricity_bhd, cliff_penalty_bhd)."""
    tier1_kwh = min(kwh, TIER1_LIMIT_KWH)
    tier2_kwh = max(0.0, kwh - TIER1_LIMIT_KWH)

    elec_dec = (
        Decimal(str(tier1_kwh)) * Decimal(str(TIER1_RATE_BHD))
        + Decimal(str(tier2_kwh)) * Decimal(str(TIER2_RATE_BHD))
    )
    electricity_bhd = _round_bhd(elec_dec)

    cliff_spread = Decimal(str(TIER2_RATE_BHD)) - Decimal(str(TIER1_RATE_BHD))
    cliff_penalty_bhd = _round_bhd(Decimal(str(tier2_kwh)) * cliff_spread)

    return tier1_kwh, tier2_kwh, electricity_bhd, cliff_penalty_bhd


@dataclass(frozen=True)
class MonthlyBill:
    """Itemized monthly EWA non-domestic utility bill in BHD."""

    kwh: float
    water_m3: float
    has_water_account: bool
    tier1_kwh: float
    tier2_kwh: float
    electricity_bhd: float
    cliff_penalty_bhd: float
    blended_elec_fils: float
    water_bhd: float
    sewage_bhd: float
    admin_bhd: float
    total_bhd: float


@dataclass(frozen=True)
class AnnualBill:
    """12-month EWA utility summary with monthly breakdowns and annual totals."""

    monthly_bills: list[MonthlyBill]
    total_bhd: float
    total_kwh: float
    total_water_m3: float
    total_cliff_penalty_bhd: float
    months_over_cliff: int


def calculate_monthly_bill(
    kwh: float,
    water_m3: float = 0.0,
    has_water_account: bool = True,
) -> MonthlyBill:
    """Calculate the exact 2026 Bahrain non-domestic EWA monthly bill.

    Args:
        kwh: Monthly electricity consumption in kWh (must be >= 0).
        water_m3: Monthly water consumption in m³ (must be >= 0).
        has_water_account: Whether the premises has an active water account
            (adds 1.000 BHD/month admin fee in addition to the 1.000 BHD
            electricity account admin fee).

    Returns:
        MonthlyBill dataclass with itemized BHD charges rounded to 3 decimals.

    Raises:
        ValueError: If kwh < 0, water_m3 < 0, or water_m3 > 0 without a water account.
    """
    if kwh < 0:
        raise ValueError(f"kwh must be non-negative, got {kwh}.")
    if water_m3 < 0:
        raise ValueError(f"water_m3 must be non-negative, got {water_m3}.")
    if not has_water_account and water_m3 > 0:
        raise ValueError("water_m3 cannot be positive when has_water_account is False.")

    tier1_kwh, tier2_kwh, electricity_bhd, cliff_penalty_bhd = _electricity_cost_bhd(kwh)

    blended_elec_fils = (
        round((electricity_bhd * 1000.0) / kwh, 2) if kwh > 0 else 0.0
    )

    water_dec = Decimal(str(water_m3)) * Decimal(str(WATER_RATE_BHD))
    water_bhd = _round_bhd(water_dec)
    sewage_bhd = _round_bhd(Decimal(str(water_bhd)) * Decimal(str(SEWAGE_FEE_RATE)))

    account_count = 2 if has_water_account else 1
    admin_bhd = _round_bhd(account_count * ADMIN_FEE_PER_ACCOUNT_BHD)

    total_bhd = _round_bhd(
        Decimal(str(electricity_bhd))
        + Decimal(str(water_bhd))
        + Decimal(str(sewage_bhd))
        + Decimal(str(admin_bhd))
    )

    return MonthlyBill(
        kwh=kwh,
        water_m3=water_m3,
        has_water_account=has_water_account,
        tier1_kwh=tier1_kwh,
        tier2_kwh=tier2_kwh,
        electricity_bhd=electricity_bhd,
        cliff_penalty_bhd=cliff_penalty_bhd,
        blended_elec_fils=blended_elec_fils,
        water_bhd=water_bhd,
        sewage_bhd=sewage_bhd,
        admin_bhd=admin_bhd,
        total_bhd=total_bhd,
    )


def calculate_annual_bill(
    monthly_kwh: list[float],
    monthly_water_m3: list[float] | None = None,
    has_water_account: bool = True,
) -> AnnualBill:
    """Calculate a 12-month EWA bill breakdown and annual summary.

    Args:
        monthly_kwh: List of 12 monthly electricity readings in kWh.
        monthly_water_m3: Optional list of 12 monthly water readings in m³.
            Defaults to 0.0 m³ for each month if omitted.
        has_water_account: Whether the premises has an active water account.

    Returns:
        AnnualBill dataclass with monthly breakdowns and annual totals.

    Raises:
        ValueError: If monthly_kwh does not contain 12 values, if monthly_water_m3
            length does not match monthly_kwh, or if any reading is negative.
    """
    if len(monthly_kwh) != 12:
        raise ValueError(
            f"monthly_kwh must contain exactly 12 months, got {len(monthly_kwh)}."
        )

    if monthly_water_m3 is None:
        water_readings = [0.0] * 12
    else:
        if len(monthly_water_m3) != 12:
            raise ValueError(
                "monthly_water_m3 must contain exactly 12 months, "
                f"got {len(monthly_water_m3)}."
            )
        water_readings = monthly_water_m3

    monthly_bills = [
        calculate_monthly_bill(
            kwh=kwh,
            water_m3=water,
            has_water_account=has_water_account,
        )
        for kwh, water in zip(monthly_kwh, water_readings)
    ]

    total_bhd = _round_bhd(sum(Decimal(str(b.total_bhd)) for b in monthly_bills))
    total_kwh = round(sum(b.kwh for b in monthly_bills), 3)
    total_water_m3 = round(sum(b.water_m3 for b in monthly_bills), 3)
    total_cliff_penalty_bhd = _round_bhd(
        sum(Decimal(str(b.cliff_penalty_bhd)) for b in monthly_bills)
    )
    months_over_cliff = sum(1 for b in monthly_bills if b.kwh > TIER1_LIMIT_KWH)

    return AnnualBill(
        monthly_bills=monthly_bills,
        total_bhd=total_bhd,
        total_kwh=total_kwh,
        total_water_m3=total_water_m3,
        total_cliff_penalty_bhd=total_cliff_penalty_bhd,
        months_over_cliff=months_over_cliff,
    )


def marginal_savings_bhd(current_kwh: float, saved_kwh: float) -> float:
    """Calculate exact monthly BHD saved by reducing electricity consumption.

    Accounts for the 5,000 kWh tariff cliff when consumption drops from
    Tier 2 (0.032 BHD/kWh) into Tier 1 (0.022 BHD/kWh).

    Args:
        current_kwh: Baseline monthly electricity consumption in kWh (>= 0).
        saved_kwh: Electricity reduction in kWh (>= 0).

    Returns:
        Exact electricity bill savings in BHD rounded to 3 decimal places.

    Raises:
        ValueError: If current_kwh or saved_kwh is negative.
    """
    if current_kwh < 0:
        raise ValueError(f"current_kwh must be non-negative, got {current_kwh}.")
    if saved_kwh < 0:
        raise ValueError(f"saved_kwh must be non-negative, got {saved_kwh}.")

    new_kwh = max(0.0, current_kwh - saved_kwh)
    _, _, before_bhd, _ = _electricity_cost_bhd(current_kwh)
    _, _, after_bhd, _ = _electricity_cost_bhd(new_kwh)

    return _round_bhd(Decimal(str(before_bhd)) - Decimal(str(after_bhd)))
