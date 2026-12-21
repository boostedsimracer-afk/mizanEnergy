"""Unit tests for the 2026 Bahrain EWA non-domestic billing engine."""

import pytest

from src.ewa_tariff import (
    calculate_annual_bill,
    calculate_monthly_bill,
    marginal_savings_bhd,
)


def test_monthly_bill_below_cliff() -> None:
    """4,000 kWh and 80 m3 stays in Tier 1 with zero cliff penalty."""
    bill = calculate_monthly_bill(kwh=4000, water_m3=80)
    assert bill.tier1_kwh == 4000.0
    assert bill.tier2_kwh == 0.0
    assert bill.electricity_bhd == 88.000
    assert bill.cliff_penalty_bhd == 0.000
    assert bill.water_bhd == 62.000
    assert bill.sewage_bhd == 12.400
    assert bill.admin_bhd == 2.000
    assert bill.total_bhd == 164.400


def test_monthly_bill_above_cliff() -> None:
    """8,000 kWh and 100 m3 triggers Tier 2 tariff cliff and 25.75 blended fils."""
    bill = calculate_monthly_bill(kwh=8000, water_m3=100)
    assert bill.tier1_kwh == 5000.0
    assert bill.tier2_kwh == 3000.0
    assert bill.electricity_bhd == 206.000
    assert bill.cliff_penalty_bhd == 30.000
    assert bill.blended_elec_fils == 25.75
    assert bill.water_bhd == 77.500
    assert bill.sewage_bhd == 15.500
    assert bill.admin_bhd == 2.000
    assert bill.total_bhd == 301.000


def test_monthly_bill_no_water_account() -> None:
    """5,000 kWh with no water account charges only 1.000 BHD admin fee."""
    bill = calculate_monthly_bill(kwh=5000, water_m3=0, has_water_account=False)
    assert bill.electricity_bhd == 110.000
    assert bill.cliff_penalty_bhd == 0.000
    assert bill.water_bhd == 0.000
    assert bill.sewage_bhd == 0.000
    assert bill.admin_bhd == 1.000
    assert bill.total_bhd == 111.000


def test_marginal_savings_crossing_cliff() -> None:
    """Dropping from 5,500 to 4,500 kWh saves 500*0.032 + 500*0.022 = 27.000 BHD."""
    saved = marginal_savings_bhd(current_kwh=5500, saved_kwh=1000)
    assert saved == 27.000


def test_marginal_savings_clamped_at_zero() -> None:
    """Savings larger than current_kwh clamp consumption at 0 kWh."""
    saved = marginal_savings_bhd(current_kwh=1000, saved_kwh=2500)
    assert saved == 22.000


@pytest.mark.parametrize(
    ("kwh", "water_m3"),
    [
        (-1, 0),
        (-0.001, 10),
        (1000, -5),
    ],
)
def test_negative_monthly_inputs_raise_value_error(kwh: float, water_m3: float) -> None:
    """Negative electricity or water inputs must raise ValueError."""
    with pytest.raises(ValueError):
        calculate_monthly_bill(kwh=kwh, water_m3=water_m3)


def test_negative_marginal_savings_inputs_raise_value_error() -> None:
    """Negative inputs to marginal_savings_bhd must raise ValueError."""
    with pytest.raises(ValueError):
        marginal_savings_bhd(current_kwh=-100, saved_kwh=50)
    with pytest.raises(ValueError):
        marginal_savings_bhd(current_kwh=100, saved_kwh=-50)


def test_annual_bill_summary() -> None:
    """12-month bill aggregates totals and counts months strictly over 5,000 kWh."""
    monthly_kwh = [
        4000, 4000, 4500, 5000, 5500, 6500,
        8000, 8000, 7000, 5200, 4800, 4000,
    ]
    annual = calculate_annual_bill(monthly_kwh=monthly_kwh)
    assert len(annual.monthly_bills) == 12
    assert annual.total_kwh == sum(monthly_kwh)
    assert annual.months_over_cliff == 6
    assert annual.total_cliff_penalty_bhd == 102.000


def test_annual_bill_invalid_length_raises_value_error() -> None:
    """Annual bill requires exactly 12 monthly readings."""
    with pytest.raises(ValueError):
        calculate_annual_bill(monthly_kwh=[4000] * 11)
