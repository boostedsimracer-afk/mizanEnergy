"""Constrained Tariff-Cliff MILP Optimizer for Bahraini SMEs (PuLP).

Selects the optimal bundle of verified Bahrain energy upgrades within a
business's Year-1 BHD budget, explicitly modeling EWA's 5,000 kWh/month
piecewise-linear tariff cliff (0.022 -> 0.032 BHD/kWh), building/AC vintage
gates, roof/door eligibility, mutual exclusivity, and multiplicative cooling
compounding.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pulp

from src.ewa_tariff import (
    TIER1_LIMIT_KWH,
    TIER1_RATE_BHD,
    TIER2_RATE_BHD,
    AnnualBill,
    calculate_annual_bill,
)
from src.forecast import CoolingForecastResult, forecast_cooling_load
from src.weather import DEFAULT_WEATHER_CSV, load_monthly_weather

DEFAULT_UPGRADES_JSON = (
    Path(__file__).resolve().parent.parent / "data" / "upgrades_bahrain.json"
)
APR_NOV_MONTHS = frozenset(range(4, 12))


@dataclass(frozen=True)
class ShopConstraints:
    """Physical, vintage, and budget constraints for a Bahraini SME shop."""

    budget_bhd: float
    has_roof_access: bool = True
    is_pre_2018_building: bool = True
    has_pre_2017_ac: bool = True
    has_high_traffic_door: bool = True
    max_cooling_reduction_cap: float = 0.65


@dataclass(frozen=True)
class SelectedUpgrade:
    """Summary of an upgrade chosen by the MILP optimizer."""

    id: str
    name: str
    capex_bhd: float
    annual_opex_bhd: float
    lifespan_years: int


@dataclass(frozen=True)
class OptimizationResult:
    """Complete optimization outcome with exact EWA billing verification."""

    budget_bhd: float
    selected_upgrades: list[SelectedUpgrade]
    total_capex_bhd: float
    total_annual_opex_bhd: float
    baseline_annual_bill: AnnualBill
    optimized_annual_bill: AnnualBill
    baseline_monthly_kwh: list[float]
    optimized_monthly_kwh: list[float]
    gross_annual_savings_bhd: float
    net_annual_savings_bhd: float
    payback_months: float | None
    five_year_net_profit_bhd: float
    cliff_penalty_saved_bhd: float
    months_removed_from_cliff: int
    solver_status: str


def load_upgrades(json_path: str | Path = DEFAULT_UPGRADES_JSON) -> list[dict[str, Any]]:
    """Load an upgrade catalog JSON file."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Upgrades JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Upgrades JSON must contain a list of upgrade objects.")
    return data


def _is_pulp_v4() -> bool:
    major = int(str(pulp.__version__).split(".")[0])
    return major >= 4


def _add_var(
    prob: pulp.LpProblem,
    name: str,
    low_bound: float | None = None,
    up_bound: float | None = None,
    cat: str = "Continuous",
) -> pulp.LpVariable:
    if _is_pulp_v4() and hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=low_bound, upBound=up_bound, cat=cat)
    return pulp.LpVariable(name, lowBound=low_bound, upBound=up_bound, cat=cat)


def _solve_problem(prob: pulp.LpProblem) -> str:
    if _is_pulp_v4():
        solver = pulp.COIN_CMD(msg=False, gapRel=0.0, gapAbs=0.0)
        stats = prob.solve(solver)
        return str(stats.status_str)
    solver = pulp.PULP_CBC_CMD(msg=False, gapRel=0.0)
    prob.solve(solver)
    return str(pulp.LpStatus[prob.status])


def _is_upgrade_eligible(upgrade: dict[str, Any], constraints: ShopConstraints) -> bool:
    if upgrade.get("requires_roof_access", False) and not constraints.has_roof_access:
        return False
    if (
        upgrade.get("requires_high_traffic_door", False)
        and not constraints.has_high_traffic_door
    ):
        return False
    return True


def _effective_cooling_saving_pct(
    upgrade: dict[str, Any], constraints: ShopConstraints
) -> float:
    if "saving_pct_pre_2018" in upgrade:
        return float(
            upgrade["saving_pct_pre_2018"]
            if constraints.is_pre_2018_building
            else upgrade["saving_pct_post_2018"]
        )
    if "saving_pct_pre_2017_ac" in upgrade:
        return float(
            upgrade["saving_pct_pre_2017_ac"]
            if constraints.has_pre_2017_ac
            else upgrade["saving_pct_post_2017_ac"]
        )
    return float(upgrade.get("saving_pct", 0.0))


def _upgrade_monthly_effects(
    upgrade: dict[str, Any],
    forecast_result: CoolingForecastResult,
    constraints: ShopConstraints,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute per-month (1..12) impacts for a single upgrade.

    Returns four 12-element lists:
      - cooling_pcts: fractional cooling-load reduction (for cooling upgrades)
      - linear_cooling_kwh: linear cooling kWh saved (for MILP objective)
      - non_cooling_kwh: baseload, LED cooling credit, solar, or fixed kWh saved
      - parasitic_kwh: auxiliary fan/parasitic kWh added per month
    """
    target = str(upgrade.get("target", "cooling"))
    active_months = set(int(m) for m in upgrade.get("active_months", range(1, 13)))
    monthly_parasitic = float(upgrade.get("annual_parasitic_kwh", 0.0)) / 12.0

    cooling_pcts = [0.0] * 12
    linear_cooling_kwh = [0.0] * 12
    non_cooling_kwh = [0.0] * 12
    parasitic_kwh = [monthly_parasitic] * 12

    for idx, split in enumerate(forecast_result.monthly_splits):
        month = split.month
        if month not in active_months:
            continue

        if target == "cooling":
            pct = _effective_cooling_saving_pct(upgrade, constraints)
            cooling_pcts[idx] = pct
            linear_cooling_kwh[idx] = pct * split.cooling_kwh
        elif target == "lighting_baseload":
            lighting_share = float(upgrade.get("lighting_share_of_baseload", 0.40))
            lighting_saving = float(upgrade.get("lighting_saving_pct", 0.50))
            base_saved = split.baseload_kwh * lighting_share * lighting_saving
            credit_ratio = float(upgrade.get("apr_nov_cooling_credit_ratio", 0.0))
            cooling_credit = (
                min(split.cooling_kwh, base_saved * credit_ratio)
                if month in APR_NOV_MONTHS
                else 0.0
            )
            non_cooling_kwh[idx] = base_saved + cooling_credit
        elif target == "solar_generation":
            kwp = float(upgrade.get("system_kwp", 0.0))
            self_cons = float(upgrade.get("daytime_self_consumption", 1.0))
            yields = upgrade.get("monthly_yield_kwh_per_kwp", [0.0] * 12)
            non_cooling_kwh[idx] = kwp * float(yields[idx]) * self_cons
        elif target in ("fixed_kwh", "direct_kwh", "generation"):
            if "monthly_kwh_savings" in upgrade:
                non_cooling_kwh[idx] = float(upgrade["monthly_kwh_savings"][idx])
            else:
                non_cooling_kwh[idx] = float(upgrade.get("monthly_kwh_offset", 0.0))
        else:
            raise ValueError(f"Unsupported upgrade target: {target!r}")

    return cooling_pcts, linear_cooling_kwh, non_cooling_kwh, parasitic_kwh


def optimize_upgrades(
    forecast_result: CoolingForecastResult,
    upgrades: Sequence[dict[str, Any]],
    constraints: ShopConstraints,
    monthly_water_m3: Sequence[float] | None = None,
    has_water_account: bool = True,
) -> OptimizationResult:
    """Solve the constrained tariff-cliff MILP to select the optimal upgrades.

    Args:
        forecast_result: Day 2 CoolingForecastResult for the target SME.
        upgrades: List of upgrade dictionaries (e.g. from data/upgrades_bahrain.json).
        constraints: ShopConstraints including budget_bhd and physical/vintage gates.
        monthly_water_m3: Optional 12-month water consumption for full EWA billing.
        has_water_account: Whether the SME has an active EWA water account.

    Returns:
        OptimizationResult verified with exact EWA billing and multiplicative
        cooling compounding.

    Raises:
        ValueError: If budget_bhd < 0 or max_cooling_reduction_cap is out of [0, 1].
    """
    if constraints.budget_bhd < 0:
        raise ValueError(
            f"budget_bhd must be non-negative, got {constraints.budget_bhd}."
        )
    if not (0.0 <= constraints.max_cooling_reduction_cap <= 1.0):
        raise ValueError(
            "max_cooling_reduction_cap must be in [0.0, 1.0], "
            f"got {constraints.max_cooling_reduction_cap}."
        )

    baseline_monthly_kwh = [split.actual_kwh for split in forecast_result.monthly_splits]
    water_list = list(monthly_water_m3) if monthly_water_m3 is not None else None
    baseline_annual_bill = calculate_annual_bill(
        monthly_kwh=baseline_monthly_kwh,
        monthly_water_m3=water_list,
        has_water_account=has_water_account,
    )

    eligible: list[dict[str, Any]] = [
        u for u in upgrades if _is_upgrade_eligible(u, constraints)
    ]

    effects_by_id: dict[str, tuple[list[float], list[float], list[float], list[float]]] = {}
    for u in eligible:
        effects_by_id[str(u["id"])] = _upgrade_monthly_effects(
            u, forecast_result, constraints
        )

    prob = pulp.LpProblem("MizanEnergy_Tariff_Cliff_Optimizer", pulp.LpMinimize)

    x_vars: dict[str, pulp.LpVariable] = {}
    for u in eligible:
        uid = str(u["id"])
        x_vars[uid] = _add_var(prob, f"x_{uid}", low_bound=0, up_bound=1, cat="Binary")

    # Mutually exclusive upgrade groups (e.g., U7a vs U7b "ac_swap").
    groups: dict[str, list[str]] = defaultdict(list)
    for u in eligible:
        grp = u.get("mutually_exclusive_group")
        if grp:
            groups[str(grp)].append(str(u["id"]))
    for grp_name, member_ids in groups.items():
        if len(member_ids) > 1:
            prob += (
                pulp.lpSum(x_vars[uid] for uid in member_ids) <= 1,
                f"mutex_{grp_name}",
            )

    # Year-1 budget constraint: CapEx + Year-1 OpEx <= budget_bhd.
    prob += (
        pulp.lpSum(
            (float(u["capex_bhd"]) + float(u.get("annual_opex_bhd", 0.0)))
            * x_vars[str(u["id"])]
            for u in eligible
        )
        <= constraints.budget_bhd,
        "year1_budget_bhd",
    )

    elec_cost_terms = []
    for idx, split in enumerate(forecast_result.monthly_splits):
        m = split.month
        t1_m = _add_var(
            prob, f"t1_m{m}", low_bound=0.0, up_bound=TIER1_LIMIT_KWH, cat="Continuous"
        )
        t2_m = _add_var(prob, f"t2_m{m}", low_bound=0.0, cat="Continuous")

        cooling_cap_kwh = constraints.max_cooling_reduction_cap * split.cooling_kwh
        capped_cool_m = _add_var(
            prob,
            f"cool_red_m{m}",
            low_bound=0.0,
            up_bound=cooling_cap_kwh,
            cat="Continuous",
        )
        raw_cool_expr = pulp.lpSum(
            effects_by_id[str(u["id"])][1][idx] * x_vars[str(u["id"])]
            for u in eligible
        )
        prob += (capped_cool_m <= raw_cool_expr, f"cool_cap_link_m{m}")

        other_net_expr = pulp.lpSum(
            (effects_by_id[str(u["id"])][2][idx] - effects_by_id[str(u["id"])][3][idx])
            * x_vars[str(u["id"])]
            for u in eligible
        )

        prob += (
            t1_m + t2_m >= split.actual_kwh - capped_cool_m - other_net_expr,
            f"kwh_balance_m{m}",
        )
        elec_cost_terms.append(TIER1_RATE_BHD * t1_m + TIER2_RATE_BHD * t2_m)

    opex_expr = pulp.lpSum(
        float(u.get("annual_opex_bhd", 0.0)) * x_vars[str(u["id"])]
        for u in eligible
    )
    # Tiny CapEx tie-breaker (<= 0.0003 BHD at BD 3,000) prevents picking zero-benefit upgrades.
    tie_breaker = 1e-7 * pulp.lpSum(
        (float(u["capex_bhd"]) + float(u.get("annual_opex_bhd", 0.0)) + 1.0)
        * x_vars[str(u["id"])]
        for u in eligible
    )

    prob += (pulp.lpSum(elec_cost_terms) + opex_expr + tie_breaker, "annual_cost_bhd")
    solver_status = _solve_problem(prob)

    selected_dicts: list[dict[str, Any]] = []
    for u in eligible:
        val = pulp.value(x_vars[str(u["id"])])
        if val is not None and val >= 0.5:
            selected_dicts.append(u)

    selected_upgrades = [
        SelectedUpgrade(
            id=str(u["id"]),
            name=str(u["name"]),
            capex_bhd=round(float(u["capex_bhd"]), 3),
            annual_opex_bhd=round(float(u.get("annual_opex_bhd", 0.0)), 3),
            lifespan_years=int(u.get("lifespan_years", 1)),
        )
        for u in selected_dicts
    ]

    total_capex_bhd = round(sum(u.capex_bhd for u in selected_upgrades), 3)
    total_annual_opex_bhd = round(sum(u.annual_opex_bhd for u in selected_upgrades), 3)

    # Post-solve exact verification using multiplicative cooling compounding.
    optimized_monthly_kwh: list[float] = []
    for idx, split in enumerate(forecast_result.monthly_splits):
        remaining_cooling_factor = 1.0
        non_cooling_saved = 0.0
        parasitic_added = 0.0

        for u in selected_dicts:
            cooling_pcts, _, non_cool_list, parasitic_list = effects_by_id[str(u["id"])]
            pct = cooling_pcts[idx]
            if pct > 0.0:
                remaining_cooling_factor *= 1.0 - pct
            non_cooling_saved += non_cool_list[idx]
            parasitic_added += parasitic_list[idx]

        compounded_cooling_pct = min(
            1.0 - remaining_cooling_factor, constraints.max_cooling_reduction_cap
        )
        cooling_saved = compounded_cooling_pct * split.cooling_kwh
        net_saved = cooling_saved + non_cooling_saved - parasitic_added
        opt_kwh = max(0.0, split.actual_kwh - net_saved)
        optimized_monthly_kwh.append(round(opt_kwh, 3))

    optimized_annual_bill = calculate_annual_bill(
        monthly_kwh=optimized_monthly_kwh,
        monthly_water_m3=water_list,
        has_water_account=has_water_account,
    )

    gross_annual_savings_bhd = round(
        baseline_annual_bill.total_bhd - optimized_annual_bill.total_bhd, 3
    )
    net_annual_savings_bhd = round(gross_annual_savings_bhd - total_annual_opex_bhd, 3)

    if net_annual_savings_bhd <= 0.0:
        payback_months: float | None = None
    elif total_capex_bhd == 0.0:
        payback_months = 0.0
    else:
        payback_months = round((total_capex_bhd / net_annual_savings_bhd) * 12.0, 2)

    five_year_net_profit_bhd = round(
        5.0 * net_annual_savings_bhd - total_capex_bhd, 3
    )
    cliff_penalty_saved_bhd = round(
        baseline_annual_bill.total_cliff_penalty_bhd
        - optimized_annual_bill.total_cliff_penalty_bhd,
        3,
    )
    months_removed_from_cliff = (
        baseline_annual_bill.months_over_cliff - optimized_annual_bill.months_over_cliff
    )

    return OptimizationResult(
        budget_bhd=round(float(constraints.budget_bhd), 3),
        selected_upgrades=selected_upgrades,
        total_capex_bhd=total_capex_bhd,
        total_annual_opex_bhd=total_annual_opex_bhd,
        baseline_annual_bill=baseline_annual_bill,
        optimized_annual_bill=optimized_annual_bill,
        baseline_monthly_kwh=baseline_monthly_kwh,
        optimized_monthly_kwh=optimized_monthly_kwh,
        gross_annual_savings_bhd=gross_annual_savings_bhd,
        net_annual_savings_bhd=net_annual_savings_bhd,
        payback_months=payback_months,
        five_year_net_profit_bhd=five_year_net_profit_bhd,
        cliff_penalty_saved_bhd=cliff_penalty_saved_bhd,
        months_removed_from_cliff=months_removed_from_cliff,
        solver_status=solver_status,
    )


def optimize_budget_curve(
    forecast_result: CoolingForecastResult,
    upgrades: Sequence[dict[str, Any]],
    budgets: Sequence[float],
    constraints: ShopConstraints,
    monthly_water_m3: Sequence[float] | None = None,
    has_water_account: bool = True,
) -> list[OptimizationResult]:
    """Sweep the MILP optimizer across a sequence of Year-1 BHD budgets."""
    results: list[OptimizationResult] = []
    for budget in budgets:
        step_constraints = ShopConstraints(
            budget_bhd=float(budget),
            has_roof_access=constraints.has_roof_access,
            is_pre_2018_building=constraints.is_pre_2018_building,
            has_pre_2017_ac=constraints.has_pre_2017_ac,
            has_high_traffic_door=constraints.has_high_traffic_door,
            max_cooling_reduction_cap=constraints.max_cooling_reduction_cap,
        )
        results.append(
            optimize_upgrades(
                forecast_result=forecast_result,
                upgrades=upgrades,
                constraints=step_constraints,
                monthly_water_m3=monthly_water_m3,
                has_water_account=has_water_account,
            )
        )
    return results


def _run_cli_demo() -> None:
    """Run the optimizer on all 3 mock SMEs at BD 500, BD 1,500, and BD 3,000."""
    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    profiles_path = (
        Path(__file__).resolve().parent.parent / "data" / "sme_profiles_mock.json"
    )
    with profiles_path.open("r", encoding="utf-8") as fh:
        profiles = json.load(fh)

    budgets = [500.0, 1500.0, 3000.0]
    rows = []
    for profile in profiles:
        forecast = forecast_cooling_load(profile["monthly_kwh"], weather_df)
        for budget in budgets:
            res = optimize_upgrades(
                forecast_result=forecast,
                upgrades=upgrades,
                constraints=ShopConstraints(budget_bhd=budget),
                monthly_water_m3=profile.get("monthly_water_m3"),
            )
            ids = ", ".join(u.id for u in res.selected_upgrades) or "None"
            payback_str = (
                f"{res.payback_months:.1f}"
                if res.payback_months is not None and math.isfinite(res.payback_months)
                else "N/A"
            )
            rows.append(
                {
                    "SME": profile["name"],
                    "Budget (BHD)": f"{budget:.0f}",
                    "Selected IDs": ids,
                    "CapEx (BHD)": f"{res.total_capex_bhd:.3f}",
                    "Net Saved/Yr (BHD)": f"{res.net_annual_savings_bhd:.3f}",
                    "Payback (Mo)": payback_str,
                    "5-Yr Profit (BHD)": f"{res.five_year_net_profit_bhd:.3f}",
                    "Cliff Mos Removed": (
                        f"{res.months_removed_from_cliff} "
                        f"({res.baseline_annual_bill.months_over_cliff}"
                        f"->{res.optimized_annual_bill.months_over_cliff})"
                    ),
                }
            )

    df = pd.DataFrame(rows)
    print("\nMizanEnergy Tariff-Cliff MILP Optimization Summary (Verified Bahrain v2 Catalog):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    _run_cli_demo()
