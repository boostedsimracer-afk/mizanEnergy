"""Proposal-ready Matplotlib charts for MizanEnergy (AIDTC 2027).

Generates two high-resolution PNG visualizations in outputs/:
  1. chart1_tariff_cliff_cafe.png — Before vs. After 12-month electricity load
     against Bahrain's 5,000 kWh EWA Tariff Cliff for Al-Muharraq Specialty Cafe.
  2. chart2_budget_roi_curve.png — Budget (BD 0..3,500) vs. Net Annual BHD Saved
     ROI curve annotated with payback months and key upgrade jumps.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ewa_tariff import TIER1_LIMIT_KWH
from src.forecast import forecast_cooling_load
from src.optimizer import (
    DEFAULT_UPGRADES_JSON,
    ShopConstraints,
    load_upgrades,
    optimize_budget_curve,
    optimize_upgrades,
)
from src.weather import DEFAULT_WEATHER_CSV, load_monthly_weather

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# AIDTC sleek palette: dark charcoal, clean white, signal orange, deep teal
CHARCOAL = "#1E242B"
SLATE = "#4A5568"
SIGNAL_ORANGE = "#F26419"
TEAL = "#0D9488"
SOFT_GRID = "#E2E8F0"
BG_WHITE = "#FFFFFF"


def _load_cafe_profile() -> dict:
    profiles_path = (
        Path(__file__).resolve().parent.parent / "data" / "sme_profiles_mock.json"
    )
    with profiles_path.open("r", encoding="utf-8") as fh:
        profiles = json.load(fh)
    for profile in profiles:
        if profile.get("business_type") == "cafe":
            return profile
    return profiles[0]


def generate_tariff_cliff_chart(
    output_path: Path = OUTPUTS_DIR / "chart1_tariff_cliff_cafe.png",
    budget_bhd: float = 1500.0,
) -> Path:
    """Generate Chart 1: Before vs. After 12-month kWh and the 5,000 kWh cliff."""
    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    cafe = _load_cafe_profile()

    forecast = forecast_cooling_load(cafe["monthly_kwh"], weather_df)
    result = optimize_upgrades(
        forecast_result=forecast,
        upgrades=upgrades,
        constraints=ShopConstraints(budget_bhd=budget_bhd),
        monthly_water_m3=cafe.get("monthly_water_m3"),
    )

    x = np.arange(12)
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=300)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)

    ax.bar(
        x - width / 2,
        result.baseline_monthly_kwh,
        width=width,
        label="Baseline Usage (Before)",
        color=CHARCOAL,
        alpha=0.88,
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        result.optimized_monthly_kwh,
        width=width,
        label=f"Optimized Bundle (BD {budget_bhd:,.0f} Budget)",
        color=TEAL,
        alpha=0.95,
        zorder=3,
    )

    # Shade Tier 2 tariff cliff zone
    ymax = max(result.baseline_monthly_kwh) * 1.18
    ax.axhspan(TIER1_LIMIT_KWH, ymax, color=SIGNAL_ORANGE, alpha=0.07, zorder=1)
    ax.axhline(
        TIER1_LIMIT_KWH,
        color=SIGNAL_ORANGE,
        linestyle="--",
        linewidth=2.2,
        zorder=4,
        label="EWA 5,000 kWh Tariff Cliff (22 -> 32 fils/kWh, +45%)",
    )

    # Highlight months dropped below the cliff cleanly inside each optimized bar
    for idx, (before, after) in enumerate(
        zip(result.baseline_monthly_kwh, result.optimized_monthly_kwh)
    ):
        if before > TIER1_LIMIT_KWH and after <= TIER1_LIMIT_KWH:
            ax.text(
                idx + width / 2,
                after - 160,
                "Below\ncliff",
                ha="center",
                va="top",
                fontsize=6.2,
                fontweight="bold",
                color=BG_WHITE,
                zorder=5,
            )

    selected_ids = ", ".join(u.id for u in result.selected_upgrades)
    payback_txt = (
        f"{result.payback_months:.1f} mo"
        if result.payback_months is not None
        else "N/A"
    )
    summary_text = (
        f"Selected Upgrades: {selected_ids}\n"
        f"CapEx: BD {result.total_capex_bhd:,.3f}  |  OpEx: BD {result.total_annual_opex_bhd:,.3f}/yr\n"
        f"Net Annual Savings: BD {result.net_annual_savings_bhd:,.3f}/yr\n"
        f"Payback: {payback_txt}  |  5-Yr Profit: BD {result.five_year_net_profit_bhd:,.3f}\n"
        f"Cliff Months Dropped: {result.months_removed_from_cliff} "
        f"({result.baseline_annual_bill.months_over_cliff} -> "
        f"{result.optimized_annual_bill.months_over_cliff} mos/yr)"
    )
    ax.text(
        0.015,
        0.97,
        summary_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        color=CHARCOAL,
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": "#F8FAFC",
            "edgecolor": TEAL,
            "linewidth": 1.2,
        },
        zorder=6,
    )

    ax.set_title(
        f"MizanEnergy Tariff-Cliff Optimization — {cafe['name']}",
        fontsize=13.5,
        fontweight="bold",
        color=CHARCOAL,
        pad=14,
    )
    ax.set_ylabel("Monthly Electricity Consumption (kWh)", fontsize=10.5, color=CHARCOAL)
    ax.set_xlabel("Month (Manama 2023-2025 ERA5 Weather Profile)", fontsize=10.5, color=CHARCOAL)
    ax.set_xticks(x)
    ax.set_xticklabels(MONTH_LABELS, fontsize=9.5, color=CHARCOAL)
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, linestyle=":", color=SOFT_GRID, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.legend(loc="upper right", frameon=True, facecolor=BG_WHITE, edgecolor=SOFT_GRID, fontsize=8.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_budget_roi_chart(
    output_path: Path = OUTPUTS_DIR / "chart2_budget_roi_curve.png",
) -> Path:
    """Generate Chart 2: Budget vs. Net Annual BHD Saved ROI sweep for the cafe."""
    weather_df = load_monthly_weather(DEFAULT_WEATHER_CSV)
    upgrades = load_upgrades(DEFAULT_UPGRADES_JSON)
    cafe = _load_cafe_profile()

    forecast = forecast_cooling_load(cafe["monthly_kwh"], weather_df)
    budgets = [0.0, 200.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0]
    sweep = optimize_budget_curve(
        forecast_result=forecast,
        upgrades=upgrades,
        budgets=budgets,
        constraints=ShopConstraints(budget_bhd=0.0),
        monthly_water_m3=cafe.get("monthly_water_m3"),
    )

    xs = [r.budget_bhd for r in sweep]
    ys = [r.net_annual_savings_bhd for r in sweep]
    paybacks = [r.payback_months for r in sweep]

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=300)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)

    ax.plot(
        xs,
        ys,
        color=TEAL,
        linewidth=2.6,
        marker="o",
        markersize=7.5,
        markerfacecolor=SIGNAL_ORANGE,
        markeredgecolor=CHARCOAL,
        markeredgewidth=1.0,
        zorder=4,
        label="Net Annual Savings (BHD/yr)",
    )
    ax.fill_between(xs, 0, ys, color=TEAL, alpha=0.10, zorder=2)

    # Annotate key points where the selected bundle changes
    prev_ids: tuple[str, ...] | None = None
    for idx, res in enumerate(sweep):
        ids_tuple = tuple(u.id for u in res.selected_upgrades)
        if res.budget_bhd == 0.0:
            prev_ids = ids_tuple
            continue
        if ids_tuple != prev_ids or res.budget_bhd in (500.0, 1500.0, 3500.0):
            pb_str = (
                f"{res.payback_months:.1f} mo"
                if res.payback_months is not None
                else "N/A"
            )
            label_ids = "+".join(ids_tuple)
            y_offset = 18 if idx % 2 == 1 else -34
            ax.annotate(
                f"BD {res.net_annual_savings_bhd:.0f}/yr ({pb_str})\n[{label_ids}]",
                xy=(res.budget_bhd, res.net_annual_savings_bhd),
                xytext=(0, y_offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if y_offset > 0 else "top",
                fontsize=7.6,
                color=CHARCOAL,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#F8FAFC",
                    "edgecolor": SOFT_GRID,
                    "linewidth": 0.9,
                },
                arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.8},
                zorder=5,
            )
        prev_ids = ids_tuple

    # Highlight the ROI sweet-spot zone (fast payback <= 24 months)
    sweet_budgets = [
        r.budget_bhd
        for r in sweep
        if r.payback_months is not None and 0.0 < r.payback_months <= 24.0
    ]
    if sweet_budgets:
        ax.axvspan(
            min(sweet_budgets) - 60,
            max(sweet_budgets) + 60,
            color=SIGNAL_ORANGE,
            alpha=0.08,
            zorder=1,
            label="High-ROI Sweet Spot (Payback <= 24 mo)",
        )

    ax.set_title(
        f"Budget vs. Net Annual BHD Savings — {cafe['name']}",
        fontsize=13.5,
        fontweight="bold",
        color=CHARCOAL,
        pad=14,
    )
    ax.set_xlabel("Year-1 Upgrade Budget (BHD)", fontsize=10.5, color=CHARCOAL)
    ax.set_ylabel("Net Annual Utility Savings (BHD / Year)", fontsize=10.5, color=CHARCOAL)
    ax.set_xlim(-100, 3700)
    ax.set_ylim(0, max(ys) * 1.28 if max(ys) > 0 else 100)
    ax.grid(True, linestyle=":", color=SOFT_GRID, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.legend(loc="lower right", frameon=True, facecolor=BG_WHITE, edgecolor=SOFT_GRID, fontsize=9.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def generate_all_charts() -> tuple[Path, Path]:
    """Generate both proposal PNGs in outputs/."""
    c1 = generate_tariff_cliff_chart()
    c2 = generate_budget_roi_chart()
    return c1, c2


if __name__ == "__main__":
    p1, p2 = generate_all_charts()
    print(f"Generated proposal charts:\n  - {p1}\n  - {p2}")
