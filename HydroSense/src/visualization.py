"""
HydroSense-Kenya | src/visualization.py
All scientific visualization functions used across the project.
Each function produces a labelled, interpretable figure with units and grid.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ZONE_COLORS = {"Zone_A": "#2196F3", "Zone_B": "#4CAF50", "Zone_C": "#FF9800"}
STYLE = {"axes.grid": True, "grid.alpha": 0.3,
         "axes.spines.top": False, "axes.spines.right": False}
plt.rcParams.update(STYLE)


def plot_rainfall(weather, save_path=None):
    """Bar chart of daily rainfall with mean line."""
    fig, ax = plt.subplots(figsize=(12, 4))
    rf = weather["rainfall_mm"].fillna(0)
    ax.bar(weather["date"], rf, color="#1E88E5", alpha=0.85, width=0.8)
    ax.axhline(rf.mean(), color="red", ls="--", lw=1.5,
               label=f"Mean = {rf.mean():.1f} mm")
    ax.set_xlabel("Date"); ax.set_ylabel("Rainfall (mm)")
    ax.set_title("Daily Rainfall — HydroSense-Kenya Farm")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=30); ax.legend(); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_soil_moisture(soil, params, save_path=None):
    """Multi-line plot of daily soil moisture per zone with thresholds."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for zone_id, grp in soil.groupby("zone_id"):
        grp = grp.sort_values("timestamp")
        ax.plot(grp["timestamp"], grp["soil_moisture_pct"],
                label=zone_id, color=ZONE_COLORS.get(zone_id), lw=2,
                marker="o", markersize=3)
    for _, row in params.iterrows():
        ax.axhline(row["min_moisture_pct"],
                   color=ZONE_COLORS.get(row["zone_id"], "grey"),
                   ls=":", lw=1.2, alpha=0.7)
    ax.set_xlabel("Date"); ax.set_ylabel("Soil Moisture (%)")
    ax.set_title("Soil Moisture by Zone (dotted = minimum stress threshold)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(); plt.xticks(rotation=30); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_et_scatter(weather, ET, save_path=None):
    """Scatter: ET vs Temperature coloured by solar index."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(weather["temperature_c"], ET,
                    c=weather["solar_index"], cmap="YlOrRd",
                    s=60, edgecolors="k", lw=0.4)
    plt.colorbar(sc, ax=ax, label="Solar Index")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("ET (mm/day)")
    ax.set_title("Evapotranspiration vs Temperature")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_tank_levels(soil, save_path=None):
    """Line plot of tank level per zone over time."""
    fig, ax = plt.subplots(figsize=(12, 4))
    for zone_id, grp in soil.groupby("zone_id"):
        grp = grp.sort_values("timestamp")
        ax.plot(grp["timestamp"], grp["tank_level_liters"],
                label=zone_id, color=ZONE_COLORS.get(zone_id), lw=2)
    ax.set_xlabel("Date"); ax.set_ylabel("Tank Level (litres)")
    ax.set_title("Water Tank Level Over Time by Zone")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(); plt.xticks(rotation=30); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_zone_boxplots(soil, params, save_path=None):
    """Box plots of soil moisture distribution per zone."""
    zones = ["Zone_A", "Zone_B", "Zone_C"]
    data_bp = [soil[soil["zone_id"] == z]["soil_moisture_pct"].dropna().values
               for z in zones]
    fig, ax = plt.subplots(figsize=(7, 5))
    bp = ax.boxplot(data_bp, tick_labels=zones, patch_artist=True, widths=0.5)
    for patch, z in zip(bp["boxes"], zones):
        patch.set_facecolor(ZONE_COLORS[z]); patch.set_alpha(0.75)
    for _, row in params.iterrows():
        ax.axhline(row["min_moisture_pct"],
                   color=ZONE_COLORS.get(row["zone_id"], "grey"),
                   ls=":", lw=1.2, alpha=0.7)
    ax.set_xlabel("Zone"); ax.set_ylabel("Soil Moisture (%)")
    ax.set_title("Soil Moisture Distribution by Zone (dotted = min threshold)")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_pump_efficiency(soil, save_path=None):
    """Scatter of pump power vs flow rate per zone."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for zone_id, grp in soil.groupby("zone_id"):
        g = grp[grp["pump_flow_lpm"] > 0]
        ax.scatter(g["pump_flow_lpm"], g["pump_power_watts"],
                   label=zone_id, color=ZONE_COLORS.get(zone_id),
                   s=40, alpha=0.7, edgecolors="k", lw=0.3)
    ax.set_xlabel("Flow Rate (L/min)"); ax.set_ylabel("Power (W)")
    ax.set_title("Pump Efficiency: Flow Rate vs Power Draw")
    ax.legend(); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_convergence(methods_dict, save_path=None):
    """Semi-log convergence plot for root-finding methods."""
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = [("-", "#1E88E5"), ("--", "#E53935"), ("-.", "#43A047")]
    for (name, result), (ls, col) in zip(methods_dict.items(), styles):
        ax.semilogy(result["history"],
                    label=f"{name} ({result['iterations']} iter)",
                    lw=2, ls=ls, color=col)
    ax.set_xlabel("Iteration"); ax.set_ylabel("|f(x)| — log scale")
    ax.set_title("Convergence: Bisection vs Newton-Raphson vs Secant")
    ax.legend(); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_simulation(S_euler, S_rk4, I_sched, min_moisture,
                    target_moisture, field_capacity, zone_id="Zone_A",
                    save_path=None):
    """4-panel Euler vs RK4 simulation comparison."""
    days = np.arange(len(S_euler))
    S_euler_c = S_euler; S_rk4_c = S_rk4   # coarse step passed in separately
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    ax = axes[0, 0]
    ax.plot(days, S_euler, label="Euler dt=1", color="#1E88E5", lw=2)
    ax.plot(days, S_rk4,   label="RK4 dt=1",   color="#E53935", lw=2, ls="--")
    for y, c, l in [(min_moisture,"red","Min"),(target_moisture,"green","Target"),(field_capacity,"purple","FC")]:
        ax.axhline(y, color=c, ls=":", lw=1.2, label=f"{l} ({y}%)")
    ax.set_title(f"{zone_id} — Euler vs RK4 (dt=1)"); ax.set_ylabel("SM (%)"); ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.plot(np.abs(S_euler - S_rk4), label="|Euler−RK4| dt=1", color="#1E88E5")
    ax.set_title("Truncation Error"); ax.set_ylabel("Difference (%)"); ax.legend()

    ax = axes[1, 0]
    ax.bar(np.arange(len(I_sched)), I_sched, color="#43A047", alpha=0.85)
    ax.set_xlabel("Day"); ax.set_ylabel("mm"); ax.set_title("Greedy Irrigation Schedule")

    ax = axes[1, 1]
    ax.plot(days, S_euler, color="#1E88E5", lw=2)
    ax.axhline(min_moisture, color="red", ls=":", lw=1.5, label=f"Min ({min_moisture}%)")
    ax.fill_between(days, min_moisture, S_euler,
                    where=S_euler < min_moisture, color="red", alpha=0.3, label="Stress")
    ax.set_xlabel("Day"); ax.set_ylabel("SM (%)"); ax.set_title("Stress Zones"); ax.legend()

    plt.suptitle(f"Soil Moisture Simulation — {zone_id}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_monte_carlo(all_S, min_moisture, zone_id="Zone_A", save_path=None):
    """Fan chart of Monte Carlo percentile bands."""
    days = np.arange(all_S.shape[1])
    p5  = np.percentile(all_S, 5,  axis=0)
    p50 = np.percentile(all_S, 50, axis=0)
    p95 = np.percentile(all_S, 95, axis=0)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(days, p5, p95, alpha=0.25, color="#1E88E5", label="5–95th pct")
    ax.plot(days, p50, color="#1E88E5", lw=2.5, label="Median")
    ax.axhline(min_moisture, color="red", ls="--", lw=1.8,
               label=f"Stress threshold ({min_moisture}%)")
    ax.set_xlabel("Day"); ax.set_ylabel("Soil Moisture (%)")
    ax.set_title(f"Monte Carlo Soil Moisture Uncertainty — {zone_id} (1,000 scenarios)")
    ax.legend(); plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_error_propagation(noise_levels, et_stds, et_means, save_path=None):
    """Error propagation: noise level vs ET uncertainty."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(noise_levels * 100, et_stds, "o-", color="#E53935", lw=2, markersize=5)
    ax1.set_xlabel("Sensor Noise Level (%)"); ax1.set_ylabel("ET Std Dev (mm/day)")
    ax1.set_title("Error Propagation: Noise → ET Uncertainty")
    ax2.fill_between(noise_levels*100,
                     np.array(et_means) - np.array(et_stds),
                     np.array(et_means) + np.array(et_stds),
                     alpha=0.3, color="#1E88E5", label="±1σ")
    ax2.plot(noise_levels * 100, et_means, "b-", lw=2, label="Mean ET")
    ax2.set_xlabel("Noise Level (%)"); ax2.set_ylabel("ET (mm/day)")
    ax2.set_title("Mean ET ± Uncertainty Band"); ax2.legend()
    plt.suptitle("Error Propagation from Sensor Measurement Noise",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
