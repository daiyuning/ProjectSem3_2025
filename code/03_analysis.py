"""
03_analysis.py
ProjectSem3_2025 - Descriptive statistics and time-series visualisation
----------------------------------------------------------------------
Produces:
  figures/fig1_raw_signals.png      raw moisture / temperature / humidity
  figures/fig2_denoising.png        raw vs median vs moving-average result
  figures/fig3_normalised.png       min-max normalised signals
  figures/fig4_daily_profile.png    mean diurnal pattern (evaporation driver)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = os.path.join("data", "soil_processed.csv")
FIG = os.path.join("report", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.grid": True, "grid.alpha": .3, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})
BLUE, ORANGE, GREEN = "#1f4e79", "#c55a11", "#2e7d32"


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])

    # ---- Figure 1: raw signals -------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.plot(df.timestamp, df.soil_pct, color=BLUE, lw=1.1, label="Soil moisture (raw)")
    ax.set_ylabel("Soil moisture (%)", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax2 = ax.twinx()
    ax2.plot(df.timestamp, df.temp_clean, color=ORANGE, lw=1.1, label="Temperature")
    ax2.set_ylabel("Temperature (°C)", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.grid(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.set_xlabel("Date (2025)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=False)
    ax.set_title("Raw sensor signals, 30-minute sampling, 5 days without watering")
    fig.savefig(os.path.join(FIG, "fig1_raw_signals.png"))
    plt.close(fig)

    # ---- Figure 2: denoising (first 36 h zoom) ---------------------------
    z = df.iloc[:72]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.plot(z.timestamp, z.soil_pct, color="#9aa5b1", lw=1.0, marker="o", ms=2.2,
            label="Raw (ADC converted)")
    ax.plot(z.timestamp, z.soil_median, color=ORANGE, lw=1.4, label="After 5-point median filter")
    ax.plot(z.timestamp, z.soil_clean, color=BLUE, lw=1.8, label="After 5-point moving average")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_xlabel("Date (2025)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Denoising of the moisture signal (first 36 hours)")
    fig.savefig(os.path.join(FIG, "fig2_denoising.png"))
    plt.close(fig)

    # ---- Figure 3: normalised signals ------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(df.timestamp, df.soil_norm, color=BLUE, lw=1.5, label="Soil moisture (normalised)")
    ax.plot(df.timestamp, df.temp_norm, color=ORANGE, lw=1.2, label="Temperature (normalised)")
    ax.set_ylabel("Normalised value [0, 1]")
    ax.set_xlabel("Date (2025)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.legend(frameon=False, loc="center right")
    ax.set_title("Min–max normalised signals used as model input")
    fig.savefig(os.path.join(FIG, "fig3_normalised.png"))
    plt.close(fig)

    # ---- Figure 4: diurnal profile ---------------------------------------
    df["hour"] = df.timestamp.dt.hour
    prof = df.groupby("hour").agg(moisture=("soil_clean", "mean"),
                                  temp=("temp_clean", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.bar(prof.hour, prof.moisture, color=BLUE, alpha=.75, label="Mean moisture (%)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean soil moisture (%)", color=BLUE)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(60, 80)
    ax2 = ax.twinx()
    ax2.plot(prof.hour, prof.temp, color=ORANGE, lw=1.8, marker="o", ms=3,
             label="Mean temperature (°C)")
    ax2.set_ylabel("Mean temperature (°C)", color=ORANGE)
    ax2.grid(False)
    ax.set_title("Mean diurnal pattern of moisture loss and temperature")
    fig.savefig(os.path.join(FIG, "fig4_daily_profile.png"))
    plt.close(fig)

    # ---- correlations ----------------------------------------------------
    corr = df[["soil_clean", "temp_clean", "humidity_pct", "hours"]].corr()
    print(corr.round(3).to_string())
    print("\nfigures written to", FIG)


if __name__ == "__main__":
    main()
