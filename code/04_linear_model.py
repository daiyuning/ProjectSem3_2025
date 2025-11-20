"""
04_linear_model.py
ProjectSem3_2025 - Baseline linear regression for the 12-hour moisture forecast
-------------------------------------------------------------------------------
Target   : normalised soil moisture 12 hours ahead  (24 samples x 30 min)
Features : current normalised moisture, current normalised temperature and the
           elapsed time (allows the model to learn the average drying rate)
Split    : first 70 % of the series for training, last 30 % for testing
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = os.path.join("data", "soil_processed.csv")
FIG = os.path.join("report", "figures")
HORIZON = 24                      # 24 x 30 min = 12 h

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                     "grid.alpha": .3, "grid.linestyle": "--",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})


def build(df, horizon=HORIZON):
    X = np.column_stack([df.soil_norm[:-horizon], df.temp_norm[:-horizon],
                         df.hours[:-horizon] / df.hours.max()])
    y = df.soil_norm[horizon:].to_numpy()
    return X, y, df.timestamp[horizon:].to_numpy()


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    X, y, ts = build(df)
    split = int(len(X) * .7)
    model = LinearRegression().fit(X[:split], y[:split])
    pred = np.clip(model.predict(X[split:]), 0, 1)

    lo, hi = df.soil_clean.min(), df.soil_clean.max()
    y_pct, p_pct = y[split:] * (hi - lo) + lo, pred * (hi - lo) + lo

    m = {"model": "Linear regression (12 h ahead)",
         "rmse_pct": float(np.sqrt(mean_squared_error(y_pct, p_pct))),
         "mae_pct": float(mean_absolute_error(y_pct, p_pct)),
         "r2": float(r2_score(y[split:], pred)),
         "mape_pct": float(np.mean(np.abs((y_pct - p_pct) / y_pct)) * 100),
         "coef": model.coef_.round(4).tolist(),
         "intercept": round(float(model.intercept_), 4),
         "n_train": split, "n_test": len(y) - split}
    json.dump(m, open(os.path.join("data", "metrics_linear.json"), "w"), indent=2)
    print(json.dumps(m, indent=2))

    # ---- figure: prediction vs observation over the test window ----------
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(pd.to_datetime(ts[split:]), y_pct, color="#1f4e79", lw=1.6,
            label="Measured moisture (t + 12 h)")
    ax.plot(pd.to_datetime(ts[split:]), p_pct, color="#c55a11", lw=1.4, ls="--",
            label="Linear-regression prediction")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_xlabel("Date (2025)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"Linear regression, 12 h horizon  "
                 f"(RMSE = {m['rmse_pct']:.2f} %, R² = {m['r2']:.3f})")
    fig.savefig(os.path.join(FIG, "fig5_linear_model.png"))
    plt.close(fig)

    # ---- figure: scatter ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.scatter(y_pct, p_pct, s=14, color="#1f4e79", alpha=.75)
    lim = [y_pct.min() - 2, y_pct.max() + 2]
    ax.plot(lim, lim, color="#c55a11", ls="--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Measured (%)"); ax.set_ylabel("Predicted (%)")
    ax.set_title("Test set, 12 h ahead")
    fig.savefig(os.path.join(FIG, "fig6_linear_scatter.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
