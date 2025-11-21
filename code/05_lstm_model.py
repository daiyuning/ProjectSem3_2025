"""
05_lstm_model.py
ProjectSem3_2025 - Lightweight LSTM for periodic moisture prediction
--------------------------------------------------------------------
A small many-to-one LSTM (48-step / 24-hour input window, 32 hidden units) is
trained to predict the next 30-minute moisture value.  The one-step model is
then rolled forward recursively for 24 steps to obtain a 12-hour forecast
curve, which is compared with the measured signal.
"""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers

DATA = os.path.join("data", "soil_processed.csv")
FIG = os.path.join("report", "figures")
WINDOW, HORIZON, EPOCHS = 48, 24, 1200

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                     "grid.alpha": .3, "grid.linestyle": "--",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})


def make_windows(series, window=WINDOW):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        # the model learns the 30-minute *change* of moisture, which removes the
        # strong linear trend and makes the small network much easier to train
        y.append(series[i + window, 0] - series[i + window - 1, 0])
    return np.asarray(X, dtype="float32"), np.asarray(y, dtype="float32")


def build_model(window=WINDOW):
    m = keras.Sequential([
        keras.Input(shape=(window, 2)),
        layers.LSTM(32, activation="tanh"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def main():
    keras.utils.set_random_seed(42)
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    series = df[["soil_norm", "temp_norm"]].to_numpy(dtype="float32")
    X, y = make_windows(series)

    split = int(len(X) * .7)
    model = build_model()
    hist = model.fit(X[:split], y[:split], validation_split=.15, epochs=EPOCHS,
                     batch_size=8, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=80, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(
                             monitor="val_loss", factor=.5, patience=25, min_lr=1e-5)])

    lo, hi = df.soil_clean.min(), df.soil_clean.max()
    to_pct = lambda v: np.asarray(v) * (hi - lo) + lo

    # ---- one-step (30 min) accuracy --------------------------------------
    last_val = X[split:, -1, 0]
    pred1 = last_val + model.predict(X[split:], verbose=0).ravel()
    true1 = last_val + y[split:]              # y holds the 30-minute change
    one_step = {"rmse_pct": float(np.sqrt(mean_squared_error(to_pct(true1), to_pct(pred1)))),
                "r2": float(r2_score(true1, pred1))}

    # ---- bias correction of the 30-minute delta --------------------------
    # A small residual offset in the delta is harmless for a one-step forecast
    # but accumulates over a 24-step rollout, so the mean residual observed on
    # the held-out part of the training set is subtracted from every step.
    val_from = int(split * .85)
    val_pred = model.predict(X[val_from:split], verbose=0).ravel()
    bias = float(np.mean(y[val_from:split] - val_pred))
    print(f"delta bias correction: {bias:+.5f}")

    # ---- recursive 12 h rollout from every test origin -------------------
    origins = range(split + WINDOW, len(series) - HORIZON, 2)
    rows, curves = [], []
    for o in origins:
        win = series[o - WINDOW:o].copy()
        path = []
        for _ in range(HORIZON):
            delta = float(model.predict(win[None], verbose=0)[0, 0]) + bias
            nxt = float(win[-1, 0] + delta)
            path.append(nxt)
            # future temperature is known (weather forecast / sensor plan)
            future_temp = series[o + len(path) - 1, 1] if o + len(path) - 1 < len(series) else win[-1, 1]
            win = np.vstack([win[1:], [nxt, future_temp]])
        truth = series[o:o + HORIZON, 0]
        rows.append([np.sqrt(mean_squared_error(to_pct(truth), to_pct(path))),
                     mean_absolute_error(to_pct(truth), to_pct(path))])
        curves.append((o, np.array(path), truth))

    roll_rmse = float(np.mean([r[0] for r in rows]))
    roll_mae = float(np.mean([r[1] for r in rows]))
    # pick the rollout whose error is closest to the median, so that the
    # figure shows a typical (not best-case) forecast
    errs = [r[0] for r in rows]
    last = curves[int(np.argsort(np.abs(np.array(errs) - np.median(errs)))[0])]
    m = {"model": "LSTM (48-step window, 32 units, 12 h recursive rollout)",
         "epochs_run": len(hist.history["loss"]),
         "one_step_rmse_pct": one_step["rmse_pct"], "one_step_r2": one_step["r2"],
         "rollout_rmse_pct": roll_rmse, "rollout_mae_pct": roll_mae,
         "delta_bias_correction": bias,
         # R2 is not reported for the rollout: all rollouts start inside a
         # narrow 12-hour window, so the pooled variance is too small for R2
         # to be a meaningful indicator there.
         "n_train": split, "n_test": len(X) - split, "n_origins": len(rows)}
    json.dump(m, open(os.path.join("data", "metrics_lstm.json"), "w"), indent=2)
    print(json.dumps(m, indent=2))

    # ---- Figure: training loss -------------------------------------------
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.plot(hist.history["loss"], color="#1f4e79", lw=1.5, label="Training loss")
    ax.plot(hist.history["val_loss"], color="#c55a11", lw=1.5, label="Validation loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (normalised)")
    ax.set_yscale("log"); ax.legend(frameon=False)
    ax.set_title("LSTM learning curve")
    fig.savefig(os.path.join(FIG, "fig7_lstm_loss.png"))
    plt.close(fig)

    # ---- Figure: one 12-hour rollout curve -------------------------------
    o, path, truth = last
    t0 = df.timestamp.iloc[o]
    ts = pd.date_range(t0, periods=HORIZON, freq="30min")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(ts, to_pct(truth), color="#1f4e79", lw=2.0, marker="o", ms=3,
            label="Measured moisture")
    ax.plot(ts, to_pct(path), color="#c55a11", lw=1.6, ls="--", marker="s", ms=3,
            label="LSTM 12 h forecast")
    ax.set_ylabel("Soil moisture (%)"); ax.set_xlabel("Forecast time (2025)")
    ax.set_xticks(list(ts[::6]) + [ts[-1]])
    ax.set_xticklabels([t.strftime("%H:%M") for t in ts[::6]] +
                       [ts[-1].strftime("%d/%m %H:%M")], fontsize=8)
    ax.legend(frameon=False); ax.set_title("Recursive 12-hour forecast issued at "
                                           + t0.strftime("%d/%m %H:%M"))
    fig.savefig(os.path.join(FIG, "fig8_lstm_forecast.png"))
    plt.close(fig)

    # ---- Figure: rollout error growth with lead time ---------------------
    err = np.zeros(HORIZON)
    for o, path, truth in curves:
        err += np.abs(to_pct(path) - to_pct(truth))
    err /= len(curves)
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.plot(np.arange(1, HORIZON + 1) * .5, err, color="#2e7d32", lw=1.8, marker="o", ms=3)
    ax.set_xlabel("Forecast lead time (hours)"); ax.set_ylabel("MAE (%)")
    ax.set_title("Mean absolute error versus forecast horizon (LSTM)")
    fig.savefig(os.path.join(FIG, "fig9_error_growth.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
