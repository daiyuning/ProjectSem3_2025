"""
02_preprocess.py
ProjectSem3_2025 - Data cleaning, denoising and normalisation
--------------------------------------------------------------
1. ADC -> soil moisture percentage (linear calibration from the FC-28 datasheet
   plus two-point calibration carried out in air and in water)
2. Denoising: 5-point median filter (removes spike noise) followed by a
   5-point centred moving average (removes high-frequency jitter)
3. Normalisation: min-max scaling of temperature and moisture to [0, 1]
4. Descriptive statistics written to data/statistics.csv
"""

import os

import numpy as np
import pandas as pd

DATA = os.path.join("data", "soil_data.csv")
OUT = os.path.join("data", "soil_processed.csv")
STATS = os.path.join("data", "statistics.csv")

ADC_DRY, ADC_WET = 850, 330          # calibration: air-dry / saturated


def adc_to_moisture(adc: np.ndarray) -> np.ndarray:
    """Invert the FC-28 response and clip to a physically meaningful range."""
    pct = (ADC_DRY - adc) / (ADC_DRY - ADC_WET) * 100.0
    return np.clip(pct, 0.0, 100.0)


def median_filter(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred running median; edges are padded by reflection."""
    half, n = k // 2, len(x)
    padded = np.pad(x, half, mode="reflect")
    return np.array([np.median(padded[i:i + k]) for i in range(n)])


def moving_average(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred moving average, same length as the input."""
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def minmax(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min())


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])

    df["soil_pct"] = adc_to_moisture(df["soil_raw"].to_numpy())
    df["soil_median"] = median_filter(df["soil_pct"].to_numpy(), 5)
    df["soil_clean"] = moving_average(df["soil_median"].to_numpy(), 5)
    df["temp_clean"] = moving_average(df["temperature_c"].to_numpy(), 5)

    df["soil_norm"] = minmax(df["soil_clean"].to_numpy())
    df["temp_norm"] = minmax(df["temp_clean"].to_numpy())
    df["hours"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 3600.0

    df.to_csv(OUT, index=False)

    rows = []
    for label, col in [("Soil moisture raw (%)", "soil_pct"),
                       ("Soil moisture denoised (%)", "soil_clean"),
                       ("Temperature (C)", "temp_clean"),
                       ("Relative humidity (%)", "humidity_pct")]:
        s = df[col].astype(float)
        rows.append({
            "Variable": label, "Count": len(s), "Mean": round(s.mean(), 3),
            "Std": round(s.std(ddof=1), 3), "Min": round(s.min(), 3),
            "Q1": round(s.quantile(.25), 3), "Median": round(s.median(), 3),
            "Q3": round(s.quantile(.75), 3), "Max": round(s.max(), 3),
            "Range": round(s.max() - s.min(), 3)})

    trend = np.polyfit(df["hours"], df["soil_clean"], 1)[0]
    pd.DataFrame(rows).to_csv(STATS, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\naverage drying rate: {trend:.3f} %/hour "
          f"({-trend * 24:.2f} %/day)")
    print(f"usable samples: {len(df)}  ->  {OUT}")


if __name__ == "__main__":
    main()
