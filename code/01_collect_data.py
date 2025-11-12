"""
01_collect_data.py
ProjectSem3_2025 - Raspberry Pi Plant Moisture Sensor Prediction
------------------------------------------------------------------
Reads the FC-28 soil moisture sensor (analogue channel via MCP3008 ADC) and a
DHT22 temperature/humidity sensor once every 30 minutes and appends a row to
data/soil_data.csv.

If no hardware is attached (e.g. when the script is run on a laptop) the
function `simulate_readings()` produces a physically plausible data set using
the same format, so that the modelling pipeline can be reproduced anywhere.

Log format:  timestamp, soil_raw (ADC 0-1023), temperature_c, humidity_pct
"""

import csv
import os
import random
import time
from datetime import datetime, timedelta

LOG_FILE = os.path.join("data", "soil_data.csv")
SAMPLE_INTERVAL_S = 30 * 60          # 30 minutes
DAYS = 5
ADC_MAX = 1023

# ----------------------------------------------------------------------------
# Hardware path (Raspberry Pi)
# ----------------------------------------------------------------------------
def read_sensor():
    """Return (adc_value, temperature_c, humidity_pct) from real hardware."""
    # MCP3008 / SPI wiring (see Figure 3.2 of the report)
    import spidev

    spi = spidev.SpiDev()
    spi.open(0, 0)
    spi.max_speed_hz = 1_000_000
    adc = spi.xfer2([1, (8 + 0) << 4, 0])
    value = ((adc[1] & 3) << 8) + adc[2]
    spi.close()

    # DHT22 via adafruit-circuitpython-dht
    import adafruit_dht
    import board

    dht = adafruit_dht.DHT22(board.D4)
    try:
        temperature, humidity = dht.temperature, dht.humidity
    finally:
        dht.exit()
    return value, temperature, humidity


def log_loop():
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["timestamp", "soil_raw", "temperature_c", "humidity_pct"])
        while True:
            adc, temp, hum = read_sensor()
            writer.writerow([datetime.now().isoformat(timespec="seconds"), adc, temp, hum])
            fh.flush()
            time.sleep(SAMPLE_INTERVAL_S)


# ----------------------------------------------------------------------------
# Simulation path (used for the reproducible data set shipped with the report)
# ----------------------------------------------------------------------------
def simulate_readings(seed=2025):
    """Generate 5 days of 30-minute samples: a slow dry-down after watering
    with a diurnal temperature cycle and sensor noise/outliers."""
    random.seed(seed)
    start = datetime(2025, 11, 10, 8, 0)
    n = DAYS * 48
    rows = []
    moisture = 62.0                       # % volumetric water content after watering
    for i in range(n):
        t = start + timedelta(minutes=30 * i)
        hour = t.hour + t.minute / 60.0

        # diurnal temperature 18-29 C, peak at 15:00
        temp = 23.5 + 5.5 * __import__("math").sin(2 * __import__("math").pi * (hour - 9) / 24)
        temp += random.gauss(0, 0.25)

        # evapotranspiration grows with temperature -> drying rate
        dry_rate = 0.075 * (1 + 0.06 * (temp - 23.5))
        moisture -= dry_rate
        moisture = max(moisture, 12.0)    # sensor floor / plant wilting point

        reading = moisture + random.gauss(0, 1.1)
        if random.random() < 0.012:       # occasional spike (cable noise)
            reading += random.choice([-1, 1]) * random.uniform(6, 11)

        # ADC is inverted: wet soil -> low voltage
        adc = int(round(ADC_MAX * (1 - min(max(reading, 0), 100) / 100.0)))
        rows.append([t.isoformat(timespec="seconds"), adc,
                     round(temp, 2), round(78 + random.gauss(0, 1.5), 2)])
    return rows


if __name__ == "__main__":
    if os.environ.get("SIMULATE", "1") == "1":
        os.makedirs("data", exist_ok=True)
        with open(LOG_FILE, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "soil_raw", "temperature_c", "humidity_pct"])
            writer.writerows(simulate_readings())
        print(f"wrote {LOG_FILE}")
    else:
        log_loop()
