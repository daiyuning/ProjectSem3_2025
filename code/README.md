# ProjectSem3_2025 - Raspberry Pi Plant Moisture Sensor Prediction

Project Semester 3 assignment: using a Raspberry Pi, an FC-28 soil moisture
sensor and a DHT22 temperature/humidity sensor to collect soil data of a potted
plant, to analyse the drying behaviour and to predict the soil moisture trend
with a linear-regression baseline and a lightweight LSTM.

The project was planned and tracked with Scrum: one two-week sprint, a product
backlog expressed as user stories, a sprint backlog in hours and a burndown
chart (`agile/ProjectSem3_Agile_Workbook.xlsx`).

## Repository layout

```
code/
  01_collect_data.py    FC-28 + DHT22 logger (30-minute interval), optional simulation
  02_preprocess.py      ADC -> moisture %, median filter, moving average, min-max scaling
  03_analysis.py        descriptive statistics and time-series figures
  04_linear_model.py    linear-regression baseline, 12-hour horizon
  05_lstm_model.py      lightweight LSTM, one-step model + recursive 12-hour rollout
data/
  soil_data.csv         raw log (timestamp, soil_raw, temperature_c, humidity_pct)
  soil_processed.csv    cleaned, denoised and normalised data
  statistics.csv        descriptive statistics
agile/
  ProjectSem3_Agile_Workbook.xlsx   product backlog, sprint backlog, burndown table and chart
report/
  figures/              all figures used in the report
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export SIMULATE=1          # 0 on the Raspberry Pi, where the real sensors are read
python3 code/01_collect_data.py
python3 code/02_preprocess.py
python3 code/03_analysis.py
python3 code/04_linear_model.py
python3 code/05_lstm_model.py
```

## Hardware

| Component | Connection |
|---|---|
| FC-28 analogue output | MCP3008 CH0 |
| MCP3008 | Raspberry Pi SPI0 (CE0, MISO, MOSI, SCLK) |
| DHT22 data | GPIO4 |
| Supply | 3V3 and GND of the 40-pin header |

## Results

| Model | Horizon | RMSE (%) | MAE (%) | R2 |
|---|---|---|---|---|
| Linear regression | 12 h, direct | 1.43 | 1.18 | 0.725 |
| LSTM (32 units) | 30 min, one step | 0.39 | - | 0.975 |
| LSTM (32 units) | 12 h, recursive rollout | 1.65 | 1.38 | - |

Demo video: <add Bilibili URL>
