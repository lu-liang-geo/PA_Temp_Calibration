# PA_Temp_Calibration

Training data and model for correcting the temperature readings of PurpleAir sensors.

From the paper *Nationwide Evaluation and Calibration of PurpleAir Temperature Sensors for Urban
Thermal Environment Research* by Yunqian Zhang, Yan Rong and Lu Liang.

PurpleAir sensors read about 5 °C too warm on average. The model brings that error down to
0.5 °C for the sensors it was trained on and 1.5 °C for other sensors.

## Files

| File | What it is | Where |
|---|---|---|
| `training_data_with_classification.csv.gz` | training data, 159 MB | [release v1.0](https://github.com/lu-liang-geo/PA_Temp_Calibration/releases/tag/v1.0) |
| `Spatial-National__station_temp__National.ubj` | the model, 1.6 GB | [release v1.0](https://github.com/lu-liang-geo/PA_Temp_Calibration/releases/tag/v1.0) |
| `features.json` | the model's 26 inputs, in order | this repository |
| `model_info.json` | the model's settings and test scores | this repository |

The two large files are attached to the release because GitHub does not keep files this large in
the repository itself.

## The data

- 770,252 hourly readings from 92 PurpleAir sensors in 30 US states, June 2022 to December 2024.
- Each sensor is paired with a weather station from HadISD within 3 km, at a similar elevation
  (within 20 m) and with similar tree cover. The station's temperature in the same hour is taken
  as the true value.
- Radiation, rain and wind from ERA5 for the same hour are added.
- One row per sensor and hour. The main columns are `sensor temperature`, `station temperature`,
  `humidity`, `time_utc`, `sensor_id` and `hadisd_station_id`.

## The model

One XGBoost model for the whole country. It estimates the station temperature from 26 inputs:
the sensor's temperature and humidity, the time, the site's location, elevation and tree cover,
and ERA5 weather.

Average error after correction:

| Test | Error |
|---|---|
| hours held out from training | 0.50 °C |
| whole weeks held out | 0.77 °C |
| later part of each sensor's record | 0.91 °C |
| sensors not used in training | 1.48 °C |
| no correction (for comparison) | 5.2 °C |

To use it in Python, install `xgboost` 3.2, the version the model was trained with. Version 2
opens the file without an error but gives wrong values.

```python
# pip install xgboost==3.2.0 pandas
import json
import pandas as pd
import xgboost as xgb

model = xgb.Booster()
model.load_model("Spatial-National__station_temp__National.ubj")
features = json.load(open("features.json"))

df = pd.read_csv("training_data_with_classification.csv.gz")
df["corrected"] = model.predict(xgb.DMatrix(df[features]))   # °C
```

## Code

The code that built the data and trained and tested the models:
<https://github.com/yunqianz728/purpleair-calibration>

## Data sources

PurpleAir (<https://www2.purpleair.com/>), HadISD from the Met Office Hadley Centre
(<https://www.metoffice.gov.uk/hadobs/hadisd/>), and ERA5 and ERA5-Land from the Copernicus
Climate Data Store (<https://cds.climate.copernicus.eu/>).
