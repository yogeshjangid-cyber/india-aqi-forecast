# India AQI forecast

Forecasts the daily Air Quality Index (AQI) of 286 Indian cities one to seven days ahead. It uses only the daily bulletins of the Central Pollution Control Board (CPCB) and no weather data. The forecast is a weighted average of LightGBM and an LSTM neural network. It is shown in a web application in English and Hindi, together with a likely range, health advice and the reasons for the forecast.

This is an MCA major project and a prototype. For official advice, follow CPCB and your state pollution control board.

![Main screen](docs/main_screen.png)

## Run the application

You need Python 3.12, 3.13 or 3.14 (64-bit) and an internet connection for the installation.

Windows (Command Prompt, inside this folder):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The browser opens the application at http://localhost:8501. On macOS, LightGBM also needs `brew install libomp`.

Run the automated tests with `pytest -v`. All 14 checks should pass.

## Screens

| Tab | What it shows |
|---|---|
| City forecast | Next seven days for one city, 80% range, health advice, reasons. Choose an earlier date to compare the forecast with what really happened. |
| All India | Forecast of all cities on one picture and in a table that can be downloaded |
| Past years | Average AQI of a city for every month since 2015 |
| How accurate? | Error of the model in the test year |

The button **Get latest data** downloads newer bulletins if the source has published any. The forecast always starts from the newest bulletin in the data, which can be some weeks old.

## Accuracy in the test year (26 October 2025 to 25 October 2026)

None of these days were used to build the model. "Same as today" assumes that the AQI does not change.

| Days ahead | Average error of the model | Average error of "same as today" | Improvement | Correct CPCB category |
|---|---|---|---|---|
| 1 | 17.7 | 19.2 | 7.7% | 75.1% |
| 3 | 22.9 | 26.9 | 14.8% | 67.8% |
| 7 | 24.7 | 31.0 | 20.2% | 65.2% |

**Known weakness:** when the air was not yet poor (AQI of 200 or less), only 23.8% of the poor days that followed were foreseen one day ahead. A change caused by wind or rain is not visible in past AQI values.

## Files

| File | Purpose |
|---|---|
| `app.py`, `texts.py` | Application and its words in both languages |
| `forecaster.py` | Loads the trained models, makes and explains forecasts |
| `aqi_core.py` | Loads the data and calculates the 34 variables |
| `lstm_model.py` | LSTM network and its inputs |
| `update_data.py` | Downloads and checks new bulletins |
| `train_models.py` | Trains and compares all models (about 25 minutes) |
| `analysis.py` | Statistics, hypothesis tests and figures of the report |
| `test_app.py` | Automated tests |
| `data/`, `models/` | Dataset, trained models, test forecasts and settings |

To repeat the training and the analysis:

```
pip install -r requirements-train.txt
python train_models.py
python analysis.py results
```

Training replaces the files in `models/`. Results can differ slightly on another computer.

## Data sources

- **AQI bulletins:** Central Pollution Control Board, compiled by UrbanEmissions.info, https://github.com/urbanemissions-info/AQI_bulletins. Government Open Data License - India. The copy in `data/aqi_daily.csv.gz` has 543,294 records of 327 cities from 1 May 2015 to 25 October 2026. Changes made here: five of the columns were kept, and two names for the same place (Loni) were merged.
- **City coordinates:** GeoNames, https://www.geonames.org, CC BY 4.0. The coordinates of 36 places were entered by hand and are approximate.
