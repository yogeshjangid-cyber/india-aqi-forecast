"""Downloads the latest CPCB bulletins collected by UrbanEmissions.info and adds them to the dataset."""
import datetime as dt
import io
import urllib.request

import pandas as pd

from aqi_core import HERE

URL = "https://raw.githubusercontent.com/urbanemissions-info/AQI_bulletins/main/data/Processed/AllIndiaBulletinsMaster{y}_openrefined.csv"
RENAME = {"Loni_Dehat": "Loni", "Loni_Ghaziabad": "Loni", "Fatehpur sikri": "Fatehpur Sikri"}
COLS = ["date", "city", "no_stations", "aqi", "prominent_pollutant"]


def clean(raw):
    """Checks the downloaded table and keeps only valid rows."""
    missing = [c for c in COLS if c not in raw.columns]
    if missing:
        raise ValueError("columns are missing: " + ", ".join(missing))
    raw = raw[COLS].copy()
    raw["date"], raw["aqi"] = pd.to_datetime(raw.date, errors="coerce"), pd.to_numeric(raw.aqi, errors="coerce")
    raw["city"] = raw.city.replace(RENAME)
    raw = raw.dropna(subset=["date", "city", "aqi"])
    return raw[raw.aqi.between(0, 500)].drop_duplicates(["date", "city"]).astype({"aqi": int})


def update(folder=HERE / "data", today=None):
    """Adds every bulletin that is newer than the stored ones. Returns the date of the newest bulletin."""
    path, new = folder / "aqi_daily.csv.gz", []
    old = pd.read_csv(path, parse_dates=["date"])
    for y in range(old.date.max().year, (today or dt.date.today()).year + 1):          # the source has one file per year
        try:
            with urllib.request.urlopen(URL.format(y=y), timeout=60) as r:
                new.append(clean(pd.read_csv(io.BytesIO(r.read()))))
        except (OSError, ValueError):
            if not new:                         # the file of a new year may not exist yet, but the first one must
                raise
            break
    both = pd.concat([old, *(n[n.date > old.date.max()] for n in new)]).sort_values(["date", "city"])
    if len(both) > len(old):
        part = path.with_name("new.csv.gz")
        both.to_csv(part, index=False, date_format="%Y-%m-%d")
        part.replace(path)                      # the old file stays in use until the new one is complete
    return both.date.max()
