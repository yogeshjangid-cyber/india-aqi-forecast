"""Data loading and feature building. Shared by training, the application and the tests,
so that a variable is always calculated in exactly the same way."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
H = 7                       # forecast 1 to 7 days ahead
SEQ = 30                    # days of history read by the LSTM
MIN_DAYS = 365              # a city needs this many bulletins to be modeled
BANDS = [50, 100, 200, 300, 400, 500]
LEVELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
DIWALI = pd.to_datetime(["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14",
                         "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08", "2027-10-29", "2028-10-17"])


def level(aqi):
    """CPCB category number (0 = Good ... 5 = Severe) of an AQI value or array."""
    return np.searchsorted(BANDS[:-1], np.round(aqi), side="left")


def load(folder=HERE / "data", cities=None, until=None):
    """Return the daily table as matrices (rows = dates, columns = cities).
    cities: the list saved with the models, so that new bulletins do not change it.
    until: last date to use, so that the results of the report can be repeated later."""
    d = pd.read_csv(Path(folder) / "aqi_daily.csv.gz", parse_dates=["date"])
    info = pd.read_csv(Path(folder) / "cities.csv").set_index("city")
    if until:
        d = d[d.date <= until]
    count = d.city.value_counts()
    keep = cities or sorted(c for c in count[count >= MIN_DAYS].index if c in info.index)
    d = d[d.city.isin(keep)]
    days = pd.date_range(d.date.min(), d.date.max() + pd.Timedelta(days=H))
    wide = lambda col: d.pivot(index="date", columns="city", values=col).reindex(index=days, columns=keep)
    pol = wide("prominent_pollutant").fillna("").to_numpy(str)
    return dict(days=days, cities=keep, info=info.loc[keep], last=d.date.max(),
                aqi=wide("aqi").to_numpy(np.float32, copy=True), stations=wide("no_stations").to_numpy(np.float32, copy=True),
                pm25=np.char.find(pol, "PM2.5") >= 0, pm10=np.char.find(pol, "PM10") >= 0)


def neighbours(info, k=5, km=250):
    """Matrix that averages the nearest k cities within the given distance."""
    la, lo = np.radians(info.lat.to_numpy()), np.radians(info.lon.to_numpy())
    a = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, np.inf)
    w = np.zeros_like(dist, dtype=np.float32)
    for i, row in enumerate(dist):
        near = np.argsort(row)[:k]
        w[i, near[row[near] <= km]] = 1
    return w


def nan_dot(x, w):
    ok = np.isfinite(x)
    n = ok.astype(np.float32) @ w.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (np.where(ok, x, 0) @ w.T) / n, np.nan).astype(np.float32)


def shift(x, k):
    out = np.full_like(x, np.nan)
    if k > 0:
        out[k:] = x[:-k]
    elif k < 0:
        out[:k] = x[-k:]
    else:
        out[:] = x
    return out


def seasonal_normal(aqi):
    """Average of the same city within 7 days of the same date in up to 5 earlier years.
    Uses only values that are at least 358 days old, so nothing from the future is used."""
    f = pd.DataFrame(aqi)
    s = f.rolling(15, center=True, min_periods=1).sum().to_numpy()
    n = f.notna().astype(float).rolling(15, center=True, min_periods=1).sum().to_numpy()
    s = np.where(n > 0, np.nan_to_num(s), 0)
    ts, tn = np.zeros_like(s), np.zeros_like(n)
    for lag in (365, 730, 1096, 1461, 1826):
        ts[lag:] += s[:-lag]
        tn[lag:] += n[:-lag]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tn >= 10, ts / tn, np.nan).astype(np.float32)


def diwali_distance(days):
    """Days from the nearest Diwali, limited to 15 on either side."""
    gap = np.array([(d - DIWALI).days.to_numpy() for d in days])
    near = gap[np.arange(len(gap)), np.abs(gap).argmin(1)]
    return np.clip(near, -15, 15).astype(np.float32)


class Features:
    """All variables, prepared once for every date and city."""

    def __init__(self, m):
        self.m, a = m, m["aqi"]
        self.days, self.cities = m["days"], m["cities"]
        self.w = neighbours(m["info"])
        roll = lambda x, k, f, mp: getattr(pd.DataFrame(x).rolling(k, min_periods=mp), f)().to_numpy(np.float32)
        nb = nan_dot(a, self.w)
        self.normal = seasonal_normal(a)
        self.nb_normal = nan_dot(self.normal, self.w)
        doy = self.days.dayofyear.to_numpy() * 2 * np.pi / 365.25
        self.sin, self.cos = np.sin(doy).astype(np.float32), np.cos(doy).astype(np.float32)
        self.dow = self.days.dayofweek.to_numpy().astype(np.float32)
        self.diwali = diwali_distance(self.days)
        f = {f"aqi_lag{k}": shift(a, k) for k in range(7)}
        f.update(mean3=roll(a, 3, "mean", 1), mean7=roll(a, 7, "mean", 3), mean14=roll(a, 14, "mean", 5),
                 mean30=roll(a, 30, "mean", 10), std7=roll(a, 7, "std", 3), min7=roll(a, 7, "min", 3), max7=roll(a, 7, "max", 3))
        f["change_1d"] = f["aqi_lag0"] - f["aqi_lag1"]
        f["trend"] = f["mean3"] - f["mean14"]
        f.update(near_lag0=nb, near_lag1=shift(nb, 1), near_mean3=roll(nb, 3, "mean", 1), near_mean7=roll(nb, 7, "mean", 3))
        f["near_change"] = f["near_lag0"] - f["near_lag1"]
        f["normal_today"] = self.normal
        f["anomaly7"] = f["mean7"] - self.normal
        f["stations"] = m["stations"]
        f["pm25_main"], f["pm10_main"] = m["pm25"].astype(np.float32), m["pm10"].astype(np.float32)
        shape = a.shape
        f["latitude"] = np.broadcast_to(m["info"].lat.to_numpy(np.float32), shape)
        f["longitude"] = np.broadcast_to(m["info"].lon.to_numpy(np.float32), shape)
        self.f, self.nb = f, nb
        self.names = list(f) + ["normal_target", "near_normal_target", "season_sin", "season_cos", "weekday", "diwali_days"]

    def table(self, t, c, h):
        """Feature table for origins (day t, city c) and target day t + h."""
        T = t + h
        cols = [v[t, c] for v in self.f.values()]
        cols += [self.normal[T, c], self.nb_normal[T, c], self.sin[T], self.cos[T], self.dow[T], self.diwali[T]]
        return np.column_stack(cols).astype(np.float32)


ZONES = {"Indo-Gangetic Plain": ["Punjab", "Haryana", "Chandigarh", "Delhi", "Uttar Pradesh", "Bihar", "West Bengal"],
         "West and Central": ["Rajasthan", "Gujarat", "Maharashtra", "Madhya Pradesh", "Chhattisgarh"],
         "East": ["Odisha", "Jharkhand"],
         "South": ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu", "Puducherry", "Andaman and Nicobar"],
         "Himalaya and Northeast": ["Jammu and Kashmir", "Ladakh", "Himachal Pradesh", "Uttarakhand", "Sikkim", "Assam",
                                    "Arunachal Pradesh", "Nagaland", "Manipur", "Mizoram", "Tripura", "Meghalaya"]}
ZONE_OF = {s: z for z, states in ZONES.items() for s in states}
SEASONS = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]      # India Meteorological Department seasons


def season(month):
    return np.select([np.isin(month, [1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8, 9])], SEASONS[:3], SEASONS[3])
