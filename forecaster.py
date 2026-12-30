"""Loads the trained models and makes forecasts. The application only talks to this file."""
import json

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd

from aqi_core import H, HERE, LEVELS, ZONE_OF, Features, level, load
from lstm_model import SequenceData, unscale

GROUPS = {"recent": ["aqi_lag", "mean", "std7", "min7", "max7", "change_1d", "trend"], "near": ["near_lag", "near_mean", "near_change"],
          "season": ["normal_", "near_normal", "anomaly7", "season_", "weekday", "diwali"], "place": ["latitude", "longitude", "stations", "pm25", "pm10"]}
MAX_AGE = 3           # a forecast needs a bulletin that is not older than this many days


class Forecaster:
    def __init__(self, folder=HERE / "data"):
        self.cfg = json.loads((HERE / "models" / "config.json").read_text())
        self.m = load(folder, self.cfg["cities"])
        self.F, self.last = Features(self.m), self.m["last"]
        self.S = SequenceData(self.F)
        self.cities, self.info = self.m["cities"], self.m["info"]
        self.trees = [lgb.Booster(model_file=str(HERE / "models" / f"lightgbm_day{h}.txt")) for h in range(1, H + 1)]
        self.lstm = ort.InferenceSession(str(HERE / "models" / "lstm.onnx"), providers=["CPUExecutionProvider"])
        self.group = [next(g for g, v in GROUPS.items() if any(n.startswith(x) for x in v)) for n in self.F.names]

    # ---------------------------------------------------------------- the two models and their mixture
    def predict(self, t, c):
        """Hybrid forecast for day numbers t and city numbers c. Returns (n, 7)."""
        t, c = np.asarray(t), np.asarray(c)
        a = np.column_stack([b.predict(self.F.table(t, c, h + 1)) for h, b in enumerate(self.trees)])
        x, z, start = self.S.batch(t, c)
        b = unscale(self.lstm.run(None, {"history": x, "facts": z, "start": start})[0])
        w = np.array(self.cfg["weight"])
        return np.clip(w * a + (1 - w) * b, 0, 500)

    def band(self, p):
        """80% forecast range, from the errors made in the validation year."""
        g = np.digitize(p, self.cfg["edges"][1:-1])
        k = np.arange(H)
        lo, hi = np.array(self.cfg["low"])[k, g], np.array(self.cfg["high"])[k, g]
        return np.clip(np.minimum(p + lo, p), 0, 500), np.clip(np.maximum(p + hi, p), 0, 500)

    # ---------------------------------------------------------------- one city, many cities
    def origin(self, city, date=None):
        """Day number of the latest bulletin of the city on or before the date."""
        if city not in self.cities:
            raise ValueError(f"No model for {city}.")
        day = self.m["days"].get_indexer([pd.Timestamp(date or self.last)])[0]
        if day < 0:
            raise ValueError("The date is outside the data.")
        known = np.flatnonzero(np.isfinite(self.m["aqi"][:day + 1, self.cities.index(city)]))
        if not len(known) or day - known[-1] > MAX_AGE:
            raise ValueError(f"{city} has no bulletin in the last {MAX_AGE} days.")
        return int(known[-1])

    def forecast(self, city, date=None):
        t, c = self.origin(city, date), self.cities.index(city)
        p = self.predict([t], [c])
        lo, hi = self.band(p)
        actual = self.m["aqi"][t + 1:t + 1 + H, c]
        return pd.DataFrame(dict(day=range(1, H + 1), date=self.m["days"][t + 1:t + 1 + H], aqi=p[0].round(), low=lo[0].round(), high=hi[0].round(),
                                 level=level(p[0]), actual=actual))

    def history(self, city, date=None, days=21):
        t, c = self.origin(city, date), self.cities.index(city)
        k = np.arange(max(0, t - days + 1), t + 1)
        return pd.DataFrame(dict(date=self.m["days"][k], aqi=self.m["aqi"][k, c]))

    def all_cities(self, day=1, date=None):
        """Forecast for every city that has a bulletin on the date."""
        t = self.m["days"].get_loc(pd.Timestamp(date or self.last))
        c = np.flatnonzero(np.isfinite(self.m["aqi"][t]))
        p = self.predict(np.full(len(c), t), c)
        out = self.info.iloc[c].reset_index()
        out["today"], out["aqi"] = self.m["aqi"][t, c], p[:, day - 1].round()
        out["level"], out["zone"] = level(p[:, day - 1]), out.state.map(ZONE_OF)
        out["alert"] = p[:, day - 1] > self.cfg["alert_cut"][day - 1]
        return out.sort_values("aqi", ascending=False).reset_index(drop=True)

    def explain(self, city, date=None, day=1):
        """How many AQI points each group of variables adds to or takes from the average."""
        t, c = self.origin(city, date), self.cities.index(city)
        v = self.trees[day - 1].predict(self.F.table(np.array([t]), np.array([c]), day), pred_contrib=True)[0]
        points = pd.Series(v[:-1]).groupby(self.group).sum()
        return {k: float(points[k]) for k in GROUPS}, float(v[-1])
