"""Automated tests. Run with:  pytest -v"""
import datetime as dt
import io
import json
import re

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import update_data
from aqi_core import HERE, Features, level, load
from forecaster import Forecaster
from texts import COLORS, T

fc = Forecaster()


def test_01_data_is_valid():
    d = pd.read_csv(HERE / "data" / "aqi_daily.csv.gz", parse_dates=["date"])
    assert len(d) >= 543294 and not d.duplicated(["date", "city"]).any() and d.aqi.between(0, 500).all()


def test_02_levels_follow_cpcb_limits():
    assert list(level(np.array([0, 50, 51, 100, 101, 200, 201, 300, 301, 400, 401, 500]))) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_03_features_never_use_the_future():
    day, c, m = fc.m["days"].get_loc(pd.Timestamp("2025-12-01")), np.arange(len(fc.cities)), load(cities=fc.cities)
    before = [Features(m).table(np.full(len(c), day), c, h) for h in (1, 7)]
    m["aqi"][day + 1:] = 499
    after = [Features(m).table(np.full(len(c), day), c, h) for h in (1, 7)]
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(before, after))


def test_04_saved_models_match_the_report():
    t0, t1 = (fc.m["days"].get_loc(pd.Timestamp(x)) for x in fc.cfg["periods"]["test"])
    t, c = np.nonzero(np.isfinite(fc.m["aqi"][t0:t1 + 1]))
    p, score = fc.predict(t + t0, c), json.loads((HERE / "models" / "scores.json").read_text())
    for h in (1, 7):
        goal = t + t0 + h
        y = np.where(goal <= t1 + 1, fc.m["aqi"][np.minimum(goal, len(fc.m["days"]) - 1), c], np.nan)
        assert np.nanmean(np.abs(p[:, h - 1] - y)) == pytest.approx(score["mae"][h - 1], abs=0.01)


@pytest.mark.parametrize("city", ["Delhi", "Mumbai", "Jaipur", "Madikeri"])
def test_05_forecast_is_complete_and_ordered(city):
    f = fc.forecast(city)
    assert len(f) == 7 and ((0 <= f.low) & (f.low <= f.aqi) & (f.aqi <= f.high) & (f.high <= 500)).all()


def test_06_reasons_add_up_to_the_forecast():
    why, base = fc.explain("Delhi", "2025-12-14")
    t, c = fc.origin("Delhi", "2025-12-14"), fc.cities.index("Delhi")
    assert base + sum(why.values()) == pytest.approx(fc.trees[0].predict(fc.F.table(np.array([t]), np.array([c]), 1))[0], abs=0.01)


def test_07_problems_are_reported_clearly():
    with pytest.raises(ValueError, match="No model"):
        fc.forecast("Atlantis")
    with pytest.raises(ValueError, match="outside"):
        fc.forecast("Delhi", "2031-01-01")


def test_08_wrong_download_is_rejected():
    with pytest.raises(ValueError, match="missing"):
        update_data.clean(pd.DataFrame({"date": ["2026-01-01"], "city": ["Delhi"]}))
    row = dict(date="2026-01-01", city="Delhi", no_stations=1, prominent_pollutant="PM10")
    assert len(update_data.clean(pd.DataFrame([dict(row, aqi=120), dict(row, aqi=120), dict(row, aqi=900), dict(row, aqi="x")]))) == 1


def test_09_update_adds_only_newer_days(tmp_path, monkeypatch):
    rows = lambda aqi, *days: "date,city,no_stations,aqi,prominent_pollutant\n" + "".join(f"{d},Delhi,30,{aqi},PM10\n" for d in days)
    online = {"2026": rows(300, "2026-12-29", "2026-12-30", "2026-12-31")}          # the source has one file per year

    def download(url, timeout):
        year = re.search(r"Master(\d{4})", url)[1]
        if year not in online:
            raise OSError("not found")
        return io.BytesIO(online[year].encode())

    monkeypatch.setattr(update_data.urllib.request, "urlopen", download)
    file, january = tmp_path / "aqi_daily.csv.gz", dt.date(2027, 1, 20)
    pd.read_csv(io.StringIO(rows(100, "2026-12-28", "2026-12-29"))).to_csv(file, index=False)
    assert update_data.update(tmp_path, january) == pd.Timestamp("2026-12-31")      # the file of 2027 does not exist yet
    online["2027"] = rows(200, "2027-01-01", "2027-01-02")
    assert update_data.update(tmp_path, january) == pd.Timestamp("2027-01-02")
    assert list(pd.read_csv(file).aqi) == [100, 100, 300, 300, 200, 200]            # stored days are never changed
    online.clear()
    with pytest.raises(OSError):
        update_data.update(tmp_path, january)
    assert len(pd.read_csv(file)) == 6


def test_10_both_languages_are_complete():
    a, b = T.values()
    assert a.keys() == b.keys() and all(len(x[k]) == len(COLORS) == 6 for x in (a, b) for k in ("levels", "effects", "steps"))


def test_11_application_opens_and_responds():
    at = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
    assert not at.exception and at.title[0].value == "India AQI forecast"
    at.selectbox[0].select("Lucknow").run()
    at.radio[0].set_value("हिन्दी").run()
    assert not at.exception and at.title[0].value.startswith("भारत")
