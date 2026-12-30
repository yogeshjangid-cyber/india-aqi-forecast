"""Descriptive analysis, hypothesis tests, tables and figures of the report.

Run after train_models.py:   python analysis.py results
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from aqi_core import DIWALI, H, HERE, LEVELS, SEASONS, ZONE_OF, ZONES, Features, level, load, season

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT.mkdir(exist_ok=True)
R, SEED = {}, 42
MODELS = ["Persistence", "Seasonal normal", "Ridge regression", "Random forest", "LightGBM", "LSTM", "Hybrid"]
FULL_YEAR = ("2025-10-26", "2026-10-25")

# ------------------------------------------------------------ 1. data profile
d = pd.read_csv(HERE / "data" / "aqi_daily.csv.gz", parse_dates=["date"])
d = d[d.date <= FULL_YEAR[1]].copy()                         # the period of the report, also after new bulletins were added
info = pd.read_csv(HERE / "data" / "cities.csv").set_index("city")
d["zone"] = d.city.map(info.state).map(ZONE_OF)
d["year"], d["month"] = d.date.dt.year, d.date.dt.month
d["season"], d["level"] = season(d.month), level(d.aqi)
cfg = json.loads((HERE / "models" / "config.json").read_text())
m = load(cities=cfg["cities"], until=FULL_YEAR[1])
modelled = d[d.city.isin(m["cities"])]
R["data"] = dict(records=len(d), cities=d.city.nunique(), states=info.state.nunique(), first=str(d.date.min().date()), last=str(d.date.max().date()),
                 days=(d.date.max() - d.date.min()).days + 1, no_bulletin=int((d.date.max() - d.date.min()).days + 1 - d.date.nunique()),
                 modelled_cities=len(m["cities"]), modelled_records=len(modelled), mean=d.aqi.mean(), sd=d.aqi.std(), median=d.aqi.median(),
                 low=int(d.aqi.min()), high=int(d.aqi.max()), skew=d.aqi.skew(), one_station=float((d.no_stations <= 1).mean()))
R["years"] = {int(y): [int(g.city.nunique()), len(g), float(g.aqi.mean()), float(g.aqi.median())] for y, g in d.groupby("year")}
R["levels"] = {LEVELS[k]: [int(n), float(n / len(d))] for k, n in d.level.value_counts().sort_index().items()}
R["zones"] = {z: int((info.loc[m["cities"]].state.map(ZONE_OF) == z).sum()) for z in ZONES}
pol = d.prominent_pollutant.fillna("")
R["pollutant"] = {p: float(pol.str.contains(p, regex=False).mean()) for p in ("PM10", "PM2.5", "O3", "CO", "NO2", "SO2", "NH3")}

# ------------------------------------------------------------ 2. season, trend, Diwali, ranking
r = d[(d.date >= "2023-10-26") & (d.date <= FULL_YEAR[1])]
R["zone_season"] = {z: {s: float(v) for s, v in r[r.zone == z].groupby("season").aqi.mean().items()} for z in ZONES}
R["zone_season"]["All cities"] = {s: float(v) for s, v in r.groupby("season").aqi.mean().items()}
q = r.pivot_table(index="city", columns="season", values="aqi", aggfunc=["mean", "size"])
q = q["mean"][(q["size"].fillna(0) >= 60).all(axis=1)][SEASONS]
f = stats.friedmanchisquare(*[q[s] for s in SEASONS])
R["H1"] = dict(cities=len(q), chi2=f.statistic, p=f.pvalue, W=f.statistic / (len(q) * 3), medians=q.median().to_dict(),
               ratio=float((q["Winter"] / q["Monsoon"]).median()))
month_zone = r.pivot_table(index="month", columns="zone", values="aqi")

y = d[d.year.between(2018, 2025)].groupby(["city", "year"]).aqi.agg(["size", "mean"]).unstack()
panel = y["mean"][(y["size"].fillna(0) >= 200).all(axis=1)]
slope = panel.apply(lambda v: stats.theilslopes(v, panel.columns)[0], axis=1)
w = stats.wilcoxon(slope)
R["H2"] = dict(cities=len(panel), median_slope=slope.median(), down=int((slope < 0).sum()), W=w.statistic, p=w.pvalue,
               annual={int(k): float(v) for k, v in panel.mean().items()}, change=float(panel[2025].mean() / panel[2018].mean() - 1),
               delhi={int(k): float(v) for k, v in panel.loc["Delhi"].items()}, zones=info.loc[panel.index].state.map(ZONE_OF).value_counts().to_dict())
share = d[d.city.isin(panel.index) & d.year.between(2018, 2025)].groupby("year")["level"].value_counts(normalize=True).unstack().fillna(0)
R["poor_share"] = {int(k): float(v) for k, v in share[[3, 4, 5]].sum(axis=1).items()}

g = d[(d.date >= FULL_YEAR[0]) & (d.date <= FULL_YEAR[1])].groupby("city").aqi.agg(["size", "mean"])
g = g[g["size"] >= 300].sort_values("mean")
bad = d[(d.date >= FULL_YEAR[0]) & (d.aqi > 200)].groupby("city").size()
rank = lambda x: [[c, info.state[c], float(v["mean"]), int(bad.get(c, 0)), int(v["size"])] for c, v in x.iterrows()]
R["worst"], R["best_cities"], R["ranked_cities"] = rank(g[::-1].head(10)), rank(g.head(10)), len(g)

NCR = set("Delhi Gurugram Faridabad Sonipat Rohtak Jind Karnal Panipat Bhiwani Bahadurgarh Ballabgarh Dharuhera Manesar Narnaul Palwal Mandikhera Panchgaon Ghaziabad "
          "Noida Meerut Hapur Baghpat Baraut Bulandshahr Khurja Muzaffarnagar Shamli Modinagar Loni Khora Alwar Bhiwadi Bharatpur Khairthal".split()) | {"Charkhi Dadri", "Greater Noida"}
out = bad[~bad.index.isin(NCR)].sort_values(ascending=False)
R["outside_ncr"] = dict(share=float(out.sum() / bad.sum()), cities30=int((out >= 30).sum()), top={k: int(v) for k, v in out.head(3).items()}, poor_days=int(bad.sum()))
hi = panel[2018] > panel[2018].median()
rho = stats.spearmanr(panel[2018], slope)
R["H2"].update(high=[int(hi.sum()), panel[hi][2018].mean(), panel[hi][2025].mean()], low=[int((~hi).sum()), panel[~hi][2018].mean(), panel[~hi][2025].mean()],
               rho=rho.statistic, rho_p=rho.pvalue)

rows = []
for D in DIWALI[2:11]:                                    # 2017 to 2025
    k = d[(d.date >= D - pd.Timedelta(days=7)) & (d.date <= D + pd.Timedelta(days=7))].copy()
    k["offset"] = (k.date - D).dt.days
    k["festival"] = D.year
    rows.append(k)
e = pd.concat(rows)
e["group"] = np.where(e.zone == "Indo-Gangetic Plain", "Indo-Gangetic Plain", "Rest of India")
diwali = e.groupby(["group", "offset"]).aqi.mean().unstack(0)
b = e[e.offset.between(-5, -1)].groupby(["group", "city", "festival"]).aqi.mean()
a = e[e.offset == 1].groupby(["group", "city", "festival"]).aqi.mean()
both = pd.concat([b, a], axis=1, keys=["before", "after"]).dropna()
R["diwali"] = {}
for z, k in both.groupby(level=0):
    t = stats.wilcoxon(k.after - k.before)
    R["diwali"][z] = dict(n=len(k), before=k.before.mean(), after=k.after.mean(), up=float((k.after > k.before).mean()), p=t.pvalue)

# ------------------------------------------------------------ 3. accuracy on the test year
Z = np.load(HERE / "models" / "predictions.npz")
t, c, Y = Z["t"], Z["c"], Z["y"]
P = {k: Z["test_" + k] for k in MODELS}
day = m["days"].to_numpy()
zone = info.loc[m["cities"]].state.map(ZONE_OF).to_numpy()[c]


def measures(y, p):
    k = np.isfinite(y) & np.isfinite(p)
    y, p = y[k], p[k]
    gap = np.abs(level(y) - level(p))
    return dict(n=int(k.sum()), mae=np.abs(y - p).mean(), rmse=np.sqrt(((y - p) ** 2).mean()), r2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                bias=(p - y).mean(), same=(gap == 0).mean(), near=(gap <= 1).mean())


R["test"] = {k: [measures(Y[:, h], P[k][:, h]) for h in range(H)] for k in MODELS}
R["val"] = cfg["val_mae"]


def diebold_mariano(p1, p2, h):
    """Compares absolute errors day by day; the variance allows for correlation between nearby days."""
    k = np.isfinite(Y[:, h - 1])
    gap = np.abs(Y[k, h - 1] - p1[k, h - 1]) - np.abs(Y[k, h - 1] - p2[k, h - 1])
    x = pd.Series(gap).groupby(t[k]).mean().to_numpy()
    n, L, v = len(x), max(7, h + 6), x - x.mean()
    var = (v @ v) / n + 2 * sum((1 - j / (L + 1)) * (v[j:] @ v[:-j]) / n for j in range(1, L + 1))
    z = x.mean() / np.sqrt(var / n)
    return dict(days=n, diff=x.mean(), z=z, p=2 * stats.norm.sf(abs(z)))


R["H3"] = {h: diebold_mariano(P["Hybrid"], P["Persistence"], h) for h in (1, 3, 7)}
R["H4"] = {h: diebold_mariano(P["LightGBM"], P["LSTM"], h) for h in range(1, H + 1)}
R["hybrid_vs_lgb"] = {h: diebold_mariano(P["Hybrid"], P["LightGBM"], h) for h in (1, 3, 7)}
R["hybrid_vs_lstm"] = {h: diebold_mariano(P["Hybrid"], P["LSTM"], h) for h in (1, 3, 7)}
R["cities_improved"] = {}
for h in (1, 3, 7):
    x = pd.DataFrame(dict(c=c, a=np.abs(Y[:, h - 1] - P["Hybrid"][:, h - 1]), b=np.abs(Y[:, h - 1] - P["Persistence"][:, h - 1]))).dropna().groupby("c").mean()
    R["cities_improved"][h] = [int((x.a < x.b).sum()), len(x)]
R["by_group"] = {}
for h in (1, 7):
    s = season(pd.DatetimeIndex(day[np.minimum(t + h, len(day) - 1)]).month)
    for name, labels, keys in (("season", s, SEASONS), ("zone", zone, list(ZONES))):
        R["by_group"][f"{name}{h}"] = {k: [measures(Y[labels == k, h - 1], P[q][labels == k, h - 1])["mae"] for q in ("Persistence", "Hybrid")] +
                                       [float(np.nanmean(Y[labels == k, h - 1]))] for k in keys}
i = m["cities"].index("Delhi")
R["delhi"] = {h: {k: measures(Y[c == i, h - 1], P[k][c == i, h - 1]) for k in ("Persistence", "Hybrid")} for h in (1, 3, 7)}

# ------------------------------------------------------------ 4. forecast range and alerts
edges = np.array(cfg["edges"])


def band(p, h):
    g_ = np.digitize(p, edges[1:-1])
    return np.maximum(p + np.array(cfg["low"][h - 1])[g_], 0), np.minimum(p + np.array(cfg["high"][h - 1])[g_], 500)


R["range"] = {}
for h in range(1, H + 1):
    lo, hi = band(P["Hybrid"][:, h - 1], h)
    y_ = Y[:, h - 1]
    k = np.isfinite(y_)
    s = season(pd.DatetimeIndex(day[np.minimum(t + h, len(day) - 1)]).month)
    inside = (y_ >= lo) & (y_ <= hi)
    R["range"][h] = dict(inside=inside[k].mean(), width=(hi - lo)[k].mean(), seasons={x: inside[k & (s == x)].mean() for x in SEASONS})


def alert(flag, y_):
    k = np.isfinite(y_)
    flag, true = flag[k], y_[k] > 200
    tp = (flag & true).sum()
    return dict(days=int(true.sum()), base=true.mean(), raised=int(flag.sum()), precision=tp / flag.sum(), recall=tp / true.sum(), f1=2 * tp / (flag.sum() + true.sum()))


R["alert_cut"] = cfg["alert_cut"]
R["alert"] = {h: {"Persistence": alert(P["Persistence"][:, h - 1] > 200, Y[:, h - 1]), "Hybrid at 200": alert(P["Hybrid"][:, h - 1] > 200, Y[:, h - 1]),
                  "Hybrid at chosen cut-off": alert(P["Hybrid"][:, h - 1] > cfg["alert_cut"][h - 1], Y[:, h - 1])} for h in (1, 3, 7)}
new_bad = {}
for h in (1, 3, 7):                                       # the harder case: air is not poor today
    k = P["Persistence"][:, 0] <= 200
    new_bad[h] = alert((P["Hybrid"][:, h - 1] > cfg["alert_cut"][h - 1])[k], Y[k, h - 1])
R["alert_new"] = new_bad

# ------------------------------------------------------------ 5. cities the model never saw
R["H5"] = dict(cities=int(Z["held"].sum()), names=cfg["held_out"])
for h in (1, 3, 7):
    k = Z["held"][c] & np.isfinite(Y[:, h - 1])
    x = pd.DataFrame(dict(c=c[k], new=np.abs(Y[k, h - 1] - Z[f"new{h}"][k]), known=np.abs(Y[k, h - 1] - P["LightGBM"][k, h - 1]),
                          today=np.abs(Y[k, h - 1] - P["Persistence"][k, h - 1])))
    z = x.groupby("c").mean()
    test = stats.wilcoxon(z.new - z.known)
    R["H5"][h] = dict(n=len(z), new=x.new.mean(), known=x.known.mean(), today=x.today.mean(), worse=int((z.new > z.known).sum()),
                      median_gap=float((z.new - z.known).median()), p=test.pvalue)

# ------------------------------------------------------------ 6. explanation (SHAP values in AQI points)
F = Features(m)
FAMILY = {"This city's recent AQI": ["aqi_lag", "mean", "std7", "min7", "max7", "change_1d", "trend"], "Nearby cities": ["near_lag", "near_mean", "near_change"],
          "Season and calendar": ["normal_", "near_normal", "anomaly7", "season_", "weekday", "diwali"],
          "Location and monitoring": ["latitude", "longitude", "stations", "pm25", "pm10"]}
fam = [next(k for k, v in FAMILY.items() if any(n.startswith(x) for x in v)) for n in F.names]
pick = np.random.default_rng(SEED).choice(len(t), 8000, replace=False)
R["shap"], top = {}, {}
for h in range(1, H + 1):
    b_ = lgb.Booster(model_file=str(HERE / "models" / f"lightgbm_day{h}.txt"))
    v = np.abs(b_.predict(F.table(t[pick], c[pick], h), pred_contrib=True)[:, :-1]).mean(0)
    top[h] = pd.Series(v, F.names).sort_values(ascending=False)
    R["shap"][h] = dict(family={k: float(v[[x == k for x in fam]].sum() / v.sum()) for k in FAMILY}, top={k: float(x) for k, x in top[h].head(12).items()})
R["models"] = {k: cfg[k] for k in ("weight", "lgb_best", "lgb_trees", "lgb_search", "lstm_hidden", "lstm_parameters", "lstm_search", "n", "periods", "minutes")}
R["n_features"] = len(F.names)
hy = R["test"]["Hybrid"]
scores = dict(n=[x["n"] for x in hy], first=FULL_YEAR[0], last=FULL_YEAR[1], mae=[float(x["mae"]) for x in hy], today=[float(x["mae"]) for x in R["test"]["Persistence"]],
              same=[float(x["same"]) for x in hy], near=[float(x["near"]) for x in hy])
(HERE / "models" / "scores.json").write_text(json.dumps(scores, indent=1))          # shown in the application
json.dump(R, open(OUT / "results.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))

# ------------------------------------------------------------ 7. figures
INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": "#c9c9c9", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "lines.linewidth": 2,
                     "lines.solid_capstyle": "round", "xtick.major.size": 0, "ytick.major.size": 0})


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=170)
    plt.close()


def end_label(ax, x, y_, text, color, up=0):
    ax.plot([x], [y_], "o", color=color, ms=7, mec="white", mew=1.6, clip_on=False, zorder=5)
    ax.annotate(text, (x, y_), xytext=(9, up), textcoords="offset points", va="center", fontsize=10.5, annotation_clip=False)


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
for z, col in zip(ZONES, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)):
    ax.plot(range(12), month_zone[z], color=col)
    end_label(ax, 11, month_zone[z].iloc[-1], z, col, {"Indo-Gangetic Plain": 4, "East": -4}.get(z, 0))
ax.set_xticks(range(12), MONTHS); ax.set_ylim(0); ax.set_ylabel("Mean AQI"); ax.margins(x=.02); fig.subplots_adjust(right=.75); save("fig_months")

fig, ax = plt.subplots(figsize=(6.2, 3.3))
yr = panel.columns.to_numpy()
ax.fill_between(yr, panel.quantile(.25), panel.quantile(.75), color=BLUE, alpha=.12, lw=0)
ax.plot(yr, panel.mean(), color=BLUE)
for x in (2018, 2020, 2025):
    ax.plot([x], [panel[x].mean()], "o", color=BLUE, ms=7, mec="white", mew=1.6)
    ax.annotate(f"{panel[x].mean():.1f}", (x, panel[x].mean()), xytext=(0, 9 if x != 2020 else -16), textcoords="offset points", ha="center")
ax.text(2021.1, panel[2021].quantile(.75) - 11, "Middle half of cities", color=MUTE, fontsize=10)
ax.set_ylim(0); ax.set_ylabel("Annual mean AQI"); ax.set_xticks(yr); save("fig_trend")

fig, ax = plt.subplots(figsize=(6.4, 3.3))
for z, col in (("Indo-Gangetic Plain", BLUE), ("Rest of India", ORANGE)):
    ax.plot(diwali.index, diwali[z], color=col)
    end_label(ax, 7, diwali[z].iloc[-1], z, col)
ax.axvline(0, color=MUTE, lw=1.3, ls=(0, (6, 4))); ax.set_ylim(0)
ax.annotate("Diwali", (0, ax.get_ylim()[1]), xytext=(-5, -4), textcoords="offset points", ha="right", va="top", color=MUTE)
ax.set_xticks(range(-7, 8, 1)); ax.set_xlabel("Days before (-) and after Diwali"); ax.set_ylabel("Mean AQI"); save("fig_diwali")

fig, ax = plt.subplots(figsize=(6.6, 3.8))
style = {"Persistence": ("#8c8c8c", "-"), "Seasonal normal": ("#bdbdbd", "-"), "Ridge regression": (YELLOW, "-"), "Random forest": (AQUA, "-"),
         "LightGBM": (ORANGE, "-"), "LSTM": (VIOLET, "-"), "Hybrid": (BLUE, "-")}
for k in MODELS:
    ax.plot(range(1, 8), [x["mae"] for x in R["test"][k]], color=style[k][0], label=k, lw=3 if k == "Hybrid" else 1.8, zorder=4 if k == "Hybrid" else 3)
ax.set_xlabel("Days ahead"); ax.set_ylabel("Mean absolute error (AQI points)"); ax.set_xticks(range(1, 8)); ax.set_ylim(15, 37); ax.set_yticks(range(15, 36, 5))
ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1, .5)); save("fig_horizon")

fig, ax = plt.subplots(figsize=(6.6, 3.4))
k = c == i
x = pd.DatetimeIndex(day[t[k] + 1])
lo, hi = band(P["Hybrid"][k, 0], 1)
ax.fill_between(x, lo, hi, color=BLUE, alpha=.16, lw=0, label="80% range")
ax.plot(x, Y[k, 0], color="#8c8c8c", lw=1.3, label="Reported AQI")
ax.plot(x, P["Hybrid"][k, 0], color=BLUE, lw=1.5, label="Forecast made one day earlier")
ax.set_ylabel("AQI, Delhi"); ax.set_ylim(0, 510); ax.legend(frameon=False, fontsize=10, loc="upper right")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y")); ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(11, 1, 3, 5, 7, 9))); save("fig_delhi")

fig, ax = plt.subplots(figsize=(6.6, 3.1))
left = np.zeros(3)
hs = (1, 3, 7)
for z, col in zip(FAMILY, (BLUE, ORANGE, AQUA, YELLOW)):
    v = np.array([R["shap"][h]["family"][z] * 100 for h in hs])
    ax.barh(range(3), v - .4, left=left, height=.5, color=col, label=z)
    for j in range(3):
        if v[j] > 7:
            ax.text(left[j] + v[j] / 2, j, f"{v[j]:.0f}%", ha="center", va="center", color="white" if col == BLUE else INK, fontsize=10.5)
    left += v
ax.set_yticks(range(3), [f"{h} day{'s' if h > 1 else ''} ahead" for h in hs]); ax.invert_yaxis(); ax.grid(False); ax.set_xticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(axis="y", labelsize=11, labelcolor=INK); ax.legend(frameon=False, ncol=2, fontsize=10, loc="upper center", bbox_to_anchor=(.45, -.02)); save("fig_shap_family")

fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.7))
for ax, h in zip(axs, (1, 7)):
    v = top[h].head(8)[::-1]
    ax.barh(v.index, v, color=BLUE, height=.55)
    for j, x in enumerate(v):
        ax.text(x + v.max() * .02, j, f"{x:.1f}", va="center", fontsize=9.5)
    ax.set_title(f"{h} day{'s' if h > 1 else ''} ahead", loc="left", fontsize=11); ax.grid(False); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, v.max() * 1.16); ax.tick_params(axis="y", labelsize=9, labelcolor=INK)
save("fig_shap_top")
print("analysis finished")
