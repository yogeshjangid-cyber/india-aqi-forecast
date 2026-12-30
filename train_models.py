"""Trains and evaluates every model of the project.

Run: python train_models.py          (about 25 minutes on a two-core machine, no GPU)
Time order is respected: the models learn from 2016-2024, all choices are made on the
following year, and the last year (26 Oct 2025 to 25 Oct 2026) is used once, for the final test.
"""
import json
import time
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aqi_core import H, HERE, Features, load
from lstm_model import SequenceData, build, scale, unscale

SEED = 42
OUT = HERE / "models"
PERIODS = {"train": ("2016-06-01", "2024-10-18"), "val": ("2024-10-26", "2025-10-18"), "test": ("2025-10-26", "2026-10-24")}
EDGES = [0, 50, 75, 100, 150, 200, 300, 1000]      # groups for the forecast range
torch.manual_seed(SEED)
torch.set_num_threads(2)
rng = np.random.default_rng(SEED)
began = time.time()
log = lambda *a: print(f"[{(time.time() - began) / 60:5.1f} min]", *a, flush=True)

m = load(until="2026-10-25")          # the period of the report, also after new bulletins were added
F = Features(m)
S = SequenceData(F)
A, days = m["aqi"], m["days"]
seen = np.isfinite(A)


def origins(part, cities=None):
    """Every (day, city) in the period on which a bulletin exists."""
    a, b = (days.get_loc(pd.Timestamp(x)) for x in PERIODS[part])
    ok = seen.copy()
    ok[:a] = ok[b + 1:] = False
    if cities is not None:
        ok[:, ~cities] = False
    return np.nonzero(ok)


def target(t, c):
    return A[np.minimum(t[:, None] + np.arange(1, H + 1), len(days) - 1), c[:, None]]


O = {p: origins(p) for p in PERIODS}
Y = {p: target(*O[p]) for p in PERIODS}
mae = lambda p, y: np.nanmean(np.abs(p - y), 0)
info = {"n": {p: [int(np.isfinite(Y[p][:, h]).sum()) for h in range(H)] for p in PERIODS}}
P = {p: {} for p in ("val", "test")}

# ------------------------------------------------------------------ simple references
for p in P:
    t, c = O[p]
    now, mean30 = A[t, c], F.f["mean30"][t, c]
    P[p]["Persistence"] = np.repeat(now[:, None], H, 1)
    normal = np.stack([F.normal[t + h, c] for h in range(1, H + 1)], 1)
    near = np.stack([F.nb_normal[t + h, c] for h in range(1, H + 1)], 1)
    normal = np.where(np.isfinite(normal), normal, near)
    normal = np.where(np.isfinite(normal), normal, np.where(np.isfinite(mean30), mean30, now)[:, None])
    P[p]["Seasonal normal"] = normal


def table(part, h, cities=None, need_target=True):
    t, c = O[part] if cities is None else origins(part, cities)
    y = target(t, c)[:, h - 1]
    k = np.isfinite(y) if need_target else np.ones(len(t), bool)
    return F.table(t[k], c[k], h), y[k]


# ------------------------------------------------------------------ linear model and random forest
for name, make in [("Ridge regression", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(10.0))),
                   ("Random forest", lambda: RandomForestRegressor(100, min_samples_leaf=20, max_features=.4, max_samples=.15,
                                                                   random_state=SEED, n_jobs=2))]:
    for p in P:
        P[p][name] = np.empty((len(O[p][0]), H), np.float32)
    for h in range(1, H + 1):
        X, y = table("train", h)
        fit = make().fit(X, y)
        for p in P:
            P[p][name][:, h - 1] = fit.predict(table(p, h, need_target=False)[0])
    log(name, np.round(mae(P["val"][name], Y["val"]), 2))

# ------------------------------------------------------------------ LightGBM
space = list(product([31, 63, 127], [100, 300, 1000], [.4, .6, .8], [0, 5, 20]))
tried = [space[i] for i in rng.choice(len(space), 12, replace=False)]


def params(leaves, leaf_size, features, l2, rate=.05):
    return dict(objective="l1", learning_rate=rate, num_leaves=leaves, min_data_in_leaf=leaf_size, feature_fraction=features,
                bagging_fraction=.8, bagging_freq=1, lambda_l2=l2, verbose=-1, num_threads=2, seed=SEED)


def fit_lgb(h, pr, cities=None, rounds=800):
    X, y = table("train", h, cities)
    Xv, yv = table("val", h, cities)
    d = lgb.Dataset(X, y, feature_name=F.names)
    return lgb.train(pr, d, rounds, valid_sets=[lgb.Dataset(Xv, yv, reference=d)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


score = {}
for cfg in tried:
    score[cfg] = [fit_lgb(h, params(*cfg)).best_score["valid_0"]["l1"] for h in (1, 4, 7)]
    log("LightGBM", cfg, np.round(score[cfg], 3))
best = min(score, key=lambda k: np.mean(score[k]))
info["lgb_search"] = {str(k): v for k, v in score.items()}
info["lgb_best"] = dict(zip(["num_leaves", "min_data_in_leaf", "feature_fraction", "lambda_l2"], best))
OUT.mkdir(exist_ok=True)
info["lgb_trees"] = []
for p in P:
    P[p]["LightGBM"] = np.empty((len(O[p][0]), H), np.float32)
for h in range(1, H + 1):
    b = fit_lgb(h, params(*best))
    b.save_model(str(OUT / f"lightgbm_day{h}.txt"), num_iteration=b.best_iteration)
    info["lgb_trees"].append(b.best_iteration)
    for p in P:
        P[p]["LightGBM"][:, h - 1] = b.predict(table(p, h, need_target=False)[0])
log("LightGBM best", best, np.round(mae(P["val"]["LightGBM"], Y["val"]), 2))


# ------------------------------------------------------------------ LSTM
def predict(net, t, c):
    net.eval()
    with torch.no_grad():
        return unscale(np.concatenate([net(*map(torch.from_numpy, S.batch(t[i:i + 8192], c[i:i + 8192]))).numpy()
                                       for i in range(0, len(t), 8192)]))


def fit_lstm(hidden, epochs=8, size=1024):
    torch.manual_seed(SEED)
    net, (t, c), y = build(hidden), O["train"], Y["train"]
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(t) // size + 1))
    order, best_mae, state, history = np.random.default_rng(SEED), np.inf, None, []
    for e in range(epochs):
        net.train()
        mix = order.permutation(len(t))
        for i in range(0, len(mix), size):
            k = mix[i:i + size]
            x, z, start = map(torch.from_numpy, S.batch(t[k], c[k]))
            known = torch.from_numpy(np.isfinite(y[k]))
            goal = torch.from_numpy(scale(np.nan_to_num(y[k])).astype(np.float32))
            loss = (net(x, z, start) - goal).abs()[known].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
        now = mae(predict(net, *O["val"]), Y["val"])
        history.append(float(now.mean()))
        if now.mean() < best_mae:
            best_mae, state = now.mean(), {k: v.clone() for k, v in net.state_dict().items()}
        log(f"LSTM {hidden} epoch {e + 1}", np.round(now, 2))
    net.load_state_dict(state)
    return net, float(best_mae), history


nets = {h: fit_lstm(h) for h in (32, 64, 128)}
size = min(nets, key=lambda h: nets[h][1])
net = nets[size][0].eval()
info["lstm_search"] = {str(h): dict(val_mae=nets[h][1], history=nets[h][2]) for h in nets}
info["lstm_hidden"], info["lstm_parameters"] = size, int(sum(q.numel() for q in net.parameters()))
for p in P:
    P[p]["LSTM"] = predict(net, *O[p]).astype(np.float32)
example = tuple(map(torch.from_numpy, S.batch(O["test"][0][:4], O["test"][1][:4])))
torch.onnx.export(net, example, str(OUT / "lstm.onnx"), input_names=["history", "facts", "start"], output_names=["out"],
                  dynamic_axes={k: {0: "n"} for k in ("history", "facts", "start", "out")}, dynamo=False)

# ------------------------------------------------------------------ hybrid, forecast range, alert rule
weight = []
for h in range(H):
    grid = np.arange(0, 1.01, .05)
    e = [np.nanmean(np.abs(w * P["val"]["LightGBM"][:, h] + (1 - w) * P["val"]["LSTM"][:, h] - Y["val"][:, h])) for w in grid]
    weight.append(round(float(grid[int(np.argmin(e))]), 2))
for p in P:
    P[p]["Hybrid"] = (np.array(weight) * P[p]["LightGBM"] + (1 - np.array(weight)) * P[p]["LSTM"]).astype(np.float32)
low, high = [], []
for h in range(H):
    f, e = P["val"]["Hybrid"][:, h], Y["val"][:, h] - P["val"]["Hybrid"][:, h]
    g = np.digitize(f, EDGES[1:-1])
    low.append([float(np.nanquantile(e[g == k], .1)) for k in range(len(EDGES) - 1)])
    high.append([float(np.nanquantile(e[g == k], .9)) for k in range(len(EDGES) - 1)])
cut = []
for h in range(H):
    f, y = P["val"]["Hybrid"][:, h], Y["val"][:, h]
    k = np.isfinite(y)
    bad = y[k] > 200
    f1 = [2 * ((f[k] > q) & bad).sum() / ((f[k] > q).sum() + bad.sum()) for q in range(140, 221, 2)]
    cut.append(int(range(140, 221, 2)[int(np.argmax(f1))]))
info.update(weight=weight, low=low, high=high, edges=EDGES, alert_cut=cut)
log("weights", weight, "alert cut", cut)
log("Hybrid val", np.round(mae(P["val"]["Hybrid"], Y["val"]), 2), "test", np.round(mae(P["test"]["Hybrid"], Y["test"]), 2))

# ------------------------------------------------------------------ cities the model has never seen
hidden = np.zeros(len(m["cities"]), bool)
hidden[rng.choice(len(hidden), len(hidden) // 5, replace=False)] = True
info["held_out"] = [c for c, x in zip(m["cities"], hidden) if x]
new = {}
for h in (1, 3, 7):
    b = fit_lgb(h, params(*best), ~hidden)
    new[f"new{h}"] = b.predict(table("test", h, need_target=False)[0]).astype(np.float32)
np.savez_compressed(OUT / "predictions.npz", t=O["test"][0], c=O["test"][1], y=Y["test"], held=hidden, **new,
                    **{"test_" + k: v for k, v in P["test"].items()})
info["val_mae"] = {k: [round(float(x), 3) for x in mae(v, Y["val"])] for k, v in P["val"].items()}
info["periods"], info["cities"] = PERIODS, m["cities"]
info["minutes"] = round((time.time() - began) / 60, 1)
(OUT / "config.json").write_text(json.dumps(info, indent=1))
log("done")
