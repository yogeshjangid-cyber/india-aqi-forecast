"""LSTM network and the inputs it needs."""
import numpy as np

from aqi_core import H, SEQ

scale = lambda x: (np.log1p(x) - 4.6) / 0.6          # keeps typical AQI values near zero
unscale = lambda z: np.expm1(z * 0.6 + 4.6)


class SequenceData:
    """Builds the 30-day history and the known facts about the next 7 days."""

    def __init__(self, F):
        import pandas as pd
        self.F, a = F, F.m["aqi"]
        normal = np.where(np.isfinite(F.normal), F.normal, F.nb_normal)
        fill = pd.DataFrame(a).ffill(limit=7).to_numpy(np.float32)
        base = np.where(np.isfinite(fill), fill, normal)
        self.level = np.where(np.isfinite(base), base, 100).astype(np.float32)
        near = np.where(np.isfinite(F.nb), F.nb, self.level)
        has = np.isfinite(normal)
        self.normal = np.where(has, normal, F.f["mean30"])
        self.normal = np.where(np.isfinite(self.normal), self.normal, 100).astype(np.float32)
        D, C = a.shape
        season = lambda v: np.broadcast_to(v[:, None], (D, C))
        self.hist = np.stack([scale(self.level), np.isfinite(a).astype(np.float32), scale(near),
                              scale(self.normal), season(F.sin), season(F.cos)], -1).astype(np.float32)
        d = F.diwali
        self.future = np.stack([scale(self.normal), has.astype(np.float32), season(F.sin), season(F.cos),
                                season(np.where(np.abs(d) < 15, d / 15, 0)), season(((d >= 0) & (d <= 2)).astype(np.float32))],
                               -1).astype(np.float32)
        info = F.m["info"]
        self.place = np.column_stack([(info.lat - 23) / 7, (info.lon - 80) / 6]).astype(np.float32)

    def batch(self, t, c):
        """History (n, 30, 6), other facts (n, 44) and the starting level (n,)."""
        back = t[:, None] + np.arange(-SEQ + 1, 1)
        ahead = t[:, None] + np.arange(1, H + 1)
        x = self.hist[back, c[:, None]]
        z = np.concatenate([self.future[ahead, c[:, None]].reshape(len(t), -1), self.place[c]], 1)
        return x, z, x[:, -7:, 0].mean(1)


def build(hidden=64, dropout=0.1):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(6, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden + 44, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, H))

        def forward(self, x, z, start):
            last = self.lstm(x)[0][:, -1]
            return start[:, None] + self.head(torch.cat([last, z], 1))   # change from the recent level

    return Net()
