"""LSTM on per-series sequences (bug B4 fixed: a window never mixes coins or venues).

Each sample is the last ``window`` minutes of ONE series' inputs, ending at the
forecast time t. Minutes with no data inside a window are zeros plus a
"present" flag of 0, so gaps are visible to the model instead of silently
joining distant minutes. Inputs are scaled with training-only medians and
inter-quartile ranges and clipped to +-5.

Training is cheap on a CPU: every positive minute plus a fresh random share of
negatives each epoch (``neg_share``), with the loss re-weighted so the model's
scores stay comparable. Only the past is ever used: windows end at t.
"""

from __future__ import annotations

import numpy as np
import polars as pl


class SeqData:
    """Per-series minute grids of the inputs, stacked into one array with padding,
    so a window is one fancy-index gather."""

    def __init__(self, source: pl.DataFrame, cols: list[str], window: int, bar_seconds: int = 60):
        self.cols, self.window, self.bar = cols, window, bar_seconds
        parts, self.offset, self.t0 = [], {}, {}
        pos = 0
        for asset in sorted(source["asset"].unique().to_list()):
            a = source.filter(pl.col("asset") == asset).sort("time")
            t = a["time"].dt.replace_time_zone(None).dt.cast_time_unit("us").to_numpy()
            idx = np.round((t - t[0]) / np.timedelta64(bar_seconds, "s")).astype(np.int64)   # robust to jitter
            grid = np.full((idx[-1] + 1 + window - 1, len(cols)), np.nan, np.float32)
            grid[idx + window - 1] = a.select(cols).cast(pl.Float32).to_numpy()
            self.offset[asset], self.t0[asset] = pos + window - 1, t[0]
            parts.append(grid)
            pos += len(grid)
        self.big = np.concatenate(parts)
        self.big[~np.isfinite(self.big)] = np.nan

    def positions(self, rows: pl.DataFrame) -> np.ndarray:
        """Row in ``big`` of each (asset, time); -1 if the series is unknown."""
        out = np.full(rows.height, -1, np.int64)
        t = rows["time"].dt.replace_time_zone(None).dt.cast_time_unit("us").to_numpy()
        assets = rows["asset"].to_numpy()
        for asset in np.unique(assets):
            m = assets == asset
            if asset in self.offset:
                out[m] = self.offset[asset] + np.round((t[m] - self.t0[asset]) / np.timedelta64(self.bar, "s")).astype(np.int64)
        return out

    def windows(self, pos: np.ndarray) -> np.ndarray:
        w = self.big[pos[:, None] + np.arange(-self.window + 1, 1)[None, :]]      # (B, L, F)
        return w


class LSTMModel:
    def __init__(self, params: dict | None = None, seed: int = 0):
        p = dict(params or {})
        self.window = int(p.pop("window", 30))
        self.hidden = int(p.pop("hidden", 64))
        self.epochs = int(p.pop("epochs", 3))
        self.batch = int(p.pop("batch_size", 512))
        self.lr = float(p.pop("lr", 1e-3))
        self.neg_share = float(p.pop("neg_share", 0.15))
        self.threads = int(p.pop("threads", 8))
        self.seed = seed
        self.data: SeqData | None = None
        self.net = None

    # ---- scaling (training rows only) ----
    def _fit_scaler(self, X: np.ndarray):
        self.med = np.nanmedian(X, 0)
        q75, q25 = np.nanpercentile(X, 75, 0), np.nanpercentile(X, 25, 0)
        iqr = q75 - q25
        iqr[~np.isfinite(iqr) | (iqr == 0)] = 1.0
        self.med[~np.isfinite(self.med)] = 0.0
        self.iqr = iqr.astype(np.float32)
        self.med = self.med.astype(np.float32)

    def _prep(self, w: np.ndarray) -> np.ndarray:
        present = np.isfinite(w).any(-1, keepdims=True).astype(np.float32)
        z = np.clip((w - self.med) / self.iqr, -5, 5)
        z = np.nan_to_num(z, nan=0.0)
        return np.concatenate([z, present], -1).astype(np.float32)

    def _build(self, n_in: int):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self, n_in, hidden):
                super().__init__()
                self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1]).squeeze(-1)

        torch.manual_seed(self.seed)
        return Net(n_in, self.hidden)

    def fit(self, rows: pl.DataFrame, source: pl.DataFrame, cols: list[str], label: str,
            bar_seconds: int = 60):
        import torch
        torch.set_num_threads(self.threads)
        rng = np.random.default_rng(self.seed)
        self.data = SeqData(source, cols, self.window, bar_seconds)
        pos = self.data.positions(rows)
        y = rows[label].to_numpy().astype(np.float32)
        ok = pos >= 0
        pos, y = pos[ok], y[ok]
        sample = pos[rng.choice(len(pos), min(len(pos), 200_000), replace=False)]
        self._fit_scaler(self.data.big[sample])
        self.net = self._build(len(cols) + 1)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        # negatives are subsampled: weight them back up, then balance classes
        w_neg = (1.0 / self.neg_share) * len(pos_idx) / max(len(neg_idx), 1)
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
        self.net.train()
        for _ in range(self.epochs):
            take = np.concatenate([pos_idx, rng.choice(neg_idx, int(len(neg_idx) * self.neg_share), replace=False)])
            rng.shuffle(take)
            for b in range(0, len(take), self.batch):
                ib = take[b:b + self.batch]
                xb = torch.from_numpy(self._prep(self.data.windows(pos[ib])))
                yb = torch.from_numpy(y[ib])
                wb = torch.where(yb == 1, torch.tensor(1.0), torch.tensor(float(w_neg)))
                loss = (loss_fn(self.net(xb), yb) * wb).sum() / wb.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, rows: pl.DataFrame) -> np.ndarray:
        import torch
        pos = self.data.positions(rows)
        out = np.full(rows.height, np.nan)
        ok = np.flatnonzero(pos >= 0)
        self.net.eval()
        with torch.no_grad():
            for b in range(0, len(ok), 8192):
                ib = ok[b:b + 8192]
                xb = torch.from_numpy(self._prep(self.data.windows(pos[ib])))
                out[ib] = torch.sigmoid(self.net(xb)).numpy()
        return out
