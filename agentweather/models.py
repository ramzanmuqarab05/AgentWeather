"""Forecasting model families. Every forecaster predicts target_<m> (the value 24h after the row's
timestamp) through the same interface:

    model.fit(frame, train_rows)
    model.predict(frame, rows) -> np.ndarray

`frame` is the full feature table sorted on a contiguous hourly index and `rows` are integer
positions, so sequence models (LSTM) can look back and state-space models (SARIMAX) can filter
over history, while tabular models simply index the rows.

Families: naive (value 24h before target time), Ridge, Random Forest (classical ML),
LSTM (deep learning, PyTorch), SARIMAX with daily Fourier terms (statistical).
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZON, LSTM_EPOCHS, LSTM_SEQ_LEN, SARIMAX_TRAIN_DAYS, TARGET_BOUNDS

log = logging.getLogger(__name__)


class Forecaster:
    family = "base"

    def __init__(self, target: str):
        self.target = target

    def fit(self, frame: pd.DataFrame, train_rows: np.ndarray) -> "Forecaster":
        return self

    def _predict(self, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        lo, hi = TARGET_BOUNDS.get(self.target, (-np.inf, np.inf))
        return np.clip(np.asarray(self._predict(frame, np.asarray(rows)), dtype=float), lo, hi)


class NaiveForecaster(Forecaster):
    """Persistence baseline: forecast for t+24 = observation at t (the value 24h before)."""
    family = "naive"

    def _predict(self, frame, rows):
        return frame[self.target].to_numpy(dtype=float)[rows]


class SklearnForecaster(Forecaster):
    def __init__(self, target, family: str, feature_cols: list[str]):
        super().__init__(target)
        self.family = family
        self.feature_cols = feature_cols
        if family == "ridge":
            self.model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        elif family == "random_forest":
            self.model = RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                               max_features=0.5, n_jobs=-1, random_state=42)
        else:
            raise ValueError(family)

    def fit(self, frame, train_rows):
        X = frame[self.feature_cols].to_numpy(dtype=float)[train_rows]
        y = frame[f"target_{self.target}"].to_numpy(dtype=float)[train_rows]
        self.model.fit(X, y)
        return self

    def _predict(self, frame, rows):
        return self.model.predict(frame[self.feature_cols].to_numpy(dtype=float)[rows])


# ----------------------------------------------------------------------------- LSTM
def _torch():
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return torch


class LSTMForecaster(Forecaster):
    """Single-output LSTM over the last 24 hourly feature vectors. It learns the residual over
    persistence, target(t+24) - obs(t), which is far easier to fit than the raw level."""
    family = "lstm"

    def __init__(self, target, feature_cols, hidden=48, epochs=LSTM_EPOCHS, seq_len=LSTM_SEQ_LEN, seed=42):
        super().__init__(target)
        self.feature_cols, self.hidden, self.epochs, self.seq_len, self.seed = feature_cols, hidden, epochs, seq_len, seed
        self.state_dict = None

    def _net(self):
        torch = _torch()
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s, n_in, hidden):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                s.drop = nn.Dropout(0.1)
                s.head = nn.Linear(hidden, 1)

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(s.drop(out[:, -1, :])).squeeze(-1)

        return Net(len(self.feature_cols), self.hidden)

    def _windows(self, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
        idx = rows[:, None] + np.arange(-self.seq_len + 1, 1)[None, :]
        return X[np.clip(idx, 0, None)]

    def _scaled(self, frame):
        X = frame[self.feature_cols].to_numpy(dtype=float)
        return np.nan_to_num((X - self.x_mean) / self.x_std)

    def fit(self, frame, train_rows):
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X_raw = frame[self.feature_cols].to_numpy(dtype=float)[train_rows]
        self.x_mean, self.x_std = np.nanmean(X_raw, 0), np.nanstd(X_raw, 0) + 1e-6
        resid = self._resid(frame)
        y = resid[train_rows]
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y) + 1e-6)
        X = self._scaled(frame)
        n_hold = max(int(len(train_rows) * 0.1), 1)  # chronological holdout for early stopping
        tr, ho = train_rows[:-n_hold], train_rows[-n_hold:]
        ys = (resid - self.y_mean) / self.y_std
        Xtr = torch.tensor(self._windows(X, tr), dtype=torch.float32)
        ytr = torch.tensor(ys[tr], dtype=torch.float32)
        Xho = torch.tensor(self._windows(X, ho), dtype=torch.float32)
        yho = torch.tensor(ys[ho], dtype=torch.float32)
        net = self._net()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = torch.nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), 128):
                b = perm[i:i + 128]
                opt.zero_grad()
                loss = loss_fn(net(Xtr[b]), ytr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                hl = float(loss_fn(net(Xho), yho))
            if hl < best - 1e-4:
                best, best_state, bad = hl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4:
                    break
        self.state_dict = best_state or net.state_dict()
        return self

    def _predict(self, frame, rows):
        torch = _torch()
        net = self._net()
        net.load_state_dict(self.state_dict)
        net.eval()
        X = self._scaled(frame)
        with torch.no_grad():
            out = net(torch.tensor(self._windows(X, rows), dtype=torch.float32)).numpy()
        return out * self.y_std + self.y_mean + frame[self.target].to_numpy(dtype=float)[rows]

    def _resid(self, frame):
        return frame[f"target_{self.target}"].to_numpy(dtype=float) - frame[self.target].to_numpy(dtype=float)


# ----------------------------------------------------------------------------- SARIMAX
def fourier(ts: pd.DatetimeIndex, k: int = 3) -> np.ndarray:
    """Deterministic exogenous regressors (known in advance): constant + daily harmonics."""
    h = ts.hour.to_numpy() + ts.minute.to_numpy() / 60
    cols = [np.ones(len(ts))]
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * h / 24), np.cos(2 * np.pi * i * h / 24)]
    return np.column_stack(cols)


class SarimaxForecaster(Forecaster):
    """SARIMAX(2,0,0)x(1,0,0,24) errors around a daily Fourier mean. 24-step-ahead forecasts are computed in closed
    form from the Kalman-filtered state: y_hat(t+24) = x(t+24)·beta + Z T^24 a(t|t)."""
    family = "sarimax"
    order = (2, 0, 0)
    seasonal_order = (1, 0, 0, 24)

    def fit(self, frame, train_rows):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        rows = train_rows[-SARIMAX_TRAIN_DAYS * 24:]
        y = frame[self.target].to_numpy(dtype=float)[rows[0]:rows[-1] + 1]
        ts = frame.index[rows[0]:rows[-1] + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(y, exog=fourier(ts), order=self.order, seasonal_order=self.seasonal_order, trend="n").fit(disp=False, maxiter=200)
        self.params = res.params
        return self

    def _predict(self, frame, rows):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        start = max(0, int(rows.min()) - 24 * 14)  # two weeks of burn-in for the filter
        end = int(rows.max()) + 1
        y = frame[self.target].to_numpy(dtype=float)[start:end]
        ts = frame.index[start:end]
        X = fourier(ts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(y, exog=X, order=self.order, seasonal_order=self.seasonal_order, trend="n")
            res = mod.filter(self.params)
        n_exog = X.shape[1]
        beta = np.asarray(self.params)[:n_exog]
        T = np.asarray(mod.ssm["transition"])
        Z = np.asarray(mod.ssm["design"])
        T = T[:, :, 0] if T.ndim == 3 else T
        Z = Z[:, :, 0] if Z.ndim == 3 else Z
        u = (Z @ np.linalg.matrix_power(T, HORIZON) @ res.filtered_state).ravel()
        x_future = fourier(ts + pd.Timedelta(hours=HORIZON)) @ beta
        pred = u + x_future
        return pred[rows - start]


FAMILIES = ["naive", "ridge", "random_forest", "lstm", "sarimax"]


def make(family: str, target: str, feature_cols: list[str]) -> Forecaster:
    if family == "naive":
        return NaiveForecaster(target)
    if family in ("ridge", "random_forest"):
        return SklearnForecaster(target, family, feature_cols)
    if family == "lstm":
        return LSTMForecaster(target, feature_cols)
    if family == "sarimax":
        return SarimaxForecaster(target)
    raise ValueError(family)
