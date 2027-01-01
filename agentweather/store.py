"""Feature Store + Model Registry access.

`get_store()` returns a Hopsworks-backed store when HOPSWORKS_API_KEY is set, otherwise a local
parquet store with identical semantics (upsert on primary key, time-filtered reads, versioned
models). The local store exists so the whole system can be developed and tested offline; in CI and
production everything lives in Hopsworks.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import KEYS, LOCAL_STORE_DIR, MODEL_NAME, STORE_BACKEND

log = logging.getLogger(__name__)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Stable dtypes for feature-group schemas: lowercase names, tz-naive UTC datetimes,
    bool -> int, numeric -> float64/int64, everything else -> string."""
    out = df.copy()
    if out.index.name and out.index.name not in out.columns and not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index()
    out.columns = [str(c).lower() for c in out.columns]
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            out[c] = s.astype("datetime64[ns]")
        elif pd.api.types.is_bool_dtype(s):
            out[c] = s.astype("int64")
        elif pd.api.types.is_integer_dtype(s):
            out[c] = s.astype("int64")
        elif pd.api.types.is_numeric_dtype(s):
            out[c] = s.astype("float64")
        else:
            out[c] = s.astype(str)
    return out


class LocalStore:
    backend = "local"

    def __init__(self, root: Path = LOCAL_STORE_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.root / f"{name}.parquet"

    def insert(self, name: str, df: pd.DataFrame, primary_key: list[str], event_time: str | None = None,
               description: str = "", wait: bool = False) -> None:
        if df is None or df.empty:
            return
        new = normalize(df)
        p = self._path(name)
        if p.exists():
            old = pd.read_parquet(p)
            new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(subset=primary_key, keep="last")
        if event_time:
            new = new.sort_values(event_time)
        new.to_parquet(p, index=False)

    def read(self, name: str, start=None, end=None, event_time: str = "timestamp") -> pd.DataFrame:
        p = self._path(name)
        if not p.exists():
            return pd.DataFrame()
        df = pd.read_parquet(p)
        if start is not None and event_time in df:
            df = df[df[event_time] >= pd.Timestamp(start)]
        if end is not None and event_time in df:
            df = df[df[event_time] <= pd.Timestamp(end)]
        return df.reset_index(drop=True)

    # ---- model registry
    def _model_root(self, name: str) -> Path:
        return self.root / "models" / name

    def save_model(self, local_dir: str | Path, metrics: dict, description: str = "", name: str = MODEL_NAME) -> int:
        root = self._model_root(name)
        root.mkdir(parents=True, exist_ok=True)
        versions = [int(p.name) for p in root.iterdir() if p.name.isdigit()]
        v = max(versions, default=0) + 1
        dst = root / str(v)
        shutil.copytree(local_dir, dst)
        (dst / "_registry.json").write_text(json.dumps({"version": v, "metrics": metrics, "description": description}))
        return v

    def latest_model(self, name: str = MODEL_NAME) -> tuple[Path, dict] | None:
        root = self._model_root(name)
        if not root.exists():
            return None
        versions = sorted(int(p.name) for p in root.iterdir() if p.name.isdigit())
        if not versions:
            return None
        d = root / str(versions[-1])
        return d, json.loads((d / "_registry.json").read_text())


# SQL keywords that offline-store query engines may reject as bare column names
_HW_RENAME = {"timestamp": "event_ts", "rank": "feature_rank", "sample": "sample_idx"}
_HW_BACK = {v: k for k, v in _HW_RENAME.items()}


_TRANSIENT = {"CommitFailedError", "FlightTimedOutError", "FlightUnavailableError"}


def _is_transient(exc: BaseException | None) -> bool:
    """Storage/network faults (OSError includes requests' errors), query-service timeouts and lost
    Delta commit races. Hopsworks wraps the original error, so its cause is checked too."""
    while exc is not None:
        if isinstance(exc, OSError) or type(exc).__name__ in _TRANSIENT:
            return True
        exc = exc.__cause__
    return False


def with_retry(fn, what: str, delays=(5, 20, 60)):
    """Run fn, retrying transient faults. Safe for writes: Hopsworks upserts on the primary key."""
    for delay in delays:
        try:
            return fn()
        except Exception as exc:
            if not _is_transient(exc):
                raise
            log.warning("%s failed (%s: %s), retrying in %ss", what, type(exc).__name__, str(exc)[:200], delay)
            time.sleep(delay)
    return fn()


class HopsworksStore:
    backend = "hopsworks"

    def __init__(self):
        import hopsworks  # heavy import, only when needed

        self.project = hopsworks.login(host=KEYS.hopsworks_host, port=443, api_key_value=KEYS.hopsworks,
                                       project=KEYS.hopsworks_project)
        self.fs = self.project.get_feature_store()
        self.mr = self.project.get_model_registry()
        self._fgs: dict = {}
        self._allow_slow_reads()

    @staticmethod
    def _allow_slow_reads(seconds: int = 60):
        """Hopsworks plans each read with a 5-second limit, which is too short when the
        service is busy. There is no public setting for it, so a changed client only logs a warning."""
        try:
            from hsfs.core import arrow_flight_client

            arrow_flight_client._get_instance().health_check_timeout = seconds
        except Exception as exc:
            log.warning("could not raise the Hopsworks read limit: %s", exc)

    def _fg(self, name: str, primary_key=None, event_time=None, description="", create=True):
        if name in self._fgs:
            return self._fgs[name]
        try:
            fg = self.fs.get_feature_group(name, version=1)
        except Exception:
            fg = None
        if fg is None and create:
            fg = self.fs.get_or_create_feature_group(
                name=name, version=1, primary_key=primary_key, event_time=event_time,
                description=description or name, online_enabled=False)
        if fg is not None:
            self._fgs[name] = fg
        return fg

    def insert(self, name, df, primary_key, event_time=None, description="", wait=False):
        if df is None or df.empty:
            return
        m = lambda c: _HW_RENAME.get(c, c)  # noqa: E731
        fg = self._fg(name, [m(c) for c in primary_key], m(event_time) if event_time else None, description)
        data = normalize(df).rename(columns=_HW_RENAME)
        with_retry(lambda: fg.insert(data, write_options={"wait_for_job": wait}), f"insert into {name}")

    def read(self, name, start=None, end=None, event_time="timestamp"):
        fg = self._fg(name, create=False)
        if fg is None:
            return pd.DataFrame()
        try:
            if start is None and end is None:
                df = with_retry(lambda: fg.read(dataframe_type="pandas"), f"read {name}", delays=(3, 10))
            else:
                ev = fg.get_feature(_HW_RENAME.get(event_time, event_time))
                q = fg.select_all()
                if start is not None:
                    q = q.filter(ev >= pd.Timestamp(start).to_pydatetime())
                if end is not None:
                    q = q.filter(ev <= pd.Timestamp(end).to_pydatetime())
                df = with_retry(lambda: q.read(dataframe_type="pandas"), f"read {name}", delays=(3, 10))
        except Exception as exc:
            if _is_transient(exc):  # an outage must not look like an empty table
                raise
            # empty / not yet materialised
            log.warning("read %s failed: %s", name, exc)
            return pd.DataFrame()
        df = df.rename(columns=_HW_BACK)
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]) and getattr(df[c].dt, "tz", None) is not None:
                df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
        return df.reset_index(drop=True)

    def save_model(self, local_dir, metrics, description="", name=MODEL_NAME):
        numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating)) and np.isfinite(v)}
        model = self.mr.python.create_model(name=name, metrics=numeric, description=description[:1000])
        Path(local_dir, "_registry.json").write_text(json.dumps({"metrics": metrics, "description": description}))
        model.save(str(local_dir))
        return model.version

    def latest_model(self, name=MODEL_NAME):
        try:
            models = self.mr.get_models(name)
        except Exception:
            return None
        if not models:
            return None
        m = max(models, key=lambda x: x.version)
        path = Path(m.download())
        meta_file = path / "_registry.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        meta["version"] = m.version
        return path, meta


@lru_cache(maxsize=1)
def get_store():
    if STORE_BACKEND == "hopsworks":
        log.info("Using Hopsworks feature store")
        return HopsworksStore()
    log.info("Using local parquet store at %s", LOCAL_STORE_DIR)
    return LocalStore()
