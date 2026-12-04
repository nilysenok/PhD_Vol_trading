"""Проверка H22: собственная загрузка рядов и метрики (без импорта models_v2.gl3v.xgbfix.*).

QLIKE r - ln r - 1, r = y/F; потеря строки = среднее потерь зёрен; М17 = среднее по бумагам от средней потери бумаги;
D1 = среднее годовых пулов. Строки с датой прогноза позже 31.12.2025 не материализуются (фильтр при чтении).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
SER = ROOT / "data/regen/gl3v/UPR8"
LAST = pd.Timestamp("2025-12-31")
H = 22
GOAL = 1.100


def read(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    return d[(d["date"].dt.year >= 2017)][["date", "ticker", "y", "F"]].copy()


def seed_frames(files_by_seed: dict) -> dict:
    """seed -> кадр (dev + add)."""
    return {s: pd.concat([read(p) for p in ps], ignore_index=True) for s, ps in files_by_seed.items()}


def l6_files() -> dict:
    return {s: [SER / f"UPR8.XG22.L6_{w}_s{s}.parquet" for w in ("dev", "add")] for s in (42, 43, 44)}


def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def losses(frames: dict) -> pd.DataFrame:
    """Строго: y > 0, одинаковые ключи у всех зёрен, дубли — отказ. Столбцы: date, ticker, y, l42.., a (среднее потерь)."""
    base, cols = None, {}
    for s, d in frames.items():
        d = d[d["y"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
        assert not d.duplicated(["date", "ticker"]).any(), f"дубли ключей зерно {s}"
        assert np.isfinite(d["F"]).all() and (d["F"] > 0).all()
        if base is None:
            base = d[["date", "ticker", "y"]].copy()
        else:
            assert len(d) == len(base) and (d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all(), f"ключи зерна {s}"
            assert np.allclose(d["y"].values, base["y"].values, rtol=1e-9, atol=0)
        cols[s] = qlike(d["y"].values, d["F"].values)
    for s, v in cols.items():
        base[f"l{s}"] = v
    base["a"] = np.mean([cols[s] for s in cols], axis=0)
    base["year"] = base["date"].dt.year
    return base


def m17_of(L: pd.DataFrame, col: str = "a", years=range(2017, 2026)) -> float:
    sub = L[L["year"].isin(list(years))]
    q = sub.groupby("ticker")[col].mean()
    assert len(q) == 17, len(q)
    return float(q.mean())


def d1_of(L: pd.DataFrame, col: str = "a", years=range(2017, 2026)) -> float:
    sub = L[L["year"].isin(list(years))]
    return float(sub.groupby("year")[col].mean().mean())


def strict_L(L: pd.DataFrame) -> pd.DataFrame:
    """t+ = дата строки той же бумаги через H позиций (по всем строкам кадра до 2025, y>0 и нет) <= 31.12.2025.
    Позиция считается по строкам ряда (после отбора y > 0); у последних H строк бумаги t+ позже конца ряда -> исключены."""
    f = L.sort_values(["ticker", "date"])
    tp = f.groupby("ticker")["date"].shift(-H)
    keep = f[tp.notna() & (tp <= LAST)]
    return keep.sort_values(["date", "ticker"]).reset_index(drop=True)


def nowk(L: pd.DataFrame) -> pd.DataFrame:
    return L[L["date"].dt.dayofweek < 5].reset_index(drop=True)


def wide(L: pd.DataFrame, col: str = "a"):
    """A[дата, бумага] потеря (0 где нет строки), P — маска, dates."""
    dates = np.sort(L["date"].unique())
    tick = np.sort(L["ticker"].unique())
    r = np.searchsorted(dates, L["date"].to_numpy())
    c = np.searchsorted(tick, L["ticker"].to_numpy())
    A = np.zeros((len(dates), len(tick)))
    P = np.zeros_like(A)
    A[r, c] = L[col].to_numpy(float)
    P[r, c] = 1.0
    return A, P, dates, tick


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
