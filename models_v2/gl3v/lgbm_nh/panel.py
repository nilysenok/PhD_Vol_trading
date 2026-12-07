"""Панель HAR-J для опоры: чтение с охраной дат (позже 2026-02-03 — отказ до счёта), цели, дефектные пары IRAO.

Панель — `moex_volatility/data/features/features_all.parquet` (sha256 записан), читаются пять столбцов: date, ticker, rv, close, jump.
Цель горизонта h — RV h-й следующей строки бумаги (`rv.shift(-h)`), дата цели — `date.shift(-h)`; счёт в строках бумаги.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PANEL_PATH = ROOT / "moex_volatility/data/features/features_all.parquet"
PANEL_SHA = "e8ce91413d0a808dcd1465dca69aa678906d2b946d334bb107b6c742aa8f8262"
LIMIT = pd.Timestamp("2026-02-03")  # последняя разрешённая дата; с 02.03.2026 — отложенная выборка
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
HORIZONS = (1, 5, 22)
LN5 = float(np.log(5.0))  # дефектный день: |ln(close_t / close_(t−1))| > ln 5 между соседними строками бумаги


class HeldOutError(Exception):
    """Дата прогноза или дата цели позже 2026-02-03: отложенная выборка не читается."""


def assert_limit(dates, what: str, limit: pd.Timestamp = LIMIT) -> None:
    """Все даты (NaT пропускаются) не позже `limit`; иначе HeldOutError."""
    s = pd.to_datetime(pd.Series(dates)).dropna()
    if len(s) and s.max() > limit:
        raise HeldOutError(f"{what}: дата {s.max().date()} позже {limit.date()} — отложенная выборка не читается")


def sha_file(path) -> str:
    hh = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            hh.update(blk)
    return hh.hexdigest()


def add_targets(p: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Цели y{h}, даты целей tp{h}: h-я следующая строка бумаги; панель отсортирована по (бумага, дата)."""
    by = p.groupby("ticker", sort=False)
    for h in horizons:
        p[f"y{h}"] = by["rv"].shift(-h)
        p[f"tp{h}"] = by["date"].shift(-h)
    return p


def prepare(raw: pd.DataFrame, limit: pd.Timestamp = LIMIT, horizons=HORIZONS) -> pd.DataFrame:
    """Сортировка, охрана дат до целей и охрана дат целей; на вход — столбцы date, ticker, rv, close, jump."""
    p = raw[["date", "ticker", "rv", "close", "jump"]].copy()
    p["date"] = pd.to_datetime(p["date"])
    assert_limit(p["date"], "панель", limit)
    p = p.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    p = add_targets(p, horizons)
    for h in horizons:
        assert_limit(p[f"tp{h}"], f"дата цели h{h}", limit)
    return p


def read_panel(path: Path = PANEL_PATH, limit: pd.Timestamp = LIMIT, check_sha: bool = True) -> pd.DataFrame:
    """Панель 17 бумаг до `limit` включительно; строки позже `limit` в память не попадают (фильтр при чтении) и проверяются повторно."""
    if check_sha and sha_file(path) != PANEL_SHA:
        raise SystemExit("отказ: sha256 панели не совпал с записанным")
    raw = pd.read_parquet(path, columns=["date", "ticker", "rv", "close", "jump"], filters=[("date", "<=", limit.date())])
    return prepare(raw[raw["ticker"].isin(TICKERS)], limit)


def defect_flags(p: pd.DataFrame, h: int, win_rows: int) -> np.ndarray:
    """Дефектные пары (по строкам панели): окно из `win_rows` строк, оканчивающееся днём t, содержит дефектный день, либо цель (строка t + h) — дефектный день."""
    flag = np.zeros(len(p), bool)
    close = p["close"].to_numpy(dtype=float)
    for ix in p.groupby("ticker", sort=False).indices.values():
        c = close[ix]
        with np.errstate(all="ignore"):
            r = np.abs(np.log(c[1:] / c[:-1]))
        for j in np.flatnonzero(r > LN5) + 1:
            flag[ix[j:j + win_rows]] = True
            if j - h >= 0:
                flag[ix[j - h]] = True
    return flag
