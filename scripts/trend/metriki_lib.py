"""Метрики S3/S4 из сохранённых позиций диссертации (Л2). Только чтение.

Данные с 02.03.2026 не читаются: фильтр date <= CUT применяется при чтении parquet.
Каждая функция показателя названа по строке кода диссертации, откуда взято определение.
"""
from __future__ import annotations

import hashlib
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WF = ROOT / "moex_volatility/results/final/strategies/walkforward_v4"
KEY_RATE = ROOT / "moex_discovery/data/external/macro/raw/key_rate_cbr.parquet"
CUT = pd.Timestamp("2026-02-27")
START = pd.Timestamp("2022-01-01")
COMM = 0.0005
BPY = 252
STRATS = ("S3_Donchian", "S4_Supertrend")
APPS = ("A", "B", "C", "D")
PERIODS = {"2022-2025": pd.Timestamp("2025-12-31"), "2022-02.2026": CUT}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_positions(cut: pd.Timestamp = CUT) -> pd.DataFrame:
    """Дневные позиции S3/S4, START <= date <= cut (фильтр при чтении)."""
    f = [("date", "<=", cut), ("date", ">=", pd.Timestamp("2020-01-01")), ("tf", "==", "daily"),
         ("strategy", "in", list(STRATS))]
    return pd.read_parquet(WF / "daily_positions.parquet", filters=f)


def load_positions_2026(cut: pd.Timestamp = CUT) -> pd.DataFrame:
    f = [("date", "<=", cut), ("tf", "==", "daily"), ("strategy", "in", list(STRATS))]
    return pd.read_parquet(WF / "daily_positions_2026.parquet", filters=f)


def load_pre2026(cut: pd.Timestamp = CUT) -> pd.DataFrame:
    f = [("date", "<=", cut), ("tf", "==", "daily"), ("strategy", "in", list(STRATS))]
    return pd.read_parquet(WF / "daily_positions_pre2026.parquet", filters=f)


def load_key_rate(cut: pd.Timestamp = CUT) -> pd.Series:
    """Ключевая ставка, % годовых (moex_discovery; используется calc_final_comparison.py:206)."""
    k = pd.read_parquet(KEY_RATE, filters=[("date", "<=", cut)])
    k["date"] = pd.to_datetime(k["date"])
    return k.sort_values("date").set_index("date")["value"].astype(float)


def per_ticker(pos: pd.DataFrame, strat: str, app: str, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    g = pos[(pos.strategy == strat) & (pos.approach == app) & (pos.date >= START) & (pos.date <= end)]
    return {t: x.sort_values("date").set_index("date")[["position", "daily_gross_return", "test_year"]]
            for t, x in g.groupby("ticker")}


def net_returns(x: pd.DataFrame, comm: float = COMM) -> np.ndarray:
    """net = gross - |dpos|*comm, dpos с prepend 0 (calc_sharpe_v4, strategies_walkforward_v4.py:359-370)."""
    p = x["position"].to_numpy(float)
    return x["daily_gross_return"].to_numpy(float) - np.abs(np.diff(p, prepend=0.0)) * comm


def sharpe_plain(r: np.ndarray, ddof: int = 1) -> float:
    """mean/std*sqrt(252), без ставки (calc_sharpe_v4:359; calc_final_comparison.py:27 calc_metrics)."""
    s = np.std(r, ddof=ddof)
    return float(np.mean(r) / s * sqrt(BPY)) if s > 1e-12 else 0.0


def calendar_factor(idx: pd.DatetimeIndex, kr: pd.Series) -> np.ndarray:
    """ставка/365 * календарные дни (chapter4_master.py:381-382; unified_sharpe.py:158-162)."""
    rf = kr.reindex(idx, method="ffill").to_numpy(float) / 100.0 / 365.0
    cd = np.r_[1, np.diff(idx.values).astype("timedelta64[D]").astype(int)]
    return rf * cd


def sharpe_excess_ch4(net: np.ndarray, pos: np.ndarray, cal: np.ndarray) -> float:
    """chapter4_master.calc_excess_sharpe (стр. 81-95): ФДР на свободный капитал, избыточный над ставкой."""
    tot = net + (1.0 - np.abs(pos)) * cal
    s = np.std(tot, ddof=1)
    return float(np.mean(tot - cal) * sqrt(BPY) / s) if s > 1e-12 else 0.0


def sharpe_unified(tot: np.ndarray, rf: np.ndarray) -> float:
    """unified_sharpe.unified_sharpe (стр. 39-52): (CAGR - CAGR ставки) / (std*sqrt(252)), n/252 лет."""
    n = len(tot)
    ny = n / BPY
    ar = (np.prod(1 + tot)) ** (1 / ny) - 1
    ar_rf = (np.prod(1 + rf)) ** (1 / ny) - 1
    v = np.std(tot, ddof=1) * sqrt(BPY)
    return float((ar - ar_rf) / v) if v > 1e-8 else float("nan")


def max_dd_cumsum(r: np.ndarray) -> float:
    """compute_max_dd / calc_metrics_v4: просадка суммы дневных доходностей (стр. 416, 392-395), доля."""
    c = np.cumsum(r)
    return float((c - np.maximum.accumulate(c)).min())


def max_dd_cumprod(r: np.ndarray) -> float:
    """calc_final_comparison.calc_metrics (стр. 27-43): просадка (1+r).cumprod(), доля."""
    c = np.cumprod(1 + r)
    return float(((c - np.maximum.accumulate(c)) / np.maximum.accumulate(c)).min())


def trades(pos: np.ndarray, net: np.ndarray, flip_new: bool = False) -> list[float]:
    """Сделки как отрезки ненулевой позиции; доходность сделки = сумма net внутри отрезка.

    flip_new=False: смена знака без нуля остаётся той же сделкой (calc_excess_sharpe:97-104, calc_metrics_v4:397-405).
    flip_new=True: смена знака — новая сделка.
    """
    out, cur, side = [], None, 0.0
    for i, p in enumerate(pos):
        s = float(np.sign(p))
        if cur is not None and (s == 0 or (flip_new and s != side)):
            out.append(cur)
            cur = None
        if s != 0 and cur is None:
            cur, side = 0.0, s
        if cur is not None:
            cur += net[i]
    if cur is not None:
        out.append(cur)
    return out


def ew_frame(series: dict[str, pd.DataFrame], comm: float = COMM) -> dict[str, pd.DataFrame]:
    """Дата x бумага: net, gross, |pos|; пропуск бумаги в день = 0 (calc_final_comparison.py:67-77 fillna(0))."""
    net = pd.DataFrame({t: pd.Series(net_returns(x, comm), index=x.index) for t, x in series.items()}).fillna(0.0)
    gross = pd.DataFrame({t: x["daily_gross_return"] for t, x in series.items()}).fillna(0.0)
    expo = pd.DataFrame({t: x["position"].abs() for t, x in series.items()}).reindex(net.index).fillna(0.0)
    pos = pd.DataFrame({t: x["position"] for t, x in series.items()}).reindex(net.index).fillna(0.0)
    return {"net": net, "gross": gross, "expo": expo, "pos": pos}
