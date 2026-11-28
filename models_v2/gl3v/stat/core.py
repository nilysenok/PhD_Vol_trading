"""Статистика главы 3 (Ж-314, толкование (45)): ряд D_t по М17 и основной тест DM (Ньюи–Уэст, Бартлетт, HLN, одностороннее H1).

D_t = Σ_i (потеря_b − потеря_a)/(17·n_i): положительное значение — модель a лучше базы b; Σ_t D_t = М17(b) − М17(a) (`common.m17`).
Только сохранённые ряды (кадры date, ticker, rv, f); строки позже 2025 отбрасываются при входе (данные ≥ 2026 не читаются).
Определение М17 — одно, из `common.m17`; здесь оно не дублируется. Карточка: `docs/otchety/gl3v/STAT/STAT_CARD.md`.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..common import m17
from ..common.m17_table import WINDOWS, _pair_L
from ..kal import evalu

LAST_YEAR = 2025  # строки позже отбрасываются при входе
FIRST_YEAR = 2017  # 2016 — прогрев, в метрики не входит


def clip_frames(frames: list) -> list:
    """Кадры без строк вне 2017–2025 (по дате прогноза)."""
    out = []
    for f in frames:
        d = f.copy()
        d["date"] = pd.to_datetime(d["date"])
        out.append(d[d["date"].dt.year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True))
    return out


def pair_losses(series_a: list, series_b: list, h: int, window: str = "dev") -> pd.DataFrame:
    """Таблица потерь пары на общих ключах окна: a — новая модель, b — база (зёрна усредняются в потерях). Ключи (date, ticker, year, a, b, rv)."""
    L = _pair_L(clip_frames(series_a), clip_frames(series_b))
    Lw = evalu.window(L, h, window)
    return Lw[Lw["year"].isin(WINDOWS[window])].reset_index(drop=True)


def require_years(L: pd.DataFrame, window: str) -> None:
    """Окно покрыто целиком: ряд, у которого на full есть только dev-годы, не выдаётся за full (иначе M17Refusal с перечнем годов)."""
    miss = [y for y in WINDOWS[window] if y not in set(L["year"].unique())]
    if miss:
        raise m17.M17Refusal(f"нет строк за годы {miss} окна {window}")


def d_series(L: pd.DataFrame) -> pd.Series:
    """D_t по датам окна (индекс — дата по возрастанию); бумаг ровно 17, иначе M17Refusal."""
    if L["ticker"].nunique() != m17.N_TICKERS:
        raise m17.M17Refusal(f"бумаг {L['ticker'].nunique()} из {m17.N_TICKERS}: D_t не считается")
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = (L["b"].to_numpy(float) - L["a"].to_numpy(float)) / (m17.N_TICKERS * n)
    return pd.Series(z, index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()


def sum_check(L: pd.DataFrame) -> float:
    """Σ_t D_t − (М17(b) − М17(a)) по `common.m17`; должно быть ≤ 1e-12."""
    D = d_series(L)
    q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
    return math.fsum(D.to_numpy()) - float(q["b"] - q["a"])


def lag_of(T: int, h: int) -> int:
    """Лаг Ньюи–Уэста (45): h − 1 + ⌈4·(T/100)^{2/9}⌉."""
    return h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0))


def nw_lrv(x: np.ndarray, lag: int) -> float:
    """Долгосрочная дисперсия, ядро Бартлетта, γk = (1/T)Σ(x_t − x̄)(x_{t−k} − x̄) (неотрицательна)."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    xc = x - x.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    return v


def hln_factor(T: int, h: int) -> float:
    """Поправка Харви–Лейборна–Ньюболда √((T + 1 − 2h + h(h − 1)/T)/T)."""
    arg = (T + 1 - 2 * h + h * (h - 1) / T) / T
    if arg <= 0:
        raise ValueError(f"HLN: T = {T} слишком мало для h = {h}")
    return math.sqrt(arg)


def dm_from_d(D: np.ndarray, h: int) -> dict:
    """DM по ряду D_t: лаг (45), HLN, одностороннее H1 «новая лучше», p по Стьюденту с T − 1 степенью свободы."""
    D = np.asarray(D, dtype=float)
    T = len(D)
    lag = lag_of(T, h)
    mean = float(D.mean())
    lrv = nw_lrv(D, lag)
    if not lrv > 0.0:
        return {"T": T, "lag": lag, "mean_d": mean, "lrv": lrv, "dm": float("nan"), "dm_hln": float("nan"), "p1": 1.0, "degenerate": True}
    dm = mean / math.sqrt(lrv / T)
    dm_hln = dm * hln_factor(T, h)
    return {"T": T, "lag": lag, "mean_d": mean, "lrv": lrv, "dm": dm, "dm_hln": dm_hln, "p1": float(sps.t.sf(dm_hln, T - 1)), "degenerate": False}


def dm_m17(series_a: list, series_b: list, h: int, window: str = "dev", L: pd.DataFrame | None = None) -> dict:
    """Основной тест (45): DM на D_t пары a против b. Добавляет М17 обеих, разность в % и число бумаг. `L` — готовая таблица потерь пары."""
    L = pair_losses(series_a, series_b, h, window) if L is None else L
    D = d_series(L)
    q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
    out = dm_from_d(D.to_numpy(), h)
    return out | {"m17_a": float(q["a"]), "m17_b": float(q["b"]), "rel_pct": 100.0 * (1.0 - float(q["a"]) / float(q["b"])),
                  "n_rows": len(L), "n_tickers": int(L["ticker"].nunique())}
