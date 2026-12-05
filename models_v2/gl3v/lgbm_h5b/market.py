"""Входы уровня рынка из панели 17 бумаг (карточки H5-18, H5-19; PORYADOK.md разд. 3). Только `rv_pit` панели, PIT: значение на день d — строки панели ≤ d.

l1 = ln rv_pit; l5, l22 = ln скользящего среднего за 5 и 22 сессии своей бумаги по день d включительно. M — среднее l по бумагам даты (бумаг ≥ 12, иначе пусто), D = l − M.
DISP — std (ddof 0) l5 по бумагам даты; SHARE — доля бумаг с mean22 > mean252 (mean252 — не менее 126 наблюдений). Пусто остаётся пустым (подстановок нет).
Контроли: «сдвиг» — ряды даты (`spec.SHIFTED`) сдвинуты циклически на 252 даты панели, D пересчитаны от сдвинутых; «константа» — добавленные входы равны 0.
Швы для тестов-мутантов: `_align` (выравнивание ряда даты; мутант берёт значение дня d+1) и `_long_mean` (среднее за 252 сессии; мутант — окно до d+1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import spec


def _align(s: pd.DataFrame) -> pd.DataFrame:
    """Ряд даты, строка — день d: значение дня d (мутант в тесте — день d+1)."""
    return s


def _long_mean(g) -> pd.Series:
    """Среднее rv_pit за 252 сессии своей бумаги по день d включительно (не менее 126 наблюдений); g — groupby бумаги; мутант — окно, оканчивающееся днём d+1."""
    return g["rv_pit"].transform(lambda s: s.rolling(spec.WIN_LONG, min_periods=spec.MIN_LONG).mean())


def _cs(W: pd.DataFrame, fn: str) -> pd.Series:
    """Среднее / std по бумагам даты; значения только там, где бумаг со значением ≥ MIN_TICKERS."""
    ok = W.notna().sum(axis=1) >= spec.MIN_TICKERS
    s = W.mean(axis=1) if fn == "mean" else W.std(axis=1, ddof=0)
    return s.where(ok)


def level_frame(P: pd.DataFrame) -> tuple:
    """(строки бумаг: date, ticker, l1, l5, l22; ряды даты: M1, M5, M22, DISP, SHARE). P — панель с date, ticker, rv_pit (все даты ≤ границы dev)."""
    Q = P[["date", "ticker", "rv_pit"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    r = Q["rv_pit"].to_numpy(float)
    if not (np.isfinite(r).all() and (r > 0).all()):
        raise ValueError("rv_pit: пропуски или значения ≤ 0 — ln не определён")
    g = Q.groupby("ticker", sort=False)
    Q["m5"] = g["rv_pit"].transform(lambda s: s.rolling(spec.WIN_SHORT, min_periods=spec.WIN_SHORT).mean())
    Q["m22"] = g["rv_pit"].transform(lambda s: s.rolling(spec.WIN_MID, min_periods=spec.WIN_MID).mean())
    Q["m252"] = _long_mean(g)
    Q["l1"], Q["l5"], Q["l22"] = np.log(Q["rv_pit"]), np.log(Q["m5"]), np.log(Q["m22"])
    Q["above"] = np.where(Q["m252"].notna() & Q["m22"].notna(), (Q["m22"] > Q["m252"]).astype(float), np.nan)
    W = {c: Q.pivot(index="date", columns="ticker", values=c) for c in ("l1", "l5", "l22", "above")}
    S = pd.DataFrame({"M1": _cs(W["l1"], "mean"), "M5": _cs(W["l5"], "mean"), "M22": _cs(W["l22"], "mean"), "DISP": _cs(W["l5"], "std"), "SHARE": _cs(W["above"], "mean")})
    return Q[["date", "ticker", "l1", "l5", "l22"]], _align(S).sort_index()


def shifted(S: pd.DataFrame, cols: tuple, k: int = spec.SHIFT) -> pd.DataFrame:
    """Контроль «сдвиг»: значение строки даты с номером i — значение даты с номером (i − k) mod N (цикл по датам панели); остальные ряды без изменений."""
    out = S.copy()
    for c in cols:
        out[c] = np.roll(S[c].to_numpy(float), k)
    return out


def inputs(P: pd.DataFrame, config: spec.Config) -> pd.DataFrame:
    """Таблица date, ticker + добавленные входы конфигурации (порядок `config.extra`); пустое остаётся NaN. Для B0 — только ключи."""
    if not config.extra:
        return P[["date", "ticker"]].drop_duplicates().reset_index(drop=True)
    L, S = level_frame(P)
    if config.control == "S":
        S = shifted(S, spec.SHIFTED[config.stage])
    M = L.merge(S, left_on="date", right_index=True, how="left", validate="many_to_one")
    for a, b, c in (("D1", "l1", "M1"), ("D5", "l5", "M5"), ("D22", "l22", "M22")):
        M[a] = M[b] - M[c]
    out = M[["date", "ticker"] + list(config.extra)].copy()
    if config.control == "C":
        out[list(config.extra)] = 0.0
    return out.reset_index(drop=True)


def assemble(pr: pd.DataFrame, X15: np.ndarray, inp: pd.DataFrame, extra: tuple) -> np.ndarray:
    """Матрица: 15 входов GF175 + добавленные столбцы (по ключу date, ticker); пустые остаются NaN; без добавленных столбцов — X15 (вложение)."""
    if not extra:
        return X15
    m = pr[["date", "ticker"]].merge(inp, on=["date", "ticker"], how="left", validate="many_to_one")
    if len(m) != len(pr) or not ((m["date"].to_numpy() == pr["date"].to_numpy()).all() and (m["ticker"].to_numpy() == pr["ticker"].to_numpy()).all()):
        raise ValueError("слияние входов рынка изменило порядок или число строк")
    return np.column_stack([X15, m[list(extra)].to_numpy(float)])
