"""М17 и ряд d_t для теста Дибольда — Мариано по панели гибрида (Z01).

Определение одно (Д7): М17 = среднее по 17 бумагам среднего QLIKE бумаги; QLIKE = r − ln r − 1, r = rv / f, строки rv ≤ 0 исключаются.
Чтение А — год ДАТЫ прогноза в [2017, 2025]; чтение Б — к нему цель `tp` ≤ 31.12.2025 (записка HAR-J).
Ряд d_t — рецепт записки XGBoost: общие строки двух рядов, вес строки 1 / (17·n бумаги), сумма по бумагам даты; сумма ряда = М17(b) − М17(a).
DM с Ньюи — Уэстом и HLN — не дублируется: `models_v2.gl3v.stat.core` (`d_series`, `dm_from_d`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.m17 import M17Refusal, N_TICKERS
from ..stat import core

GOD_A = (2017, 2025)
KONEC_B = pd.Timestamp("2025-12-31")


def qlike(f, rv):
    """QLIKE = r − ln r − 1, r = rv / f; f ≤ 0 или нечисловой f при rv > 0 — ошибка, а не молчаливая подмена."""
    f = np.asarray(f, dtype=float)
    rv = np.asarray(rv, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = rv / f
        return r - np.log(r) - 1.0


def _god(panel: pd.DataFrame) -> pd.Series:
    """Год даты прогноза (не даты цели)."""
    return panel["date"].dt.year


def _rv_ok(panel: pd.DataFrame) -> pd.Series:
    """Строка пригодна к QLIKE: rv конечен и > 0."""
    rv = panel["rv"]
    return rv.notna() & np.isfinite(rv) & (rv > 0)


def _po_bumagam(loss: pd.Series, ticker: pd.Series) -> pd.Series:
    """Среднее потерь внутри бумаги (не по строкам панели)."""
    return loss.groupby(ticker).mean()


def okno(panel: pd.DataFrame, god=GOD_A, chtenie: str = "A") -> pd.Series:
    """Маска строк чтения А (или Б) окна годов `god` по дате прогноза; rv > 0."""
    if chtenie not in ("A", "B"):
        raise ValueError(f"чтение {chtenie!r}: нужно 'A' или 'B'")
    m = _god(panel).between(god[0], god[1]) & _rv_ok(panel)
    return m & (panel["tp"] <= KONEC_B) if chtenie == "B" else m


def poteri(panel: pd.DataFrame, col) -> pd.Series:
    """Потеря строки: QLIKE от f столбца `col`; список столбцов — среднее потерь (зёрна LightGBM h5). NaN — строки без прогноза или rv ≤ 0."""
    cols = [col] if isinstance(col, str) else list(col)
    ok = _rv_ok(panel)
    L = pd.concat([pd.Series(qlike(panel[c], panel["rv"]), index=panel.index) for c in cols], axis=1)
    bad = ok & panel[cols].notna().all(axis=1) & ((panel[cols] <= 0).any(axis=1))
    if bad.any():
        raise ValueError(f"f ≤ 0 в {int(bad.sum())} строках: QLIKE не определён")
    return L.mean(axis=1).where(ok)


def m17(panel: pd.DataFrame, col, god=GOD_A, chtenie: str = "A") -> float:
    """М17 ряда `col` по строкам окна, где прогноз есть; бумаг должно быть ровно 17."""
    L = poteri(panel, col)
    m = okno(panel, god, chtenie) & L.notna()
    q = _po_bumagam(L[m], panel.loc[m, "ticker"])
    if len(q) != N_TICKERS:
        raise M17Refusal(f"бумаг {len(q)} из {N_TICKERS}: М17 не считается")
    return float(q.mean())


def _obshchie(panel: pd.DataFrame, a, b, god, chtenie) -> pd.DataFrame:
    """Таблица (date, ticker, a, b) общих строк окна: потери рядов a и b."""
    La, Lb = poteri(panel, a), poteri(panel, b)
    m = okno(panel, god, chtenie) & La.notna() & Lb.notna()
    t = panel.loc[m, ["date", "ticker"]].copy()
    t["a"], t["b"] = La[m].to_numpy(), Lb[m].to_numpy()
    return t.reset_index(drop=True)


def d_t(panel: pd.DataFrame, a, b, god=GOD_A, chtenie: str = "A") -> pd.Series:
    """Ряд d_t по датам: плюс — ряд a лучше базы b; сумма = М17(b) − М17(a) на общих строках (`core.d_series`)."""
    return core.d_series(_obshchie(panel, a, b, god, chtenie))


def dm(panel: pd.DataFrame, a, b, h: int, god=GOD_A, chtenie: str = "A") -> dict:
    """DM (Ньюи — Уэст, HLN, одностороннее «a лучше») по ряду d_t — готовый `core.dm_from_d`."""
    return core.dm_from_d(d_t(panel, a, b, god, chtenie).to_numpy(), h)
