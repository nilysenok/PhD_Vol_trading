"""RMSE и MAE таблицы 3.8 и выравнивание на общих ключах (MET_SPEC.md). Чистые функции: массивы на входе, числа на выходе."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq
from . import spec


class KeyMismatch(Exception):
    """Ряды на разных ключах или с разным фактом RV."""


def align(models: dict) -> tuple:
    """{модель: [кадры по зёрнам]} -> (ключи DataFrame date/ticker/rv/year, {модель: массив F формы (n, зёрен)}). Общие ключи — пересечение;
    строки с rv ≤ 0 и неконечным или неположительным прогнозом — отказ; факт RV на общих ключах сверяется строго (rtol 1e-9)."""
    base, F, com = None, {}, None
    idx = {}
    for name, frames in models.items():
        cols = []
        for k, d in enumerate(frames):
            d = d[d["rv"] > 0].copy()
            if d.duplicated(["date", "ticker"]).any():
                raise KeyMismatch(f"{name}: дубли ключей")
            if not (np.isfinite(d["f"]).all() and (d["f"] > 0).all()):
                raise KeyMismatch(f"{name}: прогноз не конечен или ≤ 0")
            cols.append(d.set_index(["date", "ticker"]).sort_index())
        if any(len(c) != len(cols[0]) or not c.index.equals(cols[0].index) for c in cols):
            raise KeyMismatch(f"{name}: зёрна на разных ключах")
        idx[name] = cols
        com = cols[0].index if com is None else com.intersection(cols[0].index)
    for name, cols in idx.items():
        sub = [c.loc[com] for c in cols]
        if base is None:
            base = sub[0][["rv"]].copy()
        elif not np.allclose(base["rv"].to_numpy(), sub[0]["rv"].to_numpy(), rtol=1e-9, atol=0):
            raise KeyMismatch(f"{name}: факт RV на общих ключах расходится")
        F[name] = np.column_stack([c["f"].to_numpy(float) for c in sub])
    keys = base.reset_index()
    keys["year"] = keys["date"].dt.year
    return keys, F


def rmse(rv, F, scale: float = spec.SCALE) -> float:
    """√ среднего по строкам и зёрнам квадрата ошибки (RV − F) на уровнях RV, ×scale (пул строк; зёрна усредняются в потерях)."""
    e = np.asarray(rv, float)[:, None] - np.asarray(F, float)
    return float(np.sqrt(np.mean(e ** 2)) * scale)


def mae(rv, F, scale: float = spec.SCALE) -> float:
    """Среднее |RV − F| по строкам и зёрнам, ×scale."""
    e = np.asarray(rv, float)[:, None] - np.asarray(F, float)
    return float(np.mean(np.abs(e)) * scale)


def rmse_log(rv, F) -> float:
    """Диагностика (не таблица): RMSE на ln RV."""
    e = np.log(np.asarray(rv, float))[:, None] - np.log(np.asarray(F, float))
    return float(np.sqrt(np.mean(e ** 2)))


def by_ticker(keys: pd.DataFrame, rv, F, fn) -> float:
    """Среднее по бумагам значения метрики бумаги (в духе М17): fn — rmse или mae."""
    t = keys["ticker"].to_numpy()
    return float(np.mean([fn(np.asarray(rv)[t == u], np.asarray(F)[t == u]) for u in np.unique(t)]))


def qlike_rows(rv, F) -> np.ndarray:
    """Потеря QLIKE на строку, среднее по зёрнам."""
    return np.column_stack([evalq.qlike(rv, F[:, s]) for s in range(F.shape[1])]).mean(axis=1)


def m17_of(keys: pd.DataFrame, loss, years=None) -> float:
    """М17: среднее по бумагам средней потери бумаги на строках `years`; не 17 бумаг — отказ общего модуля."""
    from ..common import m17
    L = keys.assign(a=np.asarray(loss))
    return float(m17.m17(m17.per_ticker(L, ["a"], years or spec.YEARS))["a"])


def d1_of(keys: pd.DataFrame, loss, years=None) -> float:
    """D1 — исходная годовая агрегация (среднее годовых пулов QLIKE)."""
    return float(evalq.d1(keys.assign(a=np.asarray(loss)), ["a"], years or spec.YEARS)["a"])


def row_for(keys, rv, F) -> dict:
    """Все метрики модели на общем наборе: 63 значения собираются из этих строк (по 3 основных)."""
    ql = qlike_rows(rv, F)
    return {"qlike_m17": m17_of(keys, ql), "qlike_d1": d1_of(keys, ql), "rmse_e4": rmse(rv, F), "mae_e4": mae(rv, F),
            "rmse_e4_ticker": by_ticker(keys, rv, F, rmse), "mae_e4_ticker": by_ticker(keys, rv, F, mae), "rmse_ln_diag": rmse_log(rv, F), "n": len(keys)}
