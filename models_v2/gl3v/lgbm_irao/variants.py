"""Варианты исключения строк обучения шага: имя → (индексы выкинутых строк, индексы с нулевым весом). Все наборы — из `fit` шага (PIT уже соблюдён делением); версии не меняются.

Имена: A — все строки (действующая F3 / MON); B — 23 задетые пары IRAO (F3x / MONx); C — только строка с целью на дефектном дне (1); D — только 22 строки с дефектным днём в окне признаков;
E — те же 23 с нулевым весом (строка остаётся: бины и счёт строк те же); Q — 23 пары и ещё IRAO-строки с дефектным rv_q (окно 63 сессии, вне правила); I — все строки IRAO до 30.06.2015;
J — 23 строки с наибольшей целью вне дефекта; K — 23 подряд идущие строки SBER с 20.01.2015; R<k> — 23 случайные строки (генератор 10000 + k) из строк fit с t⁺ ≤ 31.12.2015 вне дефекта;
S<k> — одна случайная строка из того же пула; T<k> — 23 случайные строки из всех строк fit вне дефекта.
Префикс `M:` перед именем — ограничение монотонности (MON); сам набор строк тот же.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEF_TARGET = pd.Timestamp("2014-11-19")  # дата t пары с целью на дефектном дне (цель — 20.01.2015)
POOL_TP = pd.Timestamp("2015-12-31")


def _pool(pr, fit, excl) -> np.ndarray:
    return fit[~excl[fit] & (pr["tp"].to_numpy()[fit] <= POOL_TP)]


def rows_of(name: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols, excl: np.ndarray, fit: np.ndarray) -> tuple:
    """(drop, w0): индексы выкинутых и индексы с нулевым весом; drop = None, w0 = None — без вмешательства."""
    ex, ir = np.where(excl)[0], (pr["ticker"] == "IRAO").to_numpy()
    infit = np.isin(np.arange(len(pr)), fit)
    if name == "A":
        return None, None
    if name == "B":
        return ex, None
    if name == "C":
        return ex[(pr.loc[ex, "date"] == DEF_TARGET).to_numpy()], None
    if name == "D":
        return ex[(pr.loc[ex, "date"] != DEF_TARGET).to_numpy()], None
    if name == "E":
        return None, ex
    if name == "Q":
        q = np.where(ir & (X[:, list(cols).index("rv_q")] > 0.05) & ~excl & infit)[0]
        return np.concatenate([ex, q]), None
    if name == "I":
        return np.where(ir & (pr["date"] <= "2015-06-30").to_numpy() & infit)[0], None
    if name == "J":
        c = fit[~excl[fit]]
        return c[np.argsort(-y[c], kind="stable")[:23]], None
    if name == "K":
        return np.where((pr["ticker"] == "SBER").to_numpy() & (pr["date"] >= "2015-01-20").to_numpy())[0][:23], None
    if name[0] in "RST" and name[1:].isdigit():
        rng = np.random.default_rng(10000 + int(name[1:]))
        pool = fit[~excl[fit]] if name[0] == "T" else _pool(pr, fit, excl)
        return rng.choice(pool, 1 if name[0] == "S" else 23, replace=False), None
    raise ValueError(f"неизвестный вариант {name}")
