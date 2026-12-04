"""Контроль (е) карточек H1-1…H1-3: циклический сдвиг признаков внутри бумаги на `lag` строк; один лаг на все столбцы группы.

Привязка ко времени разрушена, распределение и автокорреляция внутри бумаги сохранены. 20 реализаций: лаг 252 и 19 случайных
(seed объявлен до счёта: LAG_SEED). Лаг 0 (и кратный числу строк бумаги) — отказ: сдвиг, не меняющий ряд, контролем не является.
Реализуется индексами (i − lag) mod n внутри бумаги, строки панели отсортированы (ticker, date); перенос через границу бумаги исключён.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_SEED, N_REAL, LAG_LO, LAG_HI = 20261204, 20, 22, 1500


def lags() -> list:
    """[252] + 19 различных случайных лагов из [22, 1500] (не 252)."""
    rg = np.random.default_rng(LAG_SEED)
    out = [252]
    while len(out) < N_REAL:
        x = int(rg.integers(LAG_LO, LAG_HI + 1))
        if x not in out:
            out.append(x)
    return out


def _groups(pr: pd.DataFrame) -> list:
    if not pr.groupby("ticker")["date"].apply(lambda s: s.is_monotonic_increasing and s.is_unique).all():
        raise ValueError("строки бумаги не упорядочены по дате")
    return [np.sort(ix) for ix in pr.groupby("ticker").indices.values()]


def cyclic_shift(pr: pd.DataFrame, Z: np.ndarray, lag: int) -> np.ndarray:
    """Z[i] ← Z[(i − lag) mod n] внутри каждой бумаги; отказ при lag ≡ 0 (mod n)."""
    out = np.empty_like(Z)
    for ix in _groups(pr):
        n = len(ix)
        if lag % n == 0:
            raise ValueError(f"лаг {lag} кратен числу строк бумаги {n}: сдвиг ничего не меняет")
        out[ix] = Z[ix[(np.arange(n) - lag) % n]]
    return out


def problems(pr: pd.DataFrame, Z: np.ndarray, S: np.ndarray, lag: int) -> list:
    """Проверка результата сдвига: ряд изменился; набор значений каждой бумаги прежний; строка i = исходная (i − lag) mod n."""
    bad = []
    if np.array_equal(Z, S, equal_nan=True):
        bad.append("сдвиг не изменил ряд (лаг 0?)")
    for ix in _groups(pr):
        a, b = Z[ix], S[ix]
        if not np.array_equal(np.sort(a, axis=0), np.sort(b, axis=0), equal_nan=True):
            bad.append("набор значений бумаги изменился (перенос через границу бумаги?)")
            break
        if not np.array_equal(b, a[(np.arange(len(ix)) - lag) % len(ix)], equal_nan=True):
            bad.append("строка не равна исходной со сдвигом lag")
            break
    return bad
