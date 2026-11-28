"""Р5-C6H5: контроли RB и AG — плацебо со сдвигом (RBp, AGp) и перестановка блоков (к2), карточка C6_CARD_h5.md разд. 3 и 5.

Работают на объектах по строкам бумаги (порядок по дате внутри бумаги проверяется). Без `np.roll`: сдвиг — `groupby.shift` (первые k строк бумаги — NaN, без переноса);
перестановка — полные блоки по BLOCK строк бумаги, неполный хвост остаётся; все столбцы переставляются одним порядком (связь между признаками сохраняется). Без регистрации и счёта (83).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHIFT, BLOCK = 252, 22


def _check_order(tick: pd.Series, date: pd.Series) -> None:
    d = date.groupby(tick.to_numpy(), sort=False)
    if not all(g.is_monotonic_increasing and g.is_unique for _, g in d):
        raise ValueError("строки бумаги не упорядочены по дате")


def shift_by_ticker(obj, tick: pd.Series, date: pd.Series, k: int = SHIFT):
    """Сдвиг на k строк бумаги вперёд (значение даты d берётся с d − k), без переноса: первые k — NaN. obj — Series/DataFrame с тем же индексом, что tick."""
    _check_order(tick, date)
    return obj.groupby(tick.to_numpy(), sort=False).shift(k)


def perm_blocks_by_ticker(obj, tick: pd.Series, date: pd.Series, seed: int, block: int = BLOCK):
    """Контроль к2: полные блоки по `block` строк бумаги переставлены случайно (seed, номер бумаги), хвост остаётся; значения те же, привязка ко времени разрушена."""
    _check_order(tick, date)
    arr = obj.to_numpy(float).copy()
    pos = {t: np.flatnonzero(tick.to_numpy() == t) for t in pd.unique(tick)}
    for j, (t, ix) in enumerate(sorted(pos.items(), key=lambda kv: str(kv[0]))):
        nb = len(ix) // block
        if nb < 2:
            continue
        order = np.random.default_rng([seed, j]).permutation(nb)
        head = ix[: nb * block].reshape(nb, block)
        arr[head.reshape(-1)] = arr[head[order].reshape(-1)]
    return pd.DataFrame(arr, index=obj.index, columns=obj.columns) if isinstance(obj, pd.DataFrame) else pd.Series(arr, index=obj.index)
