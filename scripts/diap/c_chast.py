"""Ц17г: частичный выход `chast_vyhod` у S6 (C_KONTRAKT_DOP5.md, раздел 5; шаг 3а порядка `c_posle`).

Отрезок [s, L] — подряд идущие бары ненулевой итоговой позиции; цена входа open[s], A = atr[s] (дневной ATR дня входа — столбец
`atr` баров, считается по дням строго раньше). Длинная: первый бар t отрезка с close[t] ≥ open[s] + cel_atr·A (короткая зеркально,
равенство срабатывает); если t < L — poz[t+1…L] × (1 − dolya): доля закрыта по открытию бара t+1, остаток — по прежним выходам.
Один раз на отрезок; t = L — ничего. Коды причин, число сделок, `vhody` не меняются (kod здесь не принимается и не возвращается).

chast(b, poz, cel_atr, dolya) -> poz — по одной бумаге, копия; primenit(rynok, poz, chast_vyhod) -> {бумага: poz}.
"""
from __future__ import annotations

import importlib

import numpy as np


def _otrezki(poz):
    return importlib.import_module("c_posle").otrezki(poz)


def chast(b, poz, cel_atr: float, dolya: float):
    """Частичный выход одной бумаги: `b` — бары (open, close, atr), `poz` — итоговая позиция по барам."""
    poz = np.array(poz, dtype=np.float64)
    o, c, atr = (b[k].to_numpy(np.float64) for k in ("open", "close", "atr"))
    for s, L in zip(*_otrezki(poz)):
        storona = np.sign(poz[s])
        uroven = o[s] + storona * cel_atr * atr[s]   # atr[s] = NaN → сравнение ложно, цели нет
        srab = np.flatnonzero(storona * (c[s:L + 1] - uroven) >= 0.0)
        if len(srab) and s + srab[0] < L:
            poz[s + srab[0] + 1:L + 1] *= 1.0 - dolya
    return poz


def primenit(rynok: dict, poz: dict, chast_vyhod: dict):
    """Шаг 3а: `chast_vyhod` = {"cel_atr", "dolya"} ко всем бумагам → новые позиции (исходные не меняются)."""
    return {t: chast(rynok["bary"][t], poz[t], chast_vyhod["cel_atr"], chast_vyhod["dolya"]) for t in rynok["bumagi"]}


if __name__ == "__main__":
    import pandas as pd
    b = pd.DataFrame({"open": [100.0, 100, 101, 100], "close": [100.0, 101, 102, 100], "atr": 2.0})
    p = chast(b, np.array([1.0, 1, 1, 0]), 0.5, 0.4)   # цель 101: закрытие бара 1 → доля с бара 2
    assert list(p) == [1.0, 1.0, 0.6, 0.0], p
    print("ok")
