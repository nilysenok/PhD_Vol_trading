"""Ц2б: отбор — допуск бумаги по окну, выбор параметров по окну, номер периода.

Контракт `docs/plany/diap/C_KONTRAKT.md`: 2.4 стык 20, раздел 3 п. 9 и 10. Всё, что решает про день D,
считается по дням `rynok["dni"]` с номером строго меньше номера D (окно не включает D).
Входы — таблицы «день × бумага» (дневной `net` бумаги); дни, которых в таблице нет, — ноль (в этот день позиции не было).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

GODOVAYA_SHKALA = 252.0  # п. 10: sharp = mean/std(ddof=1)·√252
MIN_STD = 1e-12


def _kalendar(dni_rynka) -> pd.DatetimeIndex:
    dni = pd.DatetimeIndex(dni_rynka)
    if not (dni.is_monotonic_increasing and dni.is_unique):
        raise ValueError("c_otbor: dni_rynka должны идти по возрастанию без повторов")
    return dni


def _matrica(tablica: pd.DataFrame, dni: pd.DatetimeIndex, bumagi) -> np.ndarray:
    """День × бумага → float64 на календаре `dni`; нет строки или NaN — ноль."""
    t = tablica.reindex(index=dni, columns=list(bumagi))
    return np.nan_to_num(t.to_numpy(dtype=float), nan=0.0)


def maska_dopuska(dni_bumazh: pd.DataFrame, dni_rynka, okno_dnej: int, porog: float) -> pd.DataFrame:
    """Маска дня D: сумма «бумажного» net бумаги за `okno_dnej` дней rynok строго раньше D > `porog`; окно неполное — False."""
    okno = int(okno_dnej)
    if okno < 1:
        raise ValueError("c_otbor: okno_dnej < 1")
    dni = _kalendar(dni_rynka)
    bumagi = list(dni_bumazh.columns)
    v = _matrica(dni_bumazh, dni, bumagi)
    n = len(v)
    ok = np.zeros(v.shape, dtype=bool)
    if n > okno:
        # окно, начинающееся в строке j, покрывает j … j+okno−1; день i видит окно j = i − okno
        summy = sliding_window_view(v, okno, axis=0).sum(axis=-1)
        ok[okno:] = summy[: n - okno] > porog
    return pd.DataFrame(ok, index=dni, columns=bumagi)


def nomer_perioda(dni_rynka, shag: str) -> np.ndarray:
    """Номер периода каждого дня: период начинается в первый торговый день месяца (`"mesyac"`) или года (`"god"`)."""
    dni = _kalendar(dni_rynka)
    if shag == "mesyac":
        klyuch = np.asarray(dni.year * 12 + dni.month)
    elif shag == "god":
        klyuch = np.asarray(dni.year)
    else:
        raise ValueError(f"c_otbor: shag {shag!r}")
    novyj = np.ones(len(klyuch), dtype=bool)
    novyj[1:] = klyuch[1:] != klyuch[:-1]
    return np.cumsum(novyj) - 1


def _ocenki(okna: np.ndarray, kriterij: str) -> np.ndarray:
    """Оценка кандидата по окну: `okna` — (кандидатов, дней, бумаг) → (кандидатов, бумаг)."""
    if kriterij == "summa":
        return okna.sum(axis=1)
    if kriterij != "sharp":
        raise ValueError(f"c_otbor: kriterij {kriterij!r}")
    sr = okna.mean(axis=1)
    sd = okna.std(axis=1, ddof=1)
    horoshij = sd > MIN_STD
    return np.where(horoshij, sr / np.where(horoshij, sd, 1.0) * np.sqrt(GODOVAYA_SHKALA), 0.0)


def vybor_kandidatov(dni_po_kandidatam, dni_rynka, vybor: dict) -> pd.DataFrame:
    """Номер кандидата (0…K−1; −1 — периода нет) на каждый день каждой бумаги.

    `dni_po_kandidatam` — список таблиц «день × бумага» (дневной net кандидата), порядок = номера кандидатов.
    В первый день периода D0 оценка — по `okno_dnej` дням строго раньше D0 (`"sharp"` либо `"summa"`);
    `"bumaga"` — лучший у каждой бумаги, `"vse"` — лучший по среднему оценок бумаг; равенство — меньший номер;
    окно неполное — −1 на весь период. В течение периода номер не меняется.
    """
    if len(dni_po_kandidatam) < 1:
        raise ValueError("c_otbor: нет кандидатов")
    okno = int(vybor["okno_dnej"])
    if okno < 2:
        raise ValueError("c_otbor: okno_dnej < 2")
    dni = _kalendar(dni_rynka)
    bumagi = list(dni_po_kandidatam[0].columns)
    x = np.stack([_matrica(t, dni, bumagi) for t in dni_po_kandidatam])
    pid = nomer_perioda(dni, vybor["shag"])
    itog = np.full((len(dni), len(bumagi)), -1, dtype=np.int64)
    nachala = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]]) if len(pid) else []
    konci = list(nachala[1:]) + [len(dni)]
    for i0, i1 in zip(nachala, konci):
        if i0 < okno:
            continue
        o = _ocenki(x[:, i0 - okno : i0, :], vybor["kriterij"])
        if vybor["po"] == "bumaga":
            luchshij = o.argmax(axis=0)
        elif vybor["po"] == "vse":
            luchshij = np.full(len(bumagi), int(o.mean(axis=1).argmax()))
        else:
            raise ValueError(f"c_otbor: po {vybor['po']!r}")
        itog[i0:i1] = luchshij
    return pd.DataFrame(itog, index=dni, columns=bumagi)
