"""Ц17в: сигнал по 30-минутному блоку `tf_sobytij = "M30"` (C_KONTRAKT_DOP5.md, раздел 4). Чистые функции; `normalizovat` не зовётся.

sobytiya_m30(bary, op) -> (napr, sila, i_urovnya) — как c_signaly._sobytiya_s6, но событие только на баре закрытия блока.
obem_bloka(bary) -> массив: сумма volume имеющихся баров того же дня и того же блока (для каждого бара — по его блоку).
Блок — ⌊m/30⌋ дня, m — минуты от полуночи начала бара; бар закрытия — m mod 30 = 20. Значение на баре t зависит от строк <= t
(кроме obem_bloka: до трёх баров блока, на баре закрытия — все три уже известны).
"""
from __future__ import annotations

import numpy as np


def _minuty(bary):
    vr = bary["vremya"]
    return (vr.dt.hour * 60 + vr.dt.minute).to_numpy()


def obem_bloka(bary):
    """V_blok по барам: сумма volume баров того же дня и блока; отсутствующий бар — 0."""
    vr = bary["vremya"]
    klyuch = vr.dt.normalize().astype("int64").to_numpy() * 1000 + _minuty(bary) // 30
    v = bary["volume"].to_numpy(dtype=np.float64)
    summa = {}
    for k, x in zip(klyuch, np.nan_to_num(v, nan=0.0)):
        summa[k] = summa.get(k, 0.0) + x
    return np.array([summa[k] for k in klyuch], dtype=np.float64)


def maska_obema_bloka(bary, k):
    """`filtr_obem = k` на блоке: V_blok >= k · 3 · obem_sr (отсутствующий бар — 0, порог не уменьшается). NaN — False."""
    with np.errstate(invalid="ignore"):
        return obem_bloka(bary) >= k * 3.0 * bary["obem_sr"].to_numpy(dtype=np.float64)


def sobytiya_m30(bary, op):
    """Зона на баре закрытия (формулы S6 без изменений: close против W ± otkl_atr·atr, W — 10-минутный VWAP на баре закрытия);
    событие — зона верна на t и не верна на предыдущем баре закрытия этой бумаги (в т.ч. прошлого дня); предыдущего нет — события нет."""
    n = len(bary)
    c = bary["close"].to_numpy(dtype=np.float64)
    W = bary["vwap_" + op["vwap"]].to_numpy(dtype=np.float64)
    a = bary["atr"].to_numpy(dtype=np.float64)
    a = np.where(a > 0, a, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        niz = c <= W - op["otkl_atr"] * a  # NaN -> False
        verh = c >= W + op["otkl_atr"] * a
        sila = np.abs(c - W) / a
    zakr = np.flatnonzero(_minuty(bary) % 30 == 20)
    vhod_niz, vhod_verh = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if len(zakr) > 1:
        t, p = zakr[1:], zakr[:-1]  # у первого закрытия «до» нет — события нет
        vhod_niz[t] = niz[t] & ~niz[p]
        vhod_verh[t] = verh[t] & ~verh[p]
    dlinnoe, korotkoe = (vhod_niz, vhod_verh) if op["rezhim"] == "otskok" else (vhod_verh, vhod_niz)
    napr = np.where(dlinnoe, 1, np.where(korotkoe, -1, 0))
    sila = np.where(napr != 0, np.nan_to_num(sila, nan=0.0), 0.0)
    return napr, sila, np.full(n, -1)
