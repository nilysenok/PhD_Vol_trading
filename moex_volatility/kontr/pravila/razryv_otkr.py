"""K28: блок `razryv_otkr` набора правил — разрыв на открытии: вход против разрыва на открытии, выход до закрытия того же дня.

Контракт — `KARTOCHKA_17.md`, «Определение нового блока»; принятые прочтения — `DVIZHOK.md`, «Дополнение K28». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Сигнал дня D: открытие O первого бара дня и дни ≤ D−1 (в окно O не входит); от исполнения не зависит. Позиция через ночь не переносится.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import vnutridnevnye as vn

SILY = ("z", "polosa", "polosa_razryva")
SILA_SID = {"S1": ("z",), "S2": ("polosa", "polosa_razryva")}      # K30: у S2 добавлено `polosa_razryva`


@dataclass(frozen=True)
class RazryvOtkr:
    sila: str = "z"
    okno: int = 20
    porog: float = 1.5
    cel: Optional[float] = None
    vyhod_vremya: Optional[str] = None


DOPUSTIMO = {
    "razryv_otkr.sila": "z (только S1): z = ln(O / C(D−1)) / σ, длинная при z < −porog, короткая при z > porog | polosa (только S2): O ≤ SMA − porog·σ_C (длинная), O ≥ SMA + porog·σ_C (короткая), по okno закрытиям дней ≤ D−1 | polosa_razryva (только S2, K30): G = ln(O / C(D−1)), длинная при G(D) ≤ M − porog·S, короткая при G(D) ≥ M + porog·S, M и S (ddof = 1) по okno последним определённым G раньше D",
    "razryv_otkr.okno": "целое 5..250 — окно σ или SMA и σ_C, дней",
    "razryv_otkr.porog": "число > 0 — S1: порог z; S2: k полосы",
    "razryv_otkr.cel": "null или число (0, 1] — доля разрыва, при закрытии которой выход по уровню U = O + cel·(C(D−1) − O)",
    "razryv_otkr.vyhod_vremya": "null (выход по закрытию последнего бара дня) или строка ЧЧ:ММ — начало 10-минутного бара основной сессии, по закрытию которого выход",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `razryv_otkr` (контракт 17). v(условие, сообщение) бросает VariantOshibka. p.razryv_otkr = null — ничего не проверяется."""
    r = p.razryv_otkr
    if r is None:
        return
    d = f"{imya}.razryv_otkr"
    vn.oshibki(p, d, v, "razryv_otkr")
    v(r.sila in SILY and (imya not in SILA_SID or r.sila in SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z, у S2 только polosa или polosa_razryva)")
    v(5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 5..250")
    v(math.isfinite(r.porog) and r.porog > 0, f"{d}.porog: {r.porog!r}")
    v(r.cel is None or (math.isfinite(r.cel) and 0 < r.cel <= 1), f"{d}.cel: {r.cel!r} вне (0, 1]")
    v(r.vyhod_vremya is None or vn.vremya(r.vyhod_vremya) is not None, f"{d}.vyhod_vremya: {r.vyhod_vremya!r}")


def polosa_razryva(g, okno):
    """K30: (M, S) для каждого дня D — среднее и стандартное отклонение (ddof = 1) по `okno` последним определённым G(d), d < D (G(D) в окно не входит;
    день без G пропускается). NaN — нет `okno` значений; S = NaN при нулевом размахе окна (S = 0 — сигнала нет, как у σ K28)."""
    idx = np.flatnonzero(np.isfinite(g))
    c = np.searchsorted(idx, np.arange(len(g)))                      # сколько определённых G раньше дня k
    w = vn.okna(np.r_[g[idx], np.nan], okno)[c]
    return w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))


def storony(g, m, s, porog):
    """(длинная, короткая): G ≤ M − porog·S; G ≥ M + porog·S (граница включена; NaN — сигнала нет)."""
    return g <= m - porog * s, g >= m + porog * s


def signal(vh, d, r):
    """(длинная, короткая) по дням: оценка по открытию O первого бара дня и дням ≤ D−1."""
    O = vh.o[d.nach]
    if r.sila == "polosa_razryva":                                   # K30: полоса по ряду самих разрывов
        g = np.log(O / np.r_[np.nan, d.cl[:-1]])
        return storony(g, *polosa_razryva(g, r.okno), r.porog)
    if r.sila == "z":
        z = np.log(O / np.r_[np.nan, d.cl[:-1]]) / vn.sigma_dnej(d.cl, r.okno)
        return z < -r.porog, z > r.porog
    sma, sd = vn.polosa(d.cl, r.okno)
    return O <= sma - r.porog * sd, O >= sma + r.porog * sd


def sdelki(vh, d, dop, p, e, razgon):
    """Сделки одной бумаги: вход (e = 0: по открытию первого бара; e = 1: по открытию второго), выход в тот же день — по уровню (раньше), по времени или по закрытию дня."""
    r = p.razryv_otkr
    dl, kr = signal(vh, d, r)
    kr = kr & (p.napravleniya != "dlinnye")
    out = []
    for k in np.flatnonzero((dl | kr) & (d.baru >= vn.MIN_BAROV)):
        f, l, s = int(d.nach[k]), int(d.kon[k]), (1 if dl[k] else -1)
        if f < razgon or not dop[0 if s > 0 else 1][f]:
            continue
        ie = f if e == 0 else f + 1
        x = l if r.vyhod_vremya is None else vn.bar_vremeni(d, k, vn.vremya(r.vyhod_vremya))
        x = max(f if x is None else x, ie)
        ix, px = x, vh.c[x]
        if r.cel is not None:
            cp = d.cl[k - 1]
            U = vh.o[f] + r.cel * (cp - vh.o[f])
            for b in range(ie, x + 1):
                if vh.h[b] >= U if s > 0 else vh.l[b] <= U:
                    ix, px = b, (vh.o[b] if s * (vh.o[b] - U) >= 0 else U)
                    break
        out.append((ie, vh.o[ie], ix, px, s))
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz))
