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
    maks: Optional[float] = None            # K36: null | верхняя граница силы сигнала (в хэш при null не входит)
    stop: Optional[float] = None            # K36: null | уровень остановки в долях разрыва (в хэш при null не входит)


DOPUSTIMO = {
    "razryv_otkr.sila": "z (только S1): z = ln(O / C(D−1)) / σ, длинная при z < −porog, короткая при z > porog | polosa (только S2): O ≤ SMA − porog·σ_C (длинная), O ≥ SMA + porog·σ_C (короткая), по okno закрытиям дней ≤ D−1 | polosa_razryva (только S2, K30): G = ln(O / C(D−1)), длинная при G(D) ≤ M − porog·S, короткая при G(D) ≥ M + porog·S, M и S (ddof = 1) по okno последним определённым G раньше D",
    "razryv_otkr.okno": "целое 5..250 — окно σ или SMA и σ_C, дней",
    "razryv_otkr.porog": "число > 0 — S1: порог z; S2: k полосы",
    "razryv_otkr.cel": "null или число (0, 1] — доля разрыва, при закрытии которой выход по уровню U = O + cel·(C(D−1) − O)",
    "razryv_otkr.vyhod_vremya": "null (выход по закрытию последнего бара дня) или строка ЧЧ:ММ — начало 10-минутного бара основной сессии, по закрытию которого выход",
    "razryv_otkr.maks": "null или число > porog (K36; только при sila = z либо polosa_razryva) — входа нет, если |z| > maks (z) либо разрыв G вне M ± maks·S (polosa_razryva); граница включена",
    "razryv_otkr.stop": "null или число > 0 (K36) — остановка W = O·(1 − stop·|g|) длинной, O·(1 + stop·|g|) короткой, g = O / C(D−1) − 1; проверяется с бара после бара входа, раньше цели: бар открылся за W — выход по открытию, иначе low ≤ W (high ≥ W) — по W; цель и остановка в одном баре — остановка",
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
    v(r.maks is None or (math.isfinite(r.maks) and r.maks > r.porog), f"{d}.maks: {r.maks!r} (нужно число больше porog = {r.porog!r})")         # K36
    v(r.maks is None or r.sila != "polosa", f"{d}.maks: при sila = polosa не определён")
    v(r.stop is None or (math.isfinite(r.stop) and r.stop > 0), f"{d}.stop: {r.stop!r}")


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
        m, s = polosa_razryva(g, r.okno)
        dl, kr = storony(g, m, s, r.porog)
        if r.maks is not None:                                       # K36: разрыв внутри M ± maks·S (границы включены)
            dl, kr = dl & (g >= m - r.maks * s), kr & (g <= m + r.maks * s)
        return dl, kr
    if r.sila == "z":
        z = np.log(O / np.r_[np.nan, d.cl[:-1]]) / vn.sigma_dnej(d.cl, r.okno)
        dl, kr = z < -r.porog, z > r.porog
        if r.maks is not None:                                       # K36: |z| ≤ maks (граница включена)
            dl, kr = dl & (z >= -r.maks), kr & (z <= r.maks)
        return dl, kr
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
        cp = d.cl[k - 1]
        U = W = None
        if r.cel is not None:
            U = vh.o[f] + r.cel * (cp - vh.o[f])
        if r.stop is not None:                                       # K36: W = O·(1 − s·stop·|g|), g = O / C(D−1) − 1
            W = vh.o[f] * (1.0 - s * r.stop * abs(vh.o[f] / cp - 1.0))
        hit = urovni(vh, ie, x, s, U, W)
        if hit is not None:
            ix, px = hit
        out.append((ie, vh.o[ie], ix, px, s))
    return out


def urovni(vh, ie, x, s, U, W):
    """(бар, цена) первого срабатывания в барах ie…x: остановка W — с бара ie+1 и раньше цели U (бар открылся за W — по открытию, иначе по W); цель U — с бара ie
    (бар открылся не хуже U — по открытию, иначе по U); None — ни один не сработал. U, W = None — уровня нет."""
    for b in range(ie, x + 1):
        if W is not None and b > ie:
            if s * (vh.o[b] - W) <= 0:
                return b, vh.o[b]
            if vh.l[b] <= W if s > 0 else vh.h[b] >= W:
                return b, W
        if U is not None and (vh.h[b] >= U if s > 0 else vh.l[b] <= U):
            return b, (vh.o[b] if s * (vh.o[b] - U) >= 0 else U)
    return None


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz))
