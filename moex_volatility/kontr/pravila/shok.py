"""K46: блок `shok` набора правил — выброс 10-минутного бара: вход против движения бара, выход по цели, по времени `uderzhanie` либо в конце дня.

Контракт — `KARTOCHKA_30.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K46». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Сигнал бара b: бары основной сессии до b (сам бар b в окно не входит; окно может идти через дни) и бар b; последний бар дня сигнала не даёт. Позиция через ночь не переносится.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import razryv_otkr as ro, vnutridnevnye as vn

SILY = ("z", "polosa")
SILA_SID = {"S1": "z", "S2": "polosa"}
KUSOK = 20000                                   # строк окна за раз (окно 195 × 160 тыс. баров целиком — сотни мегабайт)


@dataclass(frozen=True)
class Shok:
    sila: str = "z"
    okno: int = 195
    porog: float = 4.0
    s: str = "11:00"
    do: str = "17:30"
    maks_signalov: Optional[int] = None
    cel: Optional[float] = None
    uderzhanie: int = 6


DOPUSTIMO = {
    "shok.sila": "z (только S1): r(b) = C(b) / O(b) − 1, σ (ddof = 1) по okno барам до b; сигнал при |r(b)| > porog·σ | polosa (только S2): SMA и σ (ddof = 1) закрытий okno баров до b; "
                 "покупка — C(b) < SMA − porog·σ и C(b−1) ≥ SMA − porog·σ, продажа — зеркально; сделка против движения бара (бар вниз / ниже полосы — длинная)",
    "shok.okno": "целое 5..2000 — окно, баров основной сессии, закончившихся до бара b (из прошлых дней тоже)",
    "shok.porog": "число > 0 — S1: порог в σ; S2: k полосы",
    "shok.s": "строка ЧЧ:ММ — начало первого бара сигнала (10-минутный бар основной сессии)",
    "shok.do": "строка ЧЧ:ММ — начало последнего бара сигнала (включительно), не раньше `s`",
    "shok.maks_signalov": "null или целое ≥ 1 — если в том же баре (то же время) сигнал этой стратегии у большего числа бумаг из 17 (любой стороны), сделок в этом баре нет ни по одной бумаге",
    "shok.cel": "null или число (0, 1] — доля движения бара, возвращаемая от C(b): длинная — цель U = C(b) + cel·(O(b) − C(b)); достигнута внутри бара — выход по цене цели",
    "shok.uderzhanie": "целое ≥ 1 — выход по закрытию бара b + uderzhanie либо последнего бара дня, что раньше",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `shok` (контракт 30). v(условие, сообщение) бросает VariantOshibka. p.shok = null — ничего не проверяется."""
    r = p.shok
    if r is None:
        return
    d = f"{imya}.shok"
    vn.oshibki(p, d, v, "shok")
    v(r.sila in SILY and (imya not in SILA_SID or r.sila == SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z, у S2 только polosa)")
    v(5 <= r.okno <= 2000, f"{d}.okno: {r.okno} вне 5..2000")
    v(math.isfinite(r.porog) and r.porog > 0, f"{d}.porog: {r.porog!r}")
    a, b = vn.vremya(r.s), vn.vremya(r.do)
    v(a is not None and b is not None and a <= b, f"{d}.s, do: {r.s!r}, {r.do!r} (ЧЧ:ММ бара основной сессии, s ≤ do)")
    v(r.maks_signalov is None or (isinstance(r.maks_signalov, int) and r.maks_signalov >= 1), f"{d}.maks_signalov: {r.maks_signalov!r} (нужно целое ≥ 1)")
    v(r.cel is None or (math.isfinite(r.cel) and 0 < r.cel <= 1), f"{d}.cel: {r.cel!r} вне (0, 1]")
    v(isinstance(r.uderzhanie, int) and r.uderzhanie >= 1, f"{d}.uderzhanie: {r.uderzhanie!r} (нужно целое ≥ 1)")


def okno_stat(x, m):
    """(среднее, σ ddof = 1) x[k−m:k] для каждого k (бар k в окно не входит); NaN — нет m значений либо σ: нулевой размах окна (σ = 0 — сигнала нет, как у σ K28)."""
    n = len(x)
    sr, sd = np.full(n, np.nan), np.full(n, np.nan)
    for a in range(m, n, KUSOK):
        b = min(n, a + KUSOK)
        w = sliding_window_view(x[a - m:b - 1], m)
        sr[a:b], sd[a:b] = w.mean(axis=1), np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
    return sr, sd


def signal(vh, d, r):
    """(длинная, короткая) по барам ряда: сигнал бара b — по барам ≤ b; только бары с началом в [s, do] и не последний бар дня."""
    o, c = vh.o, vh.c
    mn = (vh.t % vn.SUTKI) // vn.MINUTA
    ok = (mn >= vn.vremya(r.s)) & (mn <= vn.vremya(r.do))
    ok[d.kon] = False
    with np.errstate(invalid="ignore", divide="ignore"):
        if r.sila == "z":
            dh = c / o - 1.0
            bol = np.abs(dh) > r.porog * okno_stat(dh, r.okno)[1]
            return bol & (dh < 0) & ok, bol & (dh > 0) & ok
        sma, sd = okno_stat(c, r.okno)
        niz, verh, c1 = sma - r.porog * sd, sma + r.porog * sd, np.r_[np.nan, c[:-1]]
        return (c < niz) & (c1 >= niz) & ok, (c > verh) & (c1 <= verh) & ok


def chislo_signalov(ist, p, div, den):
    """{время бара (ns): число бумаг из 17 (имеющихся у источника) с сигналом этой же стратегии в баре с этим временем} — любой стороны (короткая — если `napravleniya` её допускает),
    без фильтров `trend`, `rynok`, разгона и без учёта открытой позиции. Общий счёт отдельным проходом: результат не зависит от порядка бумаг."""
    est, out = set(ist.tikery(p.tf_vhoda, den)), {}
    for t in (b for b in ro.BUMAGI if b in est):
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        dl, kr = signal(vh, vn.Dni(vh), p.shok)
        for x in vh.t[dl | (kr & (p.napravleniya != "dlinnye"))]:
            out[int(x)] = out.get(int(x), 0) + 1
    return out


def sdelki(vh, d, dop, p, e, razgon, chislo=None):
    """Сделки одной бумаги: вход (e = 0: по закрытию бара b; e = 1: по открытию бара b + 1), выход — по цели, иначе по закрытию бара min(b + uderzhanie, последний бар дня).
    Пока позиция открыта (до бара выхода включительно), новые сигналы бумаги пропускаются. chislo — результат `chislo_signalov`."""
    r = p.shok
    dl, kr = signal(vh, d, r)
    kr = kr & (p.napravleniya != "dlinnye")
    if r.maks_signalov is not None and chislo is None:
        raise ValueError("shok.maks_signalov требует число сигналов бара (chislo_signalov)")
    bary = np.flatnonzero(dl | kr)
    kon = d.kon[np.searchsorted(d.nach, bary, side="right") - 1]
    out, zanyat = [], -1
    for b, kn in zip(bary.tolist(), kon.tolist()):
        s = 1 if dl[b] else -1
        if b <= zanyat or b < razgon or not dop[0 if s > 0 else 1][b] or (r.maks_signalov is not None and chislo.get(int(vh.t[b]), 0) > r.maks_signalov):
            continue
        ie, x = b + e, min(b + r.uderzhanie, kn)
        U = None if r.cel is None else vh.c[b] + r.cel * (vh.o[b] - vh.c[b])
        ix, px = ro.urovni(vh, ie, x, s, U, None, 1 - e) or (x, vh.c[x])
        out.append((ie, vh.o[ie] if e else vh.c[b], ix, px, s))
        zanyat = ix
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    chislo = chislo_signalov(ist, p, div, den) if p.shok.maks_signalov is not None else None
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz, chislo))
