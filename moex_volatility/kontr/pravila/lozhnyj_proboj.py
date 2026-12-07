"""K35: блок `lozhnyj_proboj` набора правил — ложный пробой уровня: бар дня закрылся за уровнем, затем вернулся (закрытие по ту сторону уровня) — вход в сторону возврата.

Контракт — `KARTOCHKA_22.md`, «Определение новых блоков»; принятые прочтения — `DVIZHOK.md`, «Дополнение K35». Бары, дни и расчёт позиций — `vnutridnevnye.py`, выход — `impuls.vyhod_dnya`.
Уровни дня D считаются только по дням d < D (бары дня D в них не входят). Сигнал бара b виден на закрытии b; баров после b сигнал не использует. Позиция через ночь не переносится.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import impuls as ip, vnutridnevnye as vn

UROVNI = ("ekstremum", "polosa")
SILA_SID = {"S1": "ekstremum", "S2": "polosa"}


@dataclass(frozen=True)
class LozhnyjProboj:
    uroven: str = "ekstremum"
    okno: int = 5
    porog: Optional[float] = None
    do_vremeni: str = "16:50"
    cel: Optional[float] = None
    vyhod_vremya: Optional[str] = None


DOPUSTIMO = {
    "lozhnyj_proboj.uroven": "ekstremum (только S1): Lн = минимум low, Lв = максимум high всех баров okno прошлых дней | polosa (только S2): Lн = M − porog·S, Lв = M + porog·S, "
                             "M и S (ddof = 1) по okno закрытиям прошлых дней; S = 0 — сигнала нет",
    "lozhnyj_proboj.okno": "целое: ekstremum 1..20, polosa 5..250 — окно прошлых дней",
    "lozhnyj_proboj.porog": "число > 0 при uroven = polosa (k полосы); при ekstremum — null",
    "lozhnyj_proboj.do_vremeni": "строка ЧЧ:ММ — начало последнего 10-минутного бара основной сессии, на котором допустим сигнал (бар не первый бар дня)",
    "lozhnyj_proboj.cel": "null или число > 0 — выход по уровню U = L + cel·(L − m): L — пробитый уровень, m — самый дальний экстремум дня до бара сигнала включительно (минимум low при длинной, максимум high при короткой)",
    "lozhnyj_proboj.vyhod_vremya": "null (выход по закрытию последнего бара дня) или строка ЧЧ:ММ — начало 10-минутного бара основной сессии, по закрытию которого выход",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `lozhnyj_proboj` (контракт 22). v(условие, сообщение) бросает VariantOshibka. p.lozhnyj_proboj = null — ничего не проверяется."""
    r = p.lozhnyj_proboj
    if r is None:
        return
    d = f"{imya}.lozhnyj_proboj"
    vn.oshibki(p, d, v, "lozhnyj_proboj")
    v(r.uroven in UROVNI and (imya not in SILA_SID or r.uroven == SILA_SID[imya]), f"{d}.uroven: {r.uroven!r} (у S1 только ekstremum, у S2 только polosa)")
    ek = r.uroven == "ekstremum"
    v(1 <= r.okno <= 20 if ek else 5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне {'1..20' if ek else '5..250'} при uroven = {r.uroven}")
    v(r.porog is None if ek else (r.porog is not None and math.isfinite(r.porog) and r.porog > 0), f"{d}.porog: {r.porog!r} (null при ekstremum, число > 0 при polosa)")
    v(vn.vremya(r.do_vremeni) is not None, f"{d}.do_vremeni: {r.do_vremeni!r}")
    v(r.cel is None or (math.isfinite(r.cel) and r.cel > 0), f"{d}.cel: {r.cel!r}")
    v(r.vyhod_vremya is None or vn.vremya(r.vyhod_vremya) is not None, f"{d}.vyhod_vremya: {r.vyhod_vremya!r}")


def urovni(vh, d, r):
    """(Lн, Lв) по дням: только дни d < D; NaN — нет окна (или S = 0 у polosa)."""
    if r.uroven == "polosa":
        sma, sd = vn.polosa(d.cl, r.okno)
        return sma - r.porog * sd, sma + r.porog * sd
    if d.n == 0:
        return np.zeros(0), np.zeros(0)
    return (vn.okna(np.minimum.reduceat(vh.l, d.nach), r.okno).min(axis=1), vn.okna(np.maximum.reduceat(vh.h, d.nach), r.okno).max(axis=1))


def pervyj(c, usl, nizhe, uroven):
    """Первый бар (индекс от начала дня) с пробоем-возвратом: usl — допустимость бара (время, фильтры, разгон, не первый бар); nizhe — длинная (пробой вниз, возврат вверх).
    Закрытие b по ту сторону уровня, среди баров дня до b есть закрытие за уровнем; бар 0 не бывает сигналом."""
    za = (c < uroven) if nizhe else (c > uroven)
    pered = np.r_[False, np.logical_or.accumulate(za)[:-1]]
    vozvrat = (c > uroven) if nizhe else (c < uroven)
    i = np.flatnonzero(vozvrat & pered & usl)
    return int(i[0]) if len(i) else None


def signaly_dnya(vh, d, k, r, ln, lv, dop, dlinnye, razgon):
    """(бар сигнала, сторона, пробитый уровень) дня k или None. Первый сигнал любой допустимой стороны; обе стороны на одном баре — противоречие, сделки нет."""
    f, l = int(d.nach[k]), int(d.kon[k])
    c, mn = vh.c[f:l + 1], d.minuty[f:l + 1]
    usl = (mn <= vn.vremya(r.do_vremeni)) & (np.arange(f, l + 1) >= razgon)
    usl[0] = False
    il = pervyj(c, usl & dop[0][f:l + 1] & (vh.o[f] >= ln), True, ln)
    ik = None if dlinnye else pervyj(c, usl & dop[1][f:l + 1] & (vh.o[f] <= lv), False, lv)
    if il is None and ik is None or il == ik:
        return None
    return (f + il, 1, ln) if ik is None or (il is not None and il < ik) else (f + ik, -1, lv)


def sdelki(vh, d, dop, p, e, razgon):
    """Сделки одной бумаги: не более одной в день; вход (e = 0: по закрытию бара сигнала b; e = 1: по открытию следующего бара, в день без него — нет сделки), выход в тот же день."""
    r = p.lozhnyj_proboj
    ln, lv = urovni(vh, d, r)
    out = []
    for k in np.flatnonzero(np.isfinite(ln) & np.isfinite(lv)):
        x = signaly_dnya(vh, d, k, r, ln[k], lv[k], dop, p.napravleniya == "dlinnye", razgon)
        if x is None or x[0] + e > d.kon[k]:
            continue
        bb, s, lev = x
        ie = bb + e
        ext = vh.l[d.nach[k]:bb + 1].min() if s > 0 else vh.h[d.nach[k]:bb + 1].max()
        U = None if r.cel is None else lev + r.cel * (lev - ext)
        ix, px = ip.vyhod_dnya(vh, d, k, ie, s, U, r.vyhod_vremya)
        out.append((ie, vh.o[ie] if e else vh.c[bb], ix, px, s))
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz))
