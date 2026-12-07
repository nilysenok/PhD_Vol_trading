"""K35: блок `impuls` набора правил — импульс первых часов дня: вход против импульса I = ln(P / O) на баре с началом `vremya`, выход в тот же день.

Контракт — `KARTOCHKA_22.md`, «Определение новых блоков»; принятые прочтения — `DVIZHOK.md`, «Дополнение K35». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Сигнал дня D: открытие O первого бара дня, закрытие P бара B (начало `vremya`) и импульсы дней d < D (I(D) в окно не входит); баров после B сигнал не видит.
Позиция через ночь не переносится. Общий выход дня (`vyhod_dnya`) используется и блоком `lozhnyj_proboj`.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import razryv_otkr as ro, vnutridnevnye as vn

SILY = ("z", "polosa")
SILA_SID = {"S1": "z", "S2": "polosa"}


@dataclass(frozen=True)
class Impuls:
    sila: str = "z"
    vremya: str = "10:50"
    okno: int = 60
    porog: float = 2.0
    cel: Optional[float] = None
    vyhod_vremya: Optional[str] = None
    maks_signalov: Optional[int] = None     # K39: null | не больше стольких бумаг из 17 с сигналом в день (в хэш при null не входит)


DOPUSTIMO = {
    "impuls.maks_signalov": "null или целое ≥ 1 (K39) — в день, когда число бумаг из 17 с сигналом блока `impuls` этой же стратегии (любой стороны) больше значения, сделок нет ни по одной бумаге",
    "impuls.sila": "z (только S1): длинная при I ≤ −porog·S, короткая при I ≥ +porog·S | polosa (только S2): длинная при I ≤ M − porog·S, короткая при I ≥ M + porog·S; "
                   "I = ln(P / O), M и S (ddof = 1) по okno прошлым импульсам d < D (дни без бара vremya пропускаются)",
    "impuls.vremya": "строка ЧЧ:ММ — начало 10-минутного бара основной сессии ([09:50, 19:00), кратно 10 минутам): последний бар окна импульса, P — его закрытие",
    "impuls.okno": "целое 5..250 — окно прошлых импульсов, дней",
    "impuls.porog": "число > 0 — S1: порог в S; S2: k полосы",
    "impuls.cel": "null или число (0, 1] — доля пути обратно к открытию дня: выход по уровню U = P + cel·(O − P)",
    "impuls.vyhod_vremya": "null (выход по закрытию последнего бара дня) или строка ЧЧ:ММ — начало 10-минутного бара основной сессии, по закрытию которого выход",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `impuls` (контракт 22). v(условие, сообщение) бросает VariantOshibka. p.impuls = null — ничего не проверяется."""
    r = p.impuls
    if r is None:
        return
    d = f"{imya}.impuls"
    vn.oshibki(p, d, v, "impuls")
    v(r.sila in SILY and (imya not in SILA_SID or r.sila == SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z, у S2 только polosa)")
    v(vn.vremya(r.vremya) is not None, f"{d}.vremya: {r.vremya!r}")
    v(5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 5..250")
    v(math.isfinite(r.porog) and r.porog > 0, f"{d}.porog: {r.porog!r}")
    v(r.cel is None or (math.isfinite(r.cel) and 0 < r.cel <= 1), f"{d}.cel: {r.cel!r} вне (0, 1]")
    v(r.vyhod_vremya is None or vn.vremya(r.vyhod_vremya) is not None, f"{d}.vyhod_vremya: {r.vyhod_vremya!r}")
    v(r.maks_signalov is None or (isinstance(r.maks_signalov, int) and r.maks_signalov >= 1), f"{d}.maks_signalov: {r.maks_signalov!r} (нужно целое ≥ 1)")      # K39


def bary_vremeni(d, vv):
    """Для каждого дня — индекс бара с началом ровно vv (минуты суток) или −1, если такого бара нет."""
    ib = np.flatnonzero(d.minuty == vv)
    out = np.full(d.n, -1, dtype=np.int64)
    out[np.searchsorted(d.nach, ib, side="right") - 1] = ib
    return out


def signal(vh, d, r):
    """(длинная, короткая, бар B) по дням. Импульс дня без бара B не определён (NaN), день короче `MIN_BAROV` баров сигнала не даёт, но его импульс входит в окна следующих дней."""
    b = bary_vremeni(d, vn.vremya(r.vremya))
    ok = b >= 0
    imp = np.full(d.n, np.nan)
    imp[ok] = np.log(vh.c[b[ok]] / vh.o[d.nach[ok]])
    m, s = ro.polosa_razryva(imp, r.okno)
    dl, kr = ro.storony(imp, np.zeros_like(m) if r.sila == "z" else m, s, r.porog)
    ok = ok & (d.baru >= vn.MIN_BAROV)
    return dl & ok, kr & ok, b


def vyhod_dnya(vh, d, k, ie, s, U, vyhod_vremya):
    """(бар выхода, цена): время — бар с началом `vyhod_vremya` (None — последний бар дня k), не раньше бара входа ie; уровень U (None — нет) раньше, с бара ie + 1:
    длинная — high ≥ U, короткая — low ≤ U; цена — U, а при открытии бара не хуже U для позиции — открытие (правило K28)."""
    x = int(d.kon[k]) if vyhod_vremya is None else vn.bar_vremeni(d, k, vn.vremya(vyhod_vremya))
    x = max(int(d.nach[k]) if x is None else x, ie)
    if U is not None:
        for b in range(ie + 1, x + 1):
            if vh.h[b] >= U if s > 0 else vh.l[b] <= U:
                return b, (vh.o[b] if s * (vh.o[b] - U) >= 0 else U)
    return x, vh.c[x]


def chislo_signalov(ist, p, div, den):
    """K39: {календарный день (целые сутки): число бумаг из 17 (имеющихся у источника) с сигналом блока `impuls` этой же стратегии} — любой стороны (короткая — если `napravleniya` её допускает),
    без фильтров `trend`, `rynok` и разгона; день короче `MIN_BAROV` баров сигнала не даёт (`signal`). Общий счёт отдельным проходом: результат не зависит от порядка бумаг."""
    est, out = set(ist.tikery(p.tf_vhoda, den)), {}
    for t in (b for b in ro.BUMAGI if b in est):
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d = vn.Dni(vh)
        dl, kr, _ = signal(vh, d, p.impuls)
        for x in vh.t[d.nach[dl | (kr & (p.napravleniya != "dlinnye"))]] // vn.SUTKI:
            out[int(x)] = out.get(int(x), 0) + 1
    return out


def sdelki(vh, d, dop, p, e, razgon, chislo=None):
    """Сделки одной бумаги: вход (e = 0: по закрытию бара B; e = 1: по открытию следующего бара, в день без следующего бара — нет сделки), выход в тот же день.
    chislo — результат `chislo_signalov` (`maks_signalov`, K39): сигналов дня больше m — сделок нет ни по одной бумаге."""
    r = p.impuls
    dl, kr, b = signal(vh, d, r)
    kr = kr & (p.napravleniya != "dlinnye")
    if r.maks_signalov is not None:
        if chislo is None:
            raise ValueError("impuls.maks_signalov требует число сигналов дня (chislo_signalov)")
        ok = np.array([chislo.get(int(x), 0) <= r.maks_signalov for x in vh.t[d.nach] // vn.SUTKI], dtype=bool)
        dl, kr = dl & ok, kr & ok
    out = []
    for k in np.flatnonzero(dl | kr):
        bb, s = int(b[k]), (1 if dl[k] else -1)
        ie = bb + e
        if bb < razgon or not dop[0 if s > 0 else 1][bb] or ie > d.kon[k]:
            continue
        U = None if r.cel is None else vh.c[bb] + r.cel * (vh.o[d.nach[k]] - vh.c[bb])
        ix, px = vyhod_dnya(vh, d, k, ie, s, U, r.vyhod_vremya)
        out.append((ie, vh.o[ie] if e else vh.c[bb], ix, px, s))
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    chislo = chislo_signalov(ist, p, div, den) if p.impuls.maks_signalov is not None else None         # K39
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz, chislo))
