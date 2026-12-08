"""K54: блок `polosa_den` набора правил — одиночный выход дневного закрытия за полосу: вход против выхода по закрытию дня D, выход по закрытиям (пересечение средней / цель) либо через `dnej` дней.

Контракт — `KARTOCHKA_37.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K54». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Дневные закрытия — закрытия последних баров основной сессии (цены варианта, при `dividendy` скорректированные назад). Позиция может идти через ночь (как у `uderzhanie_dnej`, K49):
дневной доход, дивиденды (K16) и комиссия — `vnutridnevnye.raschet` (сделка из нескольких дней считается по барам). Короткие через ночь — без платы за заём (оговорка карточки).
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import obshchee_k54 as ob, storony as st, vnutridnevnye as vn, zapret_korotkih as zk


@dataclass(frozen=True)
class PolosaDen:
    porog_storon: st.PorogStoron            # без умолчания: пропущенный ключ — ошибка загрузки
    sila: str = "z"
    okno: int = 20
    dnej: int = 5
    cel: Optional[float] = None
    maks_signalov: Optional[int] = None
    zapret_korotkih: Optional[bool] = None


DOPUSTIMO = {
    "polosa_den.sila": "z (только S1): R3 = C(D) / C(D−3) − 1, σ (ddof = 1) дневных доходностей C(d) / C(d−1) − 1 за okno дней до D−3 включительно; покупка при R3 ≤ −k·σ·√3, продажа при R3 ≥ k·σ·√3 | "
                       "polosa (только S2): m и σ (ddof = 1) по okno закрытиям до D−1 включительно (день D не входит); покупка при C(D) < m − k·σ, продажа при C(D) > m + k·σ; нулевой σ — сигнала нет; k — порог стороны (`porog_storon`)",
    "polosa_den.okno": "целое 5..250 — окно, дней",
    "polosa_den.porog_storon.dlinnye": "число > 0 (K54; блок porog_storon — оба ключа обязательны) — k покупки",
    "polosa_den.porog_storon.korotkie": "число > 0 (K54) — k продажи",
    "polosa_den.dnej": "целое 1..60 — выход по закрытию дня D + dnej (торговые дни бумаги; за концом ряда — последний день), если раньше не сработал выход по закрытиям",
    "polosa_den.cel": "S1 — число (0, 1]: выход по закрытию первого дня после D, когда доходность от входа в сторону сделки достигла cel·|R3|; S2 — null (выход по пересечению средней: у покупки C(j) ≥ m_j, у продажи C(j) ≤ m_j, "
                      "m_j — среднее okno закрытий до дня j−1, пересчитывается каждый день)",
    "polosa_den.maks_signalov": "null или целое ≥ 1 — сигнал исполняется, если число бумаг из 17 с сигналом этой стратегии (любой стороны) в день D не больше значения",
    "polosa_den.zapret_korotkih": "null или true — в календарные дни запрета коротких продаж (по дню входа: D при «закрытии t», D+1 при «следующем баре») короткая сделка не открывается; хэш файла фактов входит в хэш варианта",
}


def proverit(p, imya, v):
    """Ошибки загрузки `polosa_den` (контракт 37). v(условие, сообщение) бросает VariantOshibka. p.polosa_den = null — ничего не проверяется."""
    r = p.polosa_den
    if r is None:
        return
    ob.proverit(p, imya, v, "polosa_den")
    d = f"{imya}.polosa_den"
    v(5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 5..250")
    v(1 <= r.dnej <= 60, f"{d}.dnej: {r.dnej} вне 1..60")
    v(r.cel is None if r.sila == "polosa" else (r.cel is not None and math.isfinite(r.cel) and 0 < r.cel <= 1), f"{d}.cel: {r.cel!r} (у z — число (0, 1], у polosa — null)")


def signal(vh, d, r):
    """(длинная, короткая, R3) по дням: сигнал дня D — по закрытиям дней ≤ D (σ и средняя — без дня D для polosa, без дней D−2 … D для z); R3 — доходность за три дня (NaN у polosa)."""
    cl, ps = d.cl, r.porog_storon
    nan = np.full(d.n, np.nan)
    if r.sila == "z" and d.n < 4:                                          # нет C(D−3)
        return np.zeros(d.n, dtype=bool), np.zeros(d.n, dtype=bool), nan
    with np.errstate(invalid="ignore", divide="ignore"):
        if r.sila == "polosa":
            m, sd = vn.polosa(cl, r.okno)
            return cl < m - ps.dlinnye * sd, cl > m + ps.korotkie * sd, nan
        dh = np.r_[np.nan, cl[1:] / cl[:-1] - 1.0]
        w = vn.okna(dh, r.okno)
        sd_ = np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
        sd = np.r_[np.nan, np.nan, sd_[:-2]]                           # σ дня D — окно из доходностей до D−3 включительно (строка D−2 `okna`)
        r3 = np.r_[np.full(3, np.nan), cl[3:] / cl[:-3] - 1.0]
        k3 = math.sqrt(3.0)
        return r3 <= -ps.dlinnye * sd * k3, r3 >= ps.korotkie * sd * k3, r3


def chislo_signalov(ist, p, div, den):
    """{сутки дня D: число бумаг из 17 с сигналом этой же стратегии в день D} (`obshchee_k54.schitat`)."""
    def sig(vh, d):
        dl, kr, _ = signal(vh, d, p.polosa_den)
        sut = vh.t[d.nach] // vn.SUTKI
        return sut[dl], sut[kr]
    return ob.schitat(ist, p, div, den, sig)


def vyhod(vh, d, k, s, r, P0, R3, srednyaya):
    """Номер дня выхода позиции стороны s, открытой по сигналу дня k по цене P0: первый день j в k+1 … min(k+dnej, последний) с выходом по закрытию, иначе последний из них.
    srednyaya — m_j (polosa): среднее okno закрытий до дня j−1 (без дня j)."""
    kon = min(k + r.dnej, d.n - 1)
    for j in range(k + 1, kon + 1):
        cj = d.cl[j]
        if (s * (cj - srednyaya[j]) >= 0) if r.sila == "polosa" else (s * (cj / P0 - 1.0) >= r.cel * abs(R3[k])):
            return j
    return kon


def sdelki(vh, d, dop, p, e, razgon, chislo=None):
    """Сделки одной бумаги: вход (e = 0: по закрытию дня D; e = 1: по открытию первого бара дня D + 1), выход — на закрытии дня `vyhod`. Пока позиция открыта (до дня выхода включительно), новые сигналы бумаги пропускаются.
    chislo — результат `chislo_signalov`."""
    r = p.polosa_den
    dl, kr, R3 = signal(vh, d, r)
    kr = kr & (p.napravleniya != "dlinnye")
    zm = zk.maska(vh, d) if r.zapret_korotkih else None
    if r.maks_signalov is not None and chislo is None:
        raise ValueError("polosa_den.maks_signalov требует число сигналов дня (chislo_signalov)")
    srednyaya = vn.polosa(d.cl, r.okno)[0] if r.sila == "polosa" else None
    sut = vh.t[d.nach] // vn.SUTKI
    out, zanyat = [], -1
    for k in np.flatnonzero(dl | kr).tolist():
        s, l = (1 if dl[k] else -1), int(d.kon[k])
        if k <= zanyat or k + 1 >= d.n or l < razgon or not dop[0 if s > 0 else 1][l] or (r.maks_signalov is not None and chislo.get(int(sut[k]), 0) > r.maks_signalov):
            continue
        if zm is not None and s < 0 and not zm[k + e]:                     # запрет коротких — по дню входа
            continue
        ie = l if e == 0 else int(d.nach[k + 1])
        pe = vh.c[l] if e == 0 else vh.o[ie]
        j = vyhod(vh, d, k, s, r, pe, R3, srednyaya)
        ix = int(d.kon[j])
        out.append((ie, pe, ix, vh.c[ix], s))
        zanyat = j
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    chislo = chislo_signalov(ist, p, div, den) if p.polosa_den.maks_signalov is not None else None
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz, chislo))
