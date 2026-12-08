"""K54: поле `razryv_otkr.porog_likvid` — пороги сторон для наиболее ликвидных бумаг: у `luchshie` бумаг с наибольшим средним оборотом за `okno` дней до D пороги `dlinnye` / `korotkie`, у остальных — `porog_storon` блока.

Контракт — `KARTOCHKA_37.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K54».
Ранг — тем же кодом, что `razryv_otkr.oborot_rang` (`oborot_rang.tablica_po`: оборот `oborot.py` с поправкой K38b, день D в окно не входит, ранг среди бумаг с определённой мерой, ничья — по тикеру).
Пороги действуют на основное условие и на `ili` (оба берут пороги дня по рангу) и на `maks_signalov` (число сигналов считается по `signal`). Тикер известен только `vnutridnevnye.dopusk` и `razryv_otkr.chislo_signalov`:
они кладут допуск по дням в кэш ряда (`zapomnit`), `signal` читает его оттуда.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import obshchee_k53 as ob53, oborot_rang as orn, storony as st, vnutridnevnye as vn
from .shirota import BUMAGI

DOPUSTIMO = {
    "razryv_otkr.porog_likvid.okno": "целое 5..250 (K54; блок porog_likvid — все четыре ключа обязательны; только вместе с porog_storon; при sila = z | polosa_doh | atr | z_mad | polosa_mad, ili без своего porog_storon, "
                                     "zapret_korotkih, dolya_oborota, za_diapazon, ves.mnozhitel, maks_signalov, cel, vyhod_vremya; прочие поля блока — ошибка загрузки) — число прошлых торговых дней бумаги для среднего оборота (день D не входит)",
    "razryv_otkr.porog_likvid.luchshie": "целое 1..16 (K54) — пороги блока porog_likvid действуют у бумаг с рангом среди N наибольших по среднему обороту (ранг и ничья — как у oborot_rang); у остальных — porog_storon блока",
    "razryv_otkr.porog_likvid.dlinnye": "число > 0 (K54) — порог покупки для ликвидных бумаг (основное условие и ili); maks_signalov считает сигналы по действующим порогам",
    "razryv_otkr.porog_likvid.korotkie": "число > 0 (K54) — порог продажи для ликвидных бумаг",
}


@dataclass(frozen=True)
class PorogLikvid:
    okno: int               # без умолчаний: пропущенный ключ — ошибка загрузки
    luchshie: int
    dlinnye: float
    korotkie: float


def proverit(p, r, d, v):
    """Ошибки загрузки `porog_likvid` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.porog_likvid
    if o is None:
        return
    ob53.obshchie(p, r, d, v, "porog_likvid")
    v(r.porog_storon is not None, f"{d}.porog_likvid: нужен porog_storon (пороги остальных бумаг)")
    v(r.ili is None or r.ili.porog_storon is None, f"{d}.porog_likvid: при ili.porog_storon не определено (ili берёт пороги дня по рангу)")
    v(5 <= o.okno <= 250, f"{d}.porog_likvid.okno: {o.okno} вне 5..250")
    v(1 <= o.luchshie <= 16, f"{d}.porog_likvid.luchshie: {o.luchshie} вне 1..16")
    v(all(math.isfinite(x) and x > 0 for x in (o.dlinnye, o.korotkie)), f"{d}.porog_likvid: пороги {o.dlinnye!r}, {o.korotkie!r} (оба — числа > 0)")


def klyuch(o):
    return ("porog_likvid", o.okno, o.luchshie)


def dopusk_dnej(ist, vh, tiker, p, div, den):
    """bool по дням ряда vh бумаги tiker: бумага среди `luchshie` по рангу оборота (`oborot_rang.tablica_po`); бумага вне 17 — нет."""
    o = p.razryv_otkr.porog_likvid
    dni = np.unique(vh.t // vn.SUTKI)
    if tiker not in BUMAGI:
        return np.zeros(len(dni), dtype=bool)
    sutki, dop = orn.tablica_po(ist, p, div, den, orn.OborotRang(okno=o.okno, luchshie=o.luchshie))
    return dop[np.searchsorted(sutki, dni), BUMAGI.index(tiker)]


def zapomnit(ist, vh, tiker, p, div, den):
    """Кладёт допуск по дням в кэш ряда vh (вызывают `vnutridnevnye.dopusk` и `razryv_otkr.chislo_signalov`); `porog_likvid` = null — ничего не делает."""
    o = p.razryv_otkr.porog_likvid
    if o is not None:
        vh.kesh(klyuch(o), lambda: dopusk_dnej(ist, vh, tiker, p, div, den))


def _net_mery():
    raise ValueError("razryv_otkr.porog_likvid требует ранг оборота (его кладёт vnutridnevnye.dopusk / razryv_otkr.chislo_signalov)")


def signal(signal_odno, vh, d, r, ind):
    """(длинная, короткая) по дням: у ликвидных бумаг дня — по порогам `porog_likvid`, у остальных — по `porog_storon` (оба — `storony.signal`: и основное условие, и `ili`)."""
    o, ps = r.porog_likvid, r.porog_storon
    likvid = vh.kesh(klyuch(o), _net_mery)

    def s(dl, kr):
        return st.signal(signal_odno, vh, d, replace(r, porog_likvid=None, porog_storon=st.PorogStoron(dl, kr)), ind)
    a, b = s(o.dlinnye, o.korotkie), s(ps.dlinnye, ps.korotkie)
    return np.where(likvid, a[0], b[0]), np.where(likvid, a[1], b[1])
