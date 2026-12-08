"""K51: поле `razryv_otkr.oborot_rang` — отбор бумаг по рангу среднего оборота за прошлые дни.

Контракт — `KARTOCHKA_35.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K51».
Оборот бара — закрытие без поправки на дивиденды × объём (штуки) в рублях тем же расчётом, что у `otbor.oborot` (`oborot.MNOZHITEL`, `oborot.KONSOLIDACIYA_NS`: поправка K38b для VTBR до консолидации);
оборот дня — сумма по барам основной сессии дня; мера бумаги на день D — среднее по `okno` последним дням бумаги раньше D (день D не входит; нет полного окна или объём не определён — нет меры).
Ранг на день D — среди бумаг (из 17, имеющихся у источника) с определённой мерой, ранжирование и ничьи — `oborot.dopusk_dnej` (при равной мере раньше в порядке `BUMAGI`, он же алфавитный).
`luchshie` N — сделки у N бумаг с наибольшей мерой, `hudshie` N — у N с наименьшей. Отбор — допуском баров (`vnutridnevnye.dopusk`), то есть после `maks_signalov`.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np

from . import obshchee_k51 as ob, oborot, vnutridnevnye as vn
from .shirota import BUMAGI

DOPUSTIMO = {
    "razryv_otkr.oborot_rang.okno": "целое 5..250 (K51; блок oborot_rang — ключ обязателен; ровно одно из luchshie, hudshie; несовместимо с ves.storony, cel_posle, mediana_maks, vtoroj_den, uderzhanie_dnej, povtor, limit, "
                                    "podtverzhdenie, stop, maks_signalov_storony, sila = diapazon, ves.po_sile) — число прошлых торговых дней бумаги для среднего оборота (день D не входит)",
    "razryv_otkr.oborot_rang.luchshie": "целое 1..16 или null (K51) — сделки только у бумаг с рангом среди N наибольших по среднему обороту (ранг — среди бумаг с определённой мерой; при равенстве — по тикеру); отбор после maks_signalov",
    "razryv_otkr.oborot_rang.hudshie": "целое 1..16 или null (K51) — сделки только у бумаг с рангом среди N наименьших по среднему обороту",
}


@dataclass(frozen=True)
class OborotRang:
    okno: int               # без умолчания: пропущенный ключ — ошибка загрузки
    luchshie: Optional[int] = None
    hudshie: Optional[int] = None


def proverit(p, r, d, v):
    """Ошибки загрузки `oborot_rang` набора правил p с блоком r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = r.oborot_rang
    if o is None:
        return
    ob.obshchie(p, d + ".oborot_rang", v, "oborot_rang")
    v(5 <= o.okno <= 250, f"{d}.oborot_rang.okno: {o.okno} вне 5..250")
    v((o.luchshie is None) != (o.hudshie is None), f"{d}.oborot_rang: ровно одно из luchshie, hudshie")
    for k in ("luchshie", "hudshie"):
        v(getattr(o, k) is None or 1 <= getattr(o, k) <= 16, f"{d}.oborot_rang.{k}: {getattr(o, k)!r} вне 1..16")


def oborot_dnej(vh, tiker):
    """(сутки каждого дня ряда, оборот дня): сумма закрытие без поправки × объём (VTBR до консолидации — / 5000, как `oborot._mediany`) по барам дня; NaN — объём не определён."""
    d = vn.Dni(vh)
    if d.n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    k = oborot.MNOZHITEL.get(tiker, 1.0)
    kb = np.where(vh.t < oborot.KONSOLIDACIYA_NS, k, 1.0) if k != 1.0 else 1.0
    return vh.t[d.nach] // vn.SUTKI, np.add.reduceat(vh.craw * vh.v / kb, d.nach)


def mera_bumagi(dni, oborot_, okno, sutki):
    """Среднее оборота за `okno` последних дней бумаги раньше каждых суток из `sutki` (день с этими сутками не входит); NaN — нет полного окна или оборот не определён."""
    w = vn.okna(np.r_[oborot_, np.nan], okno)               # строка j — оборот дней j−okno … j−1
    return w.mean(axis=1)[np.searchsorted(dni, sutki, side="left")]


def tablica(ist, p, div, den):
    """(сутки всех бумаг по возрастанию, bool (число суток, 17): допуск бумаги по рангу) для `razryv_otkr.oborot_rang`; расчёт — `tablica_po`."""
    return tablica_po(ist, p, div, den, p.razryv_otkr.oborot_rang)


def tablica_po(ist, p, div, den, o):
    """То же по заданному правилу ранга o (`OborotRang`); K54: этим же кодом ранг считает `porog_likvid`. Один расчёт на источник: кэш на ряде первой имеющейся бумаги."""
    imeyutsya = set(ist.tikery(p.tf_vhoda, den))
    est = [t for t in BUMAGI if t in imeyutsya]
    ryady = {t: ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in est}

    def schet():
        dn = {t: oborot_dnej(r, t) for t, r in ryady.items()}
        sutki = np.unique(np.concatenate([x[0] for x in dn.values()])) if dn else np.zeros(0, dtype=np.int64)
        mera = np.full((len(sutki), len(BUMAGI)), np.nan)
        for t, (dni, ob_) in dn.items():
            if len(dni):
                mera[:, BUMAGI.index(t)] = mera_bumagi(dni, ob_, o.okno, sutki)
        storona = "verh" if o.luchshie is not None else "niz"
        return sutki, oborot.dopusk_dnej(mera, SimpleNamespace(storona=storona, n=o.luchshie if o.luchshie is not None else o.hudshie))
    return ryady[est[0]].kesh(("oborot_rang", div, den, o, tuple(est)), schet) if est else (np.zeros(0, dtype=np.int64), np.zeros((0, len(BUMAGI)), dtype=bool))


def maska(ist, vh, tiker, p, div, den):
    """bool по барам ряда vh бумаги tiker: допуск по рангу оборота; бумага вне 17 — не допущена."""
    if tiker not in BUMAGI:
        return np.zeros(vh.n, dtype=bool)
    sutki, dop = tablica(ist, p, div, den)
    return dop[np.searchsorted(sutki, vh.t // vn.SUTKI), BUMAGI.index(tiker)]
