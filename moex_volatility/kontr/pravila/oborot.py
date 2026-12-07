"""K38: поле `otbor.oborot` — вход разрешён только бумагам с рангом по обороту 1…n (`verh`) либо n наименьших (`niz`).

Контракт — `KARTOCHKA_25.md`, «`otbor.oborot`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K38». Оборот дня бумаги = закрытие без поправки на дивиденды × объём (штуки) дневного бара, в рублях
(`MNOZHITEL`: у VTBR цена в данных умножена на 5000 за всю историю — оборот делится на 5000). Мера бумаги на день D — медиана оборота по `okno` прошлым дневным барам бумаги с датой < D
(день D в меру не входит; нет полного окна или объём не определён — бумага не допущена и в ранге не участвует). Ранг — среди 17 бумаг источника с определённой мерой, при равной мере — раньше в порядке `BUMAGI`.
День D бара входа — календарная дата бара, поэтому на часовых и 10-минутных барах правило то же. Выход не меняется.
"""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .shirota import BUMAGI

SUTKI = 86400 * 10 ** 9      # как `vnutridnevnye.SUTKI` (модуль подключается в `vnutridnevnye`, поэтому свой)
STORONY = ("verh", "niz")
MNOZHITEL = {"VTBR": 5000.0}       # цена в данных ×5000 (DANNYE.md, раздел 6): оборот в рублях = закрытие × объём / 5000 — пока объём в старых акциях
KONSOLIDACIYA_VTBR = "2024-07-15"  # начало торгов консолидированными акциями ВТБ 5000:1: с этой даты объём в новых акциях, делитель не нужен. Требует подтверждения фактом (первичный источник; сеть не использовалась)
KONSOLIDACIYA_NS = np.datetime64(KONSOLIDACIYA_VTBR, "ns").astype(np.int64)


@dataclass(frozen=True)
class Oborot:
    okno: int
    n: int
    storona: str


DOPUSTIMO = {
    "otbor.oborot.okno": "целое 60..500 (или весь блок null; K38) — окно прошлых дневных баров бумаги для медианы оборота (закрытие без поправки × объём, в рублях); день D в окно не входит",
    "otbor.oborot.n": "целое 1..16 — число бумаг, которым разрешён вход: ранг среди 17 бумаг с определённой мерой (нет полного окна — бумага не допущена); при равной мере раньше в порядке 17 бумаг",
    "otbor.oborot.storona": "verh — рангу 1…n (наибольший оборот) | niz — n бумагам с наименьшим оборотом",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `otbor.oborot`; v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = p.otbor.oborot
    if o is None:
        return
    d = f"{imya}.otbor.oborot"
    v(60 <= o.okno <= 500, f"{d}.okno: {o.okno} вне 60..500")
    v(1 <= o.n <= 16, f"{d}.n: {o.n} вне 1..16")
    v(o.storona in STORONY, f"{d}.storona: {o.storona!r} не из {STORONY}")
    v(p.otbor.n_sil is None and p.otbor.pribylnost is None, f"{d}: несовместимо с otbor.n_sil и otbor.pribylnost")
    v(p.rang is None and p.razryv_div is None and p.nochnoj is None and p.impuls is None and p.lozhnyj_proboj is None,
      f"{d}: при блоках rang, razryv_div, nochnoj, impuls, lozhnyj_proboj не определено (только дневной движок и razryv_otkr)")


def _mediany(ryad, okno, k):
    """Медиана оборота (закрытие без поправки × объём / k) по `okno` барам перед каждым баром ряда; строка n — перед несуществующим следующим баром (для дня позже конца ряда).
    k — делитель для баров до консолидации (`KONSOLIDACIYA_VTBR`), на барах с даты консолидации делителя нет (объём в новых акциях).
    NaN — нет окна или объём не определён."""
    kb = np.where(ryad.t < KONSOLIDACIYA_NS, k, 1.0) if k != 1.0 else 1.0
    x = np.r_[ryad.craw * ryad.v / kb, np.nan]
    w = np.full((len(x), okno), np.nan)
    if len(x) > okno:
        w[okno:] = sliding_window_view(x, okno)[:len(x) - okno]            # строка j — x[j−okno:j]
    return np.median(w, axis=1)


def mera_dnej(ist, p, den, dni):
    """(len(dni), 17) мера оборота на каждый календарный день из `dni` (целые сутки): NaN — бумаги нет в источнике, нет полного окна или нет объёма."""
    o = p.otbor.oborot
    est = set(ist.tikery("1d", den))
    out = np.full((len(dni), len(BUMAGI)), np.nan)
    for i, t in enumerate(BUMAGI):
        if t not in est:
            continue
        r = ist.ryad("1d", p.sessii, t, False, den)
        if r.n == 0:
            continue
        k = MNOZHITEL.get(t, 1.0)
        med = r.kesh(("oborot", o.okno, k), lambda: _mediany(r, o.okno, k))
        out[:, i] = med[np.searchsorted(r.t // SUTKI, dni, side="left")]
    return out


def dopusk_dnej(mera, o):
    """(len(dni), 17) bool: вход разрешён бумаге в день. Ранг по убыванию меры (`verh`) либо по возрастанию (`niz`); NaN — не допущена."""
    znak = -1.0 if o.storona == "verh" else 1.0
    kl = np.where(np.isfinite(mera), znak * mera, np.inf)
    rang = np.argsort(np.argsort(kl, axis=1, kind="stable"), axis=1, kind="stable")
    return np.isfinite(mera) & (rang < o.n)


def maska(ist, p, tiker, t_bary, den):
    """bool по барам ряда (времена `t_bary`, ns): допуск входа бумаги `tiker` по обороту; бумага вне 17 — не допущена."""
    dni_b = np.asarray(t_bary) // SUTKI
    dni = np.unique(dni_b)
    if tiker not in BUMAGI:
        return np.zeros(len(dni_b), dtype=bool)
    ok = dopusk_dnej(mera_dnej(ist, p, den, dni), p.otbor.oborot)[:, BUMAGI.index(tiker)]
    return ok[np.searchsorted(dni, dni_b)]


def k_maske(ist, p, tikery, t_bary, dop, den):
    """Допуск входов `dop` (список bool-массивов по бумагам) с учётом `otbor.oborot`; null — `dop` без изменений. t_bary — времена баров каждой бумаги."""
    if p.otbor.oborot is None:
        return dop
    return [d & maska(ist, p, t, tb, den) for t, tb, d in zip(tikery, t_bary, dop)]
