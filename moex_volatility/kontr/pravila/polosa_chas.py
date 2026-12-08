"""K54: блок `polosa_chas` набора правил — одиночный выход цены бумаги за полосу на часовом баре: вход против выхода на закрытии часового бара, выход по цели либо по закрытию дня.

Контракт — `KARTOCHKA_37.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K54». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Часовой бар — шесть 10-минутных баров основной сессии с началом hh:00 … hh:50 (первый — 10:00); неполный час в ряд часовых баров не входит и сигнала не даёт.
Ряд часовых закрытий бумаги сквозной через дни; текущий бар в окно не входит. Позиция через ночь не переносится.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import obshchee_k54 as ob, razryv_otkr as ro, shok, storony as st, vnutridnevnye as vn, zapret_korotkih as zk

NACHALO_CHASA = 10 * 60                     # первый часовой бар дня — 10:00


@dataclass(frozen=True)
class PolosaChas:
    porog_storon: st.PorogStoron            # без умолчания: пропущенный ключ — ошибка загрузки
    cel: float
    sila: str = "z"
    okno: int = 40
    s: str = "10:00"
    po: str = "16:00"
    maks_signalov: Optional[int] = None
    zapret_korotkih: Optional[bool] = None


DOPUSTIMO = {
    "polosa_chas.sila": "z (только S1): r_h = C_h / C_prev − 1 — доходность часового бара (C_prev — закрытие предыдущего часового бара того же дня, у первого бара дня — открытие дня), σ_r (ddof = 1) по okno последним определённым r_h "
                        "до текущего бара; покупка при r_h ≤ −k·σ_r, продажа при r_h ≥ k·σ_r | polosa (только S2): m и σ (ddof = 1) по okno последним часовым закрытиям до текущего бара (сквозное окно); "
                        "покупка при C_h < m − k·σ, продажа при C_h > m + k·σ; нулевой σ — сигнала нет; k — порог стороны (`porog_storon`)",
    "polosa_chas.okno": "целое 5..2000 — окно, часовых баров (полных часов основной сессии, из прошлых дней тоже)",
    "polosa_chas.porog_storon.dlinnye": "число > 0 (K54; блок porog_storon — оба ключа обязательны) — k покупки",
    "polosa_chas.porog_storon.korotkie": "число > 0 (K54) — k продажи",
    "polosa_chas.cel": "число (0, 1] — доля возврата: U = C_h + cel·(m − C_h) (polosa) либо U = C_h + cel·(C_prev − C_h) (z); цель — с бара после бара входа (K28), бар открылся за целью — выход по открытию; иначе выход по закрытию дня",
    "polosa_chas.s": "строка ЧЧ:00 — начало первого часового бара сигнала (10:00 … 18:00)",
    "polosa_chas.po": "строка ЧЧ:00 — начало последнего часового бара сигнала (включительно), не раньше `s`",
    "polosa_chas.maks_signalov": "null или целое ≥ 1 — сигнал исполняется, если число бумаг из 17 с сигналом этой стратегии (любой стороны) на том же часовом баре не больше значения",
    "polosa_chas.zapret_korotkih": "null или true — в календарные дни запрета коротких продаж (`fakty/zapret_korotkih_prodazh.csv`) короткая сделка не открывается; хэш файла фактов входит в хэш варианта",
}


def proverit(p, imya, v):
    """Ошибки загрузки `polosa_chas` (контракт 37). v(условие, сообщение) бросает VariantOshibka. p.polosa_chas = null — ничего не проверяется."""
    r = p.polosa_chas
    if r is None:
        return
    ob.proverit(p, imya, v, "polosa_chas")
    d = f"{imya}.polosa_chas"
    v(5 <= r.okno <= 2000, f"{d}.okno: {r.okno} вне 5..2000")
    v(math.isfinite(r.cel) and 0 < r.cel <= 1, f"{d}.cel: {r.cel!r} вне (0, 1]")
    a, b = vn.vremya(r.s), vn.vremya(r.po)
    v(a is not None and b is not None and a % 60 == 0 and b % 60 == 0 and NACHALO_CHASA <= a <= b <= 18 * 60, f"{d}.s, po: {r.s!r}, {r.po!r} (начала часов ЧЧ:00 в 10:00 … 18:00, s ≤ po)")


class Chasy:
    """Часовые бары ряда vh: b[j] — последний 10-минутный бар часа j, den[j] — номер дня, chas[j] — час начала, c[j] — закрытие. Только полные часы (шесть баров)."""

    def __init__(self, vh, d):
        mn = d.minuty
        den = np.repeat(np.arange(d.n), d.baru)
        idx = np.flatnonzero(mn >= NACHALO_CHASA)
        k = den[idx] * 24 + mn[idx] // 60
        nach = np.r_[0, np.flatnonzero(np.diff(k)) + 1].astype(np.int64) if len(k) else np.zeros(0, dtype=np.int64)
        kon = np.r_[nach[1:] - 1, len(k) - 1].astype(np.int64) if len(k) else nach
        self.b = idx[kon][(kon - nach + 1) == 6]
        self.den, self.chas, self.c = den[self.b], mn[self.b] // 60, vh.c[self.b]


def baza_z(vh, d, ch):
    """C_prev каждого часа: закрытие предыдущего часового бара того же дня (час на единицу раньше), у первого часа дня (10:00) — открытие дня; иначе NaN."""
    prev = np.r_[np.nan, ch.c[:-1]]
    sosed = np.r_[False, (ch.den[1:] == ch.den[:-1]) & (ch.chas[1:] == ch.chas[:-1] + 1)]
    return np.where(sosed, prev, np.where(ch.chas == NACHALO_CHASA // 60, vh.o[d.nach[ch.den]] if len(ch.den) else np.nan, np.nan))


def signal(vh, d, r):
    """(Chasy, длинная, короткая, база цели) по часам: сигнал часа — по часовым барам ≤ него; только часы с началом в [s, po] и не заканчивающиеся последним баром дня. База цели: m (polosa) либо C_prev (z)."""
    ch = Chasy(vh, d)
    ps = r.porog_storon
    ok = (ch.chas * 60 >= vn.vremya(r.s)) & (ch.chas * 60 <= vn.vremya(r.po))
    if len(ch.b):
        ok &= ch.b < d.kon[ch.den]
    with np.errstate(invalid="ignore", divide="ignore"):
        if r.sila == "z":
            baza = baza_z(vh, d, ch)
            x = ch.c / baza - 1.0
            opr = np.flatnonzero(np.isfinite(x))
            sd = np.full(len(x), np.nan)
            sd[opr] = shok.okno_stat(x[opr], r.okno)[1]               # σ по okno последним определённым r_h до текущего (текущий не входит)
            return ch, (x <= -ps.dlinnye * sd) & ok, (x >= ps.korotkie * sd) & ok, baza
        sma, sd = shok.okno_stat(ch.c, r.okno)
        return ch, (ch.c < sma - ps.dlinnye * sd) & ok, (ch.c > sma + ps.korotkie * sd) & ok, sma


def chislo_signalov(ist, p, div, den):
    """{время последнего 10-минутного бара часа (ns): число бумаг из 17 с сигналом этой же стратегии на этом часовом баре} (`obshchee_k54.schitat`)."""
    def sig(vh, d):
        ch, dl, kr, _ = signal(vh, d, p.polosa_chas)
        return vh.t[ch.b[dl]], vh.t[ch.b[kr]]
    return ob.schitat(ist, p, div, den, sig)


def sdelki(vh, d, dop, p, e, razgon, chislo=None):
    """Сделки одной бумаги: вход (e = 0: по закрытию последнего бара часа b; e = 1: по открытию бара b + 1), выход — по цели (`razryv_otkr.urovni`: с бара после бара входа при e = 0, с бара входа при e = 1),
    иначе по закрытию дня. Пока позиция открыта (до бара выхода включительно), новые сигналы бумаги пропускаются. chislo — результат `chislo_signalov`."""
    r = p.polosa_chas
    ch, dl, kr, baza = signal(vh, d, r)
    kr = kr & (p.napravleniya != "dlinnye")
    if r.zapret_korotkih:
        kr = kr & zk.maska(vh, d)[ch.den]
    if r.maks_signalov is not None and chislo is None:
        raise ValueError("polosa_chas.maks_signalov требует число сигналов часа (chislo_signalov)")
    out, zanyat = [], -1
    for j in np.flatnonzero(dl | kr).tolist():
        b, s = int(ch.b[j]), (1 if dl[j] else -1)
        if b <= zanyat or b < razgon or not dop[0 if s > 0 else 1][b] or (r.maks_signalov is not None and chislo.get(int(vh.t[b]), 0) > r.maks_signalov):
            continue
        ie, l = b + e, int(d.kon[ch.den[j]])
        U = ch.c[j] + r.cel * (baza[j] - ch.c[j])
        ix, px = ro.urovni(vh, ie, l, s, U, None, 1 - e) or (l, vh.c[l])
        out.append((ie, vh.o[ie] if e else vh.c[b], ix, px, s))
        zanyat = ix
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    chislo = chislo_signalov(ist, p, div, den) if p.polosa_chas.maks_signalov is not None else None
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p, e, rz, chislo))
