"""K28: блок `nochnoj` набора правил — ночной возврат: вход на закрытии дня после дневного падения, выход на открытии следующего дня или в первый час.

Контракт — `KARTOCHKA_16.md`, «Определение нового блока»; принятые прочтения — `DVIZHOK.md`, «Дополнение K28». Бары, дни и расчёт позиций — `vnutridnevnye.py`.
Сигнал дня D: цена решения P (закрытие L(D); при «открытии t+1» — закрытие L₋₁(D), последний бар дня сигналу не виден), C(D−1) и дни ≤ D−1; открытие следующего дня в сигнал не входит.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import vnutridnevnye as vn

SILY = ("z", "polosa")
SILA_SID = {"S1": "z", "S2": "polosa"}
VYHODY = ("otkrytie", "bar")


@dataclass(frozen=True)
class Nochnoj:
    sila: str = "z"
    okno: int = 20
    porog: float = 1.5
    vyhod: str = "otkrytie"
    vyhod_vremya: Optional[str] = None


DOPUSTIMO = {
    "nochnoj.sila": "z (только S1): z = ln(P / C(D−1)) / σ, сигнал z < −porog | polosa (только S2): P ≤ SMA − porog·σ_C по okno значениям (okno − 1 закрытий дней ≤ D−1 и P)",
    "nochnoj.okno":"целое 5..250 — окно σ (дней) или SMA и σ_C (значений)",
    "nochnoj.porog": "число > 0 — S1: порог z; S2: k полосы",
    "nochnoj.vyhod": "otkrytie (по открытию первого бара следующего дня) | bar (по закрытию бара следующего дня с началом vyhod_vremya)",
    "nochnoj.vyhod_vremya": "строка ЧЧ:ММ — начало 10-минутного бара основной сессии ([09:50, 19:00), кратно 10 минутам); обязательна при vyhod = bar, иначе null",
}


def proverit(p, imya, v):
    """Допуски и ошибки загрузки `nochnoj` (контракт 16). v(условие, сообщение) бросает VariantOshibka. p.nochnoj = null — ничего не проверяется."""
    r = p.nochnoj
    if r is None:
        return
    d = f"{imya}.nochnoj"
    vn.oshibki(p, d, v, "nochnoj", dlinnye=True)
    v(r.sila in SILY and (imya not in SILA_SID or r.sila == SILA_SID[imya]), f"{d}.sila: {r.sila!r} (у S1 только z, у S2 только polosa)")
    v(5 <= r.okno <= 250, f"{d}.okno: {r.okno} вне 5..250")
    v(math.isfinite(r.porog) and r.porog > 0, f"{d}.porog: {r.porog!r}")
    v(r.vyhod in VYHODY, f"{d}.vyhod: {r.vyhod!r}")
    v(r.vyhod_vremya is None if r.vyhod == "otkrytie" else vn.vremya(r.vyhod_vremya) is not None, f"{d}.vyhod_vremya: {r.vyhod_vremya!r}")


def signal(vh, d, r, e):
    """bool по дням: сигнал дня D. P — цена решения (e = 0: закрытие L(D); e = 1: закрытие L₋₁(D))."""
    P = vh.c[d.kon] if e == 0 else vh.c[d.kon - 1]
    if r.sila == "z":
        return np.log(P / np.r_[np.nan, d.cl[:-1]]) / vn.sigma_dnej(d.cl, r.okno) < -r.porog
    sma, sd = vn.polosa(d.cl, r.okno - 1, P)
    return P <= sma - r.porog * sd


def vyhod(vh, d, k, r):
    """(бар выхода, цена) в день k: `bar` — закрытие бара с началом vyhod_vremya, иначе последнего бара раньше; нет такого (и при `otkrytie`) — открытие F."""
    if r.vyhod == "bar":
        ix = vn.bar_vremeni(d, k, vn.vremya(r.vyhod_vremya))
        if ix is not None:
            return ix, vh.c[ix]
    return int(d.nach[k]), vh.o[d.nach[k]]


def sdelki(vh, d, dop, r, e, razgon):
    """Сделки одной бумаги: вход по закрытию L(D), выход в день D′ (следующий день бумаги); день D без D′ — позиция до конца ряда не закрывается."""
    out = []
    for k in np.flatnonzero(signal(vh, d, r, e) & (d.baru >= vn.MIN_BAROV)):
        ie = int(d.kon[k])
        if ie - e < razgon or not dop[0][ie - e]:
            continue
        ix, px = vyhod(vh, d, k + 1, r) if k + 1 < d.n else (None, None)
        out.append((ie, vh.c[ie], ix, px, 1))
    return out


def baru(ist, sid, p, es, bumagi, comm, razgon, div, den, pa_pb):
    """(pos, gro, kom, sdel) блока для `pokazateli_schet._baru`."""
    return vn.baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, lambda vh, d, dop, e, rz: sdelki(vh, d, dop, p.nochnoj, e, rz))
