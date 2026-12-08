"""K50: поля `razryv_otkr.maks_signalov_storony` (одиночность по стороне) и `razryv_otkr.cel_storon` (цель по сторонам); общие ошибки загрузки трёх полей круга 34 (вместе с `povtor`).

Контракт — `KARTOCHKA_34.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K50».
`maks_signalov_storony` n: в день D сделка стороны исполняется, если число бумаг из 17 с сигналом ТОЙ ЖЕ стороны (после порогов сторон и `ili`, до остальных отборов) не больше n.
`cel_storon`: меняется только число `cel` по стороне сделки (покупка — `dlinnye`, продажа — `korotkie`); определение уровня цели блока — прежнее.
Модуль не импортируется из `vnutridnevnye` (счёт получает `signal` и `napravleniya` из `razryv_otkr` аргументами).
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import vnutridnevnye as vn
from .shirota import BUMAGI

DOPUSTIMO = {
    "razryv_otkr.maks_signalov_storony": "null или целое ≥ 1 (K50; заменяет maks_signalov — оба сразу ошибка; несовместимо с cel_storon, povtor, vtoroj_den, uderzhanie_dnej, limit, podtverzhdenie, stop, sila = diapazon, ves.po_sile) — "
                                         "в день, когда число бумаг из 17 с сигналом той же стороны (после порогов сторон и ili, до остальных отборов) больше значения, сделок этой стороны нет ни по одной бумаге; "
                                         "с ves.mnozhitel: mnozhitel · 2 · значение ≤ 17",
    "razryv_otkr.cel_storon.dlinnye": "число (0, 1] (K50; блок cel_storon; cel блока обязателен, при cel_storon не используется; несовместимо с maks_signalov_storony, povtor, vtoroj_den, uderzhanie_dnej, limit, podtverzhdenie, "
                                      "stop, sila = diapazon, ves.po_sile) — cel для покупок (длинная сторона)",
    "razryv_otkr.cel_storon.korotkie": "число (0, 1] (K50; условия те же) — cel для продаж (короткая сторона)",
}
INCOMPAT = ("vtoroj_den", "uderzhanie_dnej", "limit", "podtverzhdenie", "stop")


@dataclass(frozen=True)
class CelStoron:
    dlinnye: float          # без умолчаний: пропущенный ключ — ошибка загрузки
    korotkie: float


def proverit(r, d, v, p):
    """Ошибки загрузки `maks_signalov_storony`, `cel_storon`, `povtor` блока r (d — путь для сообщений; p — набор правил); v(условие, сообщение) бросает VariantOshibka. Все три null — ничего не проверяется."""
    n, cs = r.maks_signalov_storony, r.cel_storon
    if n is None and cs is None and r.povtor is None:
        return
    v(sum(x is not None for x in (n, cs, r.povtor)) == 1, f"{d}: maks_signalov_storony, cel_storon, povtor вместе не определены")
    v(all(getattr(r, k) is None for k in INCOMPAT) and r.sila != "diapazon",
      f"{d}: maks_signalov_storony, cel_storon, povtor при {', '.join(INCOMPAT)}, sila = diapazon не определены")
    v(p.ves is None or p.ves.po_sile is None, f"{d}: maks_signalov_storony, cel_storon, povtor при ves.po_sile не определены")
    if n is not None:
        v(type(n) is int and n >= 1, f"{d}.maks_signalov_storony: {n!r} (нужно целое ≥ 1)")
        v(r.maks_signalov is None, f"{d}.maks_signalov_storony: заменяет maks_signalov (оба сразу не определены)")
    if cs is not None:
        v(all(math.isfinite(x) and 0 < x <= 1 for x in (cs.dlinnye, cs.korotkie)), f"{d}.cel_storon: {cs!r} (оба числа в (0, 1])")
        v(r.cel is not None, f"{d}.cel_storon: нужна цель cel (при cel_storon не используется)")


def cel(r, s):
    """`cel` по стороне s (+1 — покупка, −1 — продажа): `cel_storon` либо `cel` блока."""
    return r.cel if r.cel_storon is None else (r.cel_storon.dlinnye if s > 0 else r.cel_storon.korotkie)


def po_storonam(r):
    """{+1: блок для покупок, −1: блок для продаж}: `cel` блока заменён целью стороны (без `cel_storon` — тот же блок)."""
    return {1: r, -1: r} if r.cel_storon is None else {1: replace(r, cel=cel(r, 1)), -1: replace(r, cel=cel(r, -1))}


def chislo(signal, napravleniya, ist, p, div, den, ind):
    """{календарный день: [бумаг с длинным сигналом, бумаг с коротким сигналом]} по 17 бумагам источника: после порогов сторон и `ili` (внутри `signal`) и `napravleniya`, до остальных отборов;
    день короче `MIN_BAROV` баров сигнала не даёт. Общий счёт: результат не зависит от порядка бумаг. signal(vh, d, r, ind), napravleniya(p, dl, kr) — из `razryv_otkr`."""
    est, out = set(ist.tikery(p.tf_vhoda, den)), {}
    for t in (b for b in BUMAGI if b in est):
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d = vn.Dni(vh)
        for i, a in enumerate(napravleniya(p, *signal(vh, d, p.razryv_otkr, ind))):
            for x in vh.t[d.nach[a & (d.baru >= vn.MIN_BAROV)]] // vn.SUTKI:
                out.setdefault(int(x), [0, 0])[i] += 1
    return out


def maska(vh, d, chislo_dnej, n):
    """(длинная, короткая) по дням ряда: число сигналов той же стороны за календарный день ≤ n (граница включена)."""
    dni = vh.t[d.nach] // vn.SUTKI
    return tuple(np.array([chislo_dnej.get(int(x), (0, 0))[i] <= n for x in dni], dtype=bool) for i in (0, 1))
