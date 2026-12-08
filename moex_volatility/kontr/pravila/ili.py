"""K46: поле `razryv_otkr.ili` — второе условие входа того же блока: сигнал дня, если выполнено основное условие ИЛИ условие `ili`.

Контракт — `KARTOCHKA_30.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K46».
Каждое условие считается по своим `sila`, `okno`, `porog` (допустимы `z`, `polosa_doh`); объединение — до `maks_signalov`; сторона — по знаку разрыва g = O / C(D−1) − 1
(g < 0 — длинная, g > 0 — короткая, g = 0 — сделки нет).
"""
import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from . import obshchee_k53 as ob53, storony as st

SILY = ("z", "polosa_doh")
DOPUSTIMO = {
    "razryv_otkr.ili.porog_storon.dlinnye": "число > 0 (K53; только при razryv_otkr.porog_storon; блок — оба ключа обязательны) — порог покупки условия ili; без блока — порог покупки блока porog_storon (общие пороги)",
    "razryv_otkr.ili.porog_storon.korotkie": "число > 0 (K53) — порог продажи условия ili",
    "razryv_otkr.ili.sila": "z | polosa_doh (K46) — оценка второго условия входа (те же определения, что у `razryv_otkr.sila`); основное `sila` тоже только z либо polosa_doh",
    "razryv_otkr.ili.okno": "целое 5..250 (K46) — окно второго условия, дней",
    "razryv_otkr.ili.porog": "число > 0 (K46) — порог (z) либо k полосы (polosa_doh) второго условия",
}


@dataclass(frozen=True)
class Ili:
    sila: str = "z"
    okno: int = 20
    porog: float = 2.0
    porog_storon: Optional[st.PorogStoron] = None      # K53: null | {dlinnye, korotkie} — пороги сторон условия `ili` при `porog_storon` блока (null — общие пороги; в хэш при null не входит)


def proverit(r, d, v):
    """Ошибки загрузки `ili` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    i = r.ili
    if i is None:
        return
    v(i.sila in SILY and r.sila in SILY + ob53.NOVYE_SILY, f"{d}.ili: sila второго условия только z или polosa_doh, основного — z, polosa_doh, atr, z_mad, polosa_mad (основное {r.sila!r}, ili {i.sila!r})")      # K53: основное + atr, z_mad, polosa_mad
    if i.porog_storon is not None:
        v(r.porog_storon is not None, f"{d}.ili.porog_storon: нужен razryv_otkr.porog_storon")
        v(all(math.isfinite(x) and x > 0 for x in (i.porog_storon.dlinnye, i.porog_storon.korotkie)), f"{d}.ili.porog_storon: {i.porog_storon!r} (оба порога — числа > 0)")
    v(5 <= i.okno <= 250, f"{d}.ili.okno: {i.okno} вне 5..250")
    v(math.isfinite(i.porog) and i.porog > 0, f"{d}.ili.porog: {i.porog!r}")
    v(r.podtverzhdenie is None and r.stop is None and r.otn_10 is None and r.obem_otkr is None,
      f"{d}.ili: при podtverzhdenie, stop, otn_10, obem_otkr не определено")
    v(r.maks is None, f"{d}.ili: при maks не определено")


def signal(signal_odno, vh, d, r, ind):
    """(длинная, короткая) по дням: объединение основного условия и `ili`. signal_odno(vh, d, r, ind) — оценка одного условия (`razryv_otkr.signal` для r без `ili`)."""
    a = signal_odno(vh, d, replace(r, ili=None), ind)
    b = signal_odno(vh, d, replace(r, sila=r.ili.sila, okno=r.ili.okno, porog=r.ili.porog, ili=None), ind)
    est = a[0] | a[1] | b[0] | b[1]
    with np.errstate(invalid="ignore"):
        g = vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0
        return est & (g < 0), est & (g > 0)
