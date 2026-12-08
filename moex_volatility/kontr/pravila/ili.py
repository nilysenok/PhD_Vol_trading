"""K46: поле `razryv_otkr.ili` — второе условие входа того же блока: сигнал дня, если выполнено основное условие ИЛИ условие `ili`.

Контракт — `KARTOCHKA_30.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K46».
Каждое условие считается по своим `sila`, `okno`, `porog` (допустимы `z`, `polosa_doh`); объединение — до `maks_signalov`; сторона — по знаку разрыва g = O / C(D−1) − 1
(g < 0 — длинная, g > 0 — короткая, g = 0 — сделки нет).
"""
import math
from dataclasses import dataclass, replace

import numpy as np

SILY = ("z", "polosa_doh")
DOPUSTIMO = {
    "razryv_otkr.ili.sila": "z | polosa_doh (K46) — оценка второго условия входа (те же определения, что у `razryv_otkr.sila`); основное `sila` тоже только z либо polosa_doh",
    "razryv_otkr.ili.okno": "целое 5..250 (K46) — окно второго условия, дней",
    "razryv_otkr.ili.porog": "число > 0 (K46) — порог (z) либо k полосы (polosa_doh) второго условия",
}


@dataclass(frozen=True)
class Ili:
    sila: str = "z"
    okno: int = 20
    porog: float = 2.0


def proverit(r, d, v):
    """Ошибки загрузки `ili` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    i = r.ili
    if i is None:
        return
    v(i.sila in SILY and r.sila in SILY, f"{d}.ili: sila обоих условий только z или polosa_doh (основное {r.sila!r}, ili {i.sila!r})")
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
