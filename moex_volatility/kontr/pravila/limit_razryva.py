"""K47: поле `razryv_otkr.limit` — лимитный вход при продолжении разрыва.

Контракт — `KARTOCHKA_31.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K47».
g = O / C(D−1) − 1, O — открытие первого бара дня D. Покупка (сигнал длинный): L = O·(1 − δ·|g|); продажа: L = O·(1 + δ·|g|). Заявка стоит с бара w0 (e = 0, «закрытие t» —
первый бар дня; e = 1, «следующий бар» — второй бар), `srok` баров (`null` — до выхода по времени / последнего бара дня). Исполнение — в первом баре окна, где low ≤ L (high ≥ L):
по L, а если бар открылся не хуже L (open ≤ L у покупки, ≥ L у продажи) — по открытию бара. Не исполнилась — сделки нет (и комиссии).
Цель U: в баре входа она засчитывается, только если бар закрылся за целью (close ≥ U у покупки) — выход по U; иначе цель — с бара после бара входа (невыгодный порядок внутри бара).
"""
import math
from dataclasses import dataclass
from typing import Optional

DOPUSTIMO = {
    "razryv_otkr.limit.dolya": "число > 0 (K47; несовместимо с podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, sila = vchera_*, otnositelno_indeksa; sila только z или polosa_doh) — лимитная цена "
                               "L = O·(1 − dolya·|g|) у покупки, O·(1 + dolya·|g|) у продажи, g = O / C(D−1) − 1",
    "razryv_otkr.limit.srok": "целое ≥ 1 или null (K47) — число 10-минутных баров, в течение которых стоит заявка, от первого бара, где её можно выставить (e = 0 — первый бар дня, e = 1 — второй); "
                              "null — до выхода по времени (последнего бара дня); не исполнилась — сделки нет",
}


@dataclass(frozen=True)
class Limit:
    dolya: float = 0.25
    srok: Optional[int] = None


def proverit(r, d, v):
    """Ошибки загрузки `limit` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    lm = r.limit
    if lm is None:
        return
    v(math.isfinite(lm.dolya) and lm.dolya > 0, f"{d}.limit.dolya: {lm.dolya!r} (нужно число > 0)")
    v(lm.srok is None or lm.srok >= 1, f"{d}.limit.srok: {lm.srok!r} (целое ≥ 1 либо null)")
    v(r.sila in ("z", "polosa_doh"), f"{d}.limit: sila только z или polosa_doh")
    v(r.podtverzhdenie is None and r.stop is None and r.otn_10 is None and r.obem_otkr is None and r.vchera is None and r.vchera_sigma is None and r.otnositelno_indeksa is None,
      f"{d}.limit: при podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, otnositelno_indeksa не определено")


def cena(lm, o, g, s):
    """Лимитная цена L для стороны s (+1 покупка, −1 продажа)."""
    return o * (1.0 - s * lm.dolya * abs(g))


def vhod(vh, f, x, s, e, lm, L, U):
    """(бар входа, цена входа, цель достигнута в баре входа) либо None — заявка не исполнилась. f — первый бар дня, x — последний бар, в котором позиция может стоять (выход по времени),
    L — лимитная цена, U — уровень цели (None — цели нет)."""
    w0 = f + e
    w1 = x if lm.srok is None else min(x, w0 + lm.srok - 1)
    for b in range(w0, w1 + 1):
        if s * (vh.o[b] - L) <= 0:
            pe = vh.o[b]
        elif (vh.l[b] <= L) if s > 0 else (vh.h[b] >= L):
            pe = L
        else:
            continue
        return b, pe, U is not None and s * (vh.c[b] - U) >= 0
    return None
