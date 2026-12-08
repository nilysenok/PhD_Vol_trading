"""K56: поле `ves.posle` — вес после исхода: если k последних торговых дней стратегии до D все имели исход `ishod`, вес каждой сделки дня D умножается на q (`koef`).

Контракт — `KARTOCHKA_39.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K56».
Торговый день — календарный день, в который у стратегии открыта хотя бы одна сделка (по любой бумаге, при том же исполнении); дни без сделок пропускаются.
Исход дня — знак суммы результатов сделок дня после комиссии, на единицу веса: `ubytok` — сумма < 0, `pribyl` — сумма > 0; нулевая сумма не равна ни тому, ни другому.
День D в свой исход не входит; сделки внутридневные — исходы прошлых дней известны до открытия D. Вес q — шестой элемент сделки (`ves.mnozhitel` применяется поверх). Подсчёт — `ves_dnya.py`.
"""
import math
from dataclasses import dataclass

from . import obshchee_k53 as ob

ISHODY = ("ubytok", "pribyl")
DOPUSTIMO = {
    "ves.posle.ishod": "ubytok | pribyl (K56; блок posle — три ключа обязательны; только при блоке razryv_otkr с maks_signalov; нужен ves.mnozhitel; несовместимо с ves.po_sile, ves.storony, ves.na_den, "
                       "razryv_otkr.cel2, dolya_oborota и прочими необязательными полями блока (как у sila = atr); с porog_storon, zapret_korotkih, ili, zapas_do_celi совместимо) — исход торгового дня: "
                       "ubytok — сумма результатов сделок дня после комиссии на единицу веса меньше нуля, pribyl — больше нуля (нуль — ни то ни другое)",
    "ves.posle.dnej": "целое 1..250 (K56) — сколько последних торговых дней стратегии до D (дни без сделок пропускаются) должны все иметь исход ishod; торговых дней меньше k — вес не меняется",
    "ves.posle.koef": "число > 0 (K56) — вес каждой сделки дня D умножается на значение; mnozhitel · max(1, koef) · maks_signalov ≤ 17",
}


@dataclass(frozen=True)
class Posle:
    ishod: str              # без умолчаний: пропущенный ключ — ошибка загрузки
    dnej: int
    koef: float


def proverit(p, imya, v, m, rukavov):
    """Ошибки загрузки `ves.posle` ≠ null (вызов из `ves.proverit`; m — `maks_signalov` набора правил, rukavov — 17); v(условие, сообщение) бросает VariantOshibka."""
    r, d, b = p.ves, f"{imya}.ves.posle", p.razryv_otkr
    po = r.posle
    v(po.ishod in ISHODY, f"{d}.ishod: {po.ishod!r} (ubytok либо pribyl)")
    v(1 <= po.dnej <= 250, f"{d}.dnej: {po.dnej!r} вне 1..250")
    v(math.isfinite(po.koef) and po.koef > 0, f"{d}.koef: {po.koef!r} (нужно число > 0)")
    v(math.isfinite(r.mnozhitel) and r.mnozhitel >= 1, f"{imya}.ves.mnozhitel: {r.mnozhitel!r} (при posle нужно число ≥ 1)")
    v(r.po_sile is None and r.storony is None and r.na_den is None, f"{d}: при ves.po_sile, ves.storony, ves.na_den не определено")
    v(b is not None, f"{d}: только при блоке razryv_otkr")
    if b is None:
        return
    ob.obshchie(p, b, d, v, "ves.posle")
    v(b.cel2 is None and b.dolya_oborota is None, f"{d}: при razryv_otkr.cel2, dolya_oborota не определено")
    v(m is not None, f"{d}: нужен razryv_otkr.maks_signalov")
    if m is not None and math.isfinite(po.koef) and math.isfinite(r.mnozhitel):
        itog = r.mnozhitel * max(1.0, po.koef) * m
        v(itog <= rukavov * (1 + 1e-12), f"{d}: mnozhitel · max(1, koef) · maks_signalov = {itog:g} > {rukavov} (сумма позиций больше 100 % капитала)")


def vesa(po, ishody):
    """{день: вес сделки} по {день: сумма результатов сделок дня после комиссии на единицу веса}: koef, если k предыдущих торговых дней (ключи словаря) все с исходом `ishod`, иначе 1."""
    dni, out = sorted(ishody), {}
    for i, k in enumerate(dni):
        pred = dni[i - po.dnej:i] if i >= po.dnej else []
        znak = (lambda x: x < 0) if po.ishod == "ubytok" else (lambda x: x > 0)
        out[k] = po.koef if len(pred) == po.dnej and all(znak(ishody[x]) for x in pred) else 1.0
    return out
