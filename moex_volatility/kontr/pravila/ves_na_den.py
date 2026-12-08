"""K56: поле `ves.na_den` — бюджет дня: вес каждой сделки дня D = min(c, B / n), n — число сделок стратегии, открытых в день D (по всем бумагам, после всех отборов, включая `zapas_do_celi`).

Контракт — `KARTOCHKA_39.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K56».
Вес — в тех же единицах, что `ves.mnozhitel` (доля 1/17 капитала на единицу); шестой элемент сделки, дальше счёт прежний (`vnutridnevnye.raschet`: позиция, доход, комиссия, столбцы сделок).
n известно в момент входа: все сделки дня открываются на открытии (закрытие t) либо на втором баре (следующий бар) и закрываются в тот же день. Подсчёт и назначение весов — `ves_dnya.py`.
"""
import math
from dataclasses import dataclass

from . import obshchee_k53 as ob

RUKAVOV = 17
DOPUSTIMO = {
    "ves.na_den.byudzhet": "число > 0, не больше 17 (K56; блок na_den — оба ключа обязательны; только при блоке razryv_otkr; ves.mnozhitel вместе с na_den — ошибка (допустимо только опущенный = 1); "
                           "несовместимо с ves.po_sile, ves.storony, ves.posle, razryv_otkr.cel2, dolya_oborota и прочими необязательными полями блока (как у sila = atr); с porog_storon, zapret_korotkih, ili, "
                           "zapas_do_celi, maks_signalov совместимо) — бюджет дня B в единицах ves.mnozhitel (доля 1/17 капитала): вес каждой сделки дня = min(predel, B / n), n — число сделок стратегии "
                           "в день D по всем бумагам после всех отборов",
    "ves.na_den.predel": "число > 0, не больше byudzhet (K56) — предел веса одной сделки c (в тех же единицах)",
}


@dataclass(frozen=True)
class NaDen:
    byudzhet: float         # без умолчаний: пропущенный ключ — ошибка загрузки
    predel: float


def proverit(p, imya, v):
    """Ошибки загрузки `ves.na_den` ≠ null (вызов из `ves.proverit`); v(условие, сообщение) бросает VariantOshibka."""
    r, d, b = p.ves, f"{imya}.ves.na_den", p.razryv_otkr
    nd = r.na_den
    v(all(math.isfinite(x) and x > 0 for x in (nd.byudzhet, nd.predel)), f"{d}: {nd!r} (оба значения — числа > 0)")
    v(nd.byudzhet <= RUKAVOV * (1 + 1e-12), f"{d}.byudzhet: {nd.byudzhet!r} > {RUKAVOV} (сумма позиций больше 100 % капитала)")
    v(nd.predel <= nd.byudzhet, f"{d}.predel: {nd.predel!r} > byudzhet = {nd.byudzhet!r}")
    v(r.mnozhitel == 1.0, f"{imya}.ves.mnozhitel: {r.mnozhitel!r} (вместе с na_den не определён)")
    v(r.po_sile is None and r.storony is None and r.posle is None, f"{d}: при ves.po_sile, ves.storony, ves.posle не определено")
    v(b is not None, f"{d}: только при блоке razryv_otkr")
    if b is None:
        return
    ob.obshchie(p, b, d, v, "ves.na_den")
    v(b.cel2 is None and b.dolya_oborota is None, f"{d}: при razryv_otkr.cel2, dolya_oborota не определено")


def vesa(nd, chislo):
    """{день: вес сделки} по {день: число сделок дня n}: min(predel, byudzhet / n)."""
    return {k: min(nd.predel, nd.byudzhet / n) for k, n in chislo.items()}
