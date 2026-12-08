"""K53: поле `razryv_otkr.za_diapazon` — «чистый» разрыв: открытие за пределами вчерашнего диапазона.

Контракт — `KARTOCHKA_36.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K53».
Дневной бар D−1 — бары основной сессии предыдущего дня бумаги (H — наибольший high, L — наименьший low; цены варианта, при `dividendy` скорректированные назад).
Продажа — только если O(D) > H(D−1); покупка — только если O(D) < L(D−1) (строго). `obe` — условие для обеих сторон; `dlinnye` — только для покупок (продажи без условия).
Отбор — после `maks_signalov` (счёт сигналов дня условие не видит). Известно на открытии дня D.
"""
import numpy as np

from . import obshchee_k53 as ob

VIDY = ("obe", "dlinnye")
DOPUSTIMO = {
    "razryv_otkr.za_diapazon": "null | obe | dlinnye (K53; допуски — как у razryv_otkr.sila = atr) — продажа только если O(D) > H(D−1), покупка только если O(D) < L(D−1), H и L — дневной бар D−1 основной сессии "
                               "(скорректированные цены); obe — обе стороны, dlinnye — только покупки; строго; отбор после maks_signalov",
}


def proverit(p, r, d, v):
    """Ошибки загрузки `za_diapazon` блока r набора правил p (d — путь для сообщений); null — ничего не проверяется."""
    if r.za_diapazon is None:
        return
    v(r.za_diapazon in VIDY, f"{d}.za_diapazon: {r.za_diapazon!r} (obe либо dlinnye)")
    ob.obshchie(p, r, d, v, "za_diapazon")


def otbor(vh, d, vid, dl, kr):
    """(длинная, короткая) с условием «за вчерашним диапазоном»; vid — `obe` | `dlinnye`. NaN (нет дня D−1) — сигнала нет."""
    if d.n == 0:
        return dl, kr
    H = np.r_[np.nan, np.maximum.reduceat(vh.h, d.nach)[:-1]]
    L = np.r_[np.nan, np.minimum.reduceat(vh.l, d.nach)[:-1]]
    O = vh.o[d.nach]
    with np.errstate(invalid="ignore"):
        return dl & (O < L), (kr & (O > H)) if vid == "obe" else kr
