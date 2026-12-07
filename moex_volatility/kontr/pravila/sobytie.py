"""K37: поле `dop.sobytie` — дополнительное условие входа дневного движка: вход закрыт в окне дивидендной отсечки бумаги.

Контракт — `KARTOCHKA_24.md`, «`dop.sobytie`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K37». Дата отсечки — из таблицы дивидендов источника (`ist.sobytiya`, из `dividendy.csv`;
выплаты известны заранее — `DIVIDENDY.md`). Бар отсечки g — первый бар ряда `tf_signala` строго позже последнего дня с дивидендом (`dividendy.bar_otsechki`).
Бар t закрыт (обе стороны), если g − `do` ≤ t ≤ g + `posle` (границы и сам бар отсечки входят; счёт — в барах ряда бумаги). Отсечки вне ряда (g = 0 или нет бара g) не используются. Выход не меняется.
"""
from dataclasses import dataclass

import numpy as np

from . import dividendy


@dataclass(frozen=True)
class Sobytie:
    do: int
    posle: int


DOPUSTIMO = {
    "dop.sobytie.do": "целое 0..20 (или весь блок null) — вход закрыт на столько баров tf_signala до бара дивидендной отсечки (включительно) (K37)",
    "dop.sobytie.posle": "целое 0..20 — вход закрыт на столько баров после бара отсечки (включительно); сам бар отсечки входит в окно всегда (K37)",
}


def proverit(p, imya, v):
    """Допуски `dop.sobytie`; v(условие, сообщение) бросает VariantOshibka."""
    o = p.dop.sobytie
    if o is None:
        return
    d = f"{imya}.dop.sobytie"
    v(0 <= o.do <= 20, f"{d}.do: {o.do} вне 0..20")
    v(0 <= o.posle <= 20, f"{d}.posle: {o.posle} вне 0..20")
    v(p.tf_signala != "1w", f"{d}: tf_signala 1w не определён")
    v(p.rang is None, f"{d}: несовместимо с rang")


def okno(dni, sobytiya, o):
    """bool по барам ряда: бар в окне отсечки. dni — даты баров (datetime64[D]), sobytiya — [(последний день с дивидендом, дивиденд)]."""
    n = len(dni)
    v = np.zeros(n, dtype=bool)
    for lc, _ in sobytiya:
        g = dividendy.bar_otsechki(dni, lc)
        if 0 < g < n:
            v[max(0, g - o.do):g + o.posle + 1] = True
    return v


def uslovie(ist, sg, tiker, o):
    """(длинная, короткая) разрешены по барам `sg`: вне окна отсечки. Нужен источник с таблицей дивидендов."""
    if ist is None:
        raise ValueError("dop.sobytie требует источник с таблицей дивидендов")
    zakryt = okno(sg.t.astype("datetime64[ns]").astype("datetime64[D]"), ist.sobytiya(tiker), o)
    return ~zakryt, ~zakryt
