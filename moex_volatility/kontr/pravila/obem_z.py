"""K35: поле `dop.obem_z` — дополнительное условие входа дневного движка по z объёма бара (объёмная кульминация), как `dop.cena_z` (K21).

Контракт — `KARTOCHKA_22.md`, «Поле `dop.obem_z`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K35». v_t = ln(объём бара t в штуках) на барах `tf_signala`;
z_t = (v_t − среднее v по `okno` барам t−`okno`…t−1) / σ (ddof = 1) тех же баров; бар t в окно не входит. Условие добавляется к условию базы и фильтрам; выход не меняется.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ObemZ:
    okno: int
    porog: float


DOPUSTIMO = {
    "dop.obem_z.okno": "целое 5..250 (или весь блок null) — окно прошлых баров tf_signala для среднего и σ ln объёма; бар t в окно не входит (K35)",
    "dop.obem_z.porog": "число > 0 — вход (любой стороны) разрешён при z объёма ≥ порога; нет окна, объём 0 (у бара или в окне) или σ = 0 — вход закрыт (K35)",
}


def proverit(p, imya, v):
    """Допуски `dop.obem_z`; v(условие, сообщение) бросает VariantOshibka."""
    o = p.dop.obem_z
    if o is not None:
        v(5 <= o.okno <= 250, f"{imya}.dop.obem_z.okno: {o.okno} вне 5..250")
        v(math.isfinite(o.porog) and o.porog > 0, f"{imya}.dop.obem_z.porog: {o.porog!r}")


def z_ryad(v, okno):
    """z объёма по барам: NaN — нет `okno` прошлых баров, объём бара или какого-либо бара окна ≤ 0, σ = 0 (размах окна 0, без допуска на шум)."""
    lv = np.full(len(v), np.nan)
    lv[v > 0] = np.log(v[v > 0])
    r = pd.Series(lv).rolling(okno)
    m, sd, mx, mn = (x.shift(1).values for x in (r.mean(), r.std(ddof=1), r.max(), r.min()))
    return (lv - m) / np.where(mx == mn, np.nan, sd)


def uslovie(v, o):
    """Вход разрешён (по барам): z объёма ≥ порога; NaN — закрыт."""
    with np.errstate(invalid="ignore"):
        return z_ryad(v, o.okno) >= o.porog
