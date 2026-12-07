"""K36: поле `dop.ibs` — дополнительное условие входа дневного движка по положению закрытия в диапазоне бара (IBS), как `dop.obem_z` (K35).

Контракт — `KARTOCHKA_23.md`, «`dop.ibs`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K36». b_t = (C_t − L_t) / (H_t − L_t) по бару t `tf_signala` (цены ряда варианта).
Длинная разрешена при b_t ≤ `porog`, короткая — при b_t ≥ 1 − `porog` (границы включены); H_t = L_t — вход закрыт. Условие добавляется к условию базы и фильтров; выход не меняется.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ibs:
    porog: float


DOPUSTIMO = {
    "dop.ibs.porog": "число 0 < x <= 0,5 (или весь блок null) — длинная разрешена при (C − L) / (H − L) бара ≤ порога, короткая при ≥ 1 − порога; H = L — вход закрыт (K36)",
}


def proverit(p, imya, v):
    """Допуски `dop.ibs`; v(условие, сообщение) бросает VariantOshibka."""
    o = p.dop.ibs
    if o is not None:
        v(math.isfinite(o.porog) and 0 < o.porog <= 0.5, f"{imya}.dop.ibs.porog: {o.porog!r} вне (0; 0,5]")


def ryad(h, l, c):
    """b по барам; NaN — H = L (диапазона нет) или нет цены."""
    shirina = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(shirina > 0, (c - l) / shirina, np.nan)


def uslovie(sg, o):
    """(длинная, короткая) разрешены по барам `sg`; NaN — закрыты."""
    b = ryad(sg.h, sg.l, sg.c)
    with np.errstate(invalid="ignore"):
        return b <= o.porog, b >= 1.0 - o.porog
