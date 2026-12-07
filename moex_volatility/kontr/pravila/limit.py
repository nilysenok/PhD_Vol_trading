"""K37: поле `vhod_limit` набора правил — лимитный вход дневного автомата: заявка по цене Z = C_t − x·ATR_t (короткая: C_t + x·ATR_t) вместо входа по рынку.

Контракт — `KARTOCHKA_24.md`, «`vhod_limit`»; принятые прочтения — `DVIZHOK.md`, «Дополнение K37». Сигнал и условия входа — прежние (на закрытии бара t); заявка использует только C_t и ATR_t (`vyhod.atr_okno`).
Поведение заявки и позиции — в автомате (`avtomat.py` — быстрый путь, `avtomat_medl.py` — эталон; `avtomat.parametry` добавляет x и dnej в вектор параметров, индексы 11 и 12); здесь поле и допуски.
"""
import math
from dataclasses import dataclass

from . import vnutridnevnye as vn


@dataclass(frozen=True)
class VhodLimit:
    x: float
    dnej: int


DOPUSTIMO = {
    "vhod_limit.x": "число > 0 (или весь блок null) — заявка по цене C_t − x·ATR_t (длинная), C_t + x·ATR_t (короткая); ATR — `vyhod.atr_okno` по барам ≤ t; нет ATR (NaN, 0) — заявки нет (K37)",
    "vhod_limit.dnej": "целое 1..5 — заявка действует столько следующих баров tf_vhoda; исполняется на первом, где L ≤ Z (короткая: H ≥ Z), по цене min(Z, O) (короткая: max(Z, O)); "
                       "счёт max_bar и выходы — с бара исполнения, на нём выход не проверяется (K37)",
}


def proverit(p, imya, v):
    """Допуски `vhod_limit`; v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    o = p.vhod_limit
    if o is None:
        return
    d = f"{imya}.vhod_limit"
    v(math.isfinite(o.x) and o.x > 0, f"{d}.x: {o.x!r}")
    v(1 <= o.dnej <= 5, f"{d}.dnej: {o.dnej} вне 1..5")
    v(all(getattr(p, b) is None for b in vn.BLOKI), f"{d}: несовместимо с блоками {', '.join(vn.BLOKI)} (у них свой вход)")
