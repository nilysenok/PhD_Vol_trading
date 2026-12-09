"""Пакет Z26: цепочка Г7д = Г7п на дополненном дивидендном наборе (круг 13: строгий набор плюс два события `div_polnota/DOPOLNENIE.csv`) — данные для пакета.

Вся логика слоёв — `paket_g7p` (Г7п = ДК(В4(ДВ(Э+(Д(пул)))))), цепочка Г7д от Г7п отличается только столбцами `div_s_gap_tp`, `div_s_g2` ленты: их пересчитывает `div_dop.zamenit`
(как `krug13_g13.schitat_h`). Лента 2026 года — `krug8_y2026.dannye_2026` (как в круге 13). Правки общего кода и кода кругов нет.
"""
from __future__ import annotations

from functools import lru_cache

from . import div_dop as DD, krug3_g3 as K3, krug7_g7 as G, krug8_y2026 as Y8, paket_g7p as P7

PERIODY = P7.PERIODY


@lru_cache(maxsize=1)
def kontekst() -> dict:
    """Набор событий (строгий + два события дополнения; не позже 27.02.2026), календарь и закрытия — один раз на процесс."""
    return DD.kontekst()


def dannye(h: int, per: str):
    """Строки и пул периода (`full`, `T2019`, `Y2026` — лента full + 2026 с пулом 2026 года) с дивидендными столбцами набора Г7д."""
    full = G.pan7("full", h)
    df, cols = Y8.dannye_2026(h, full, G.pan7("Y2026", h)) if per == "Y2026" else K3.dannye(h, full, G.pan7("T2019", h), per)
    k = kontekst()
    return DD.zamenit(df, k["raw"], k["cal"], k["close"]), cols
