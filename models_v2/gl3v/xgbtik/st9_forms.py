"""Формы Т2с (карточка, запись «до счёта форм Т2с»): exp(ŷ + c·s²-обуч), c = 0,30 / 0,35 / 0,40 — имена T2c30, T2c35, T2c40.

s² — дисперсия остатков на обучающей части итоговой модели якоря (столбец s2_tr, как у Т2а и Т2п; у них c = 0,50 и 0,25 — тождество `shifted`
при этих c с `ocenka.form_frames` проверено тестом, в том числе на ячейках реальной ступени). Без переобучения: меняется только обратное преобразование.

Прежние модули не меняются: `enable()` в ЭТОМ процессе делает список форм восьмиэлементным (exp, T2a, T2b, T2p, T2v, T2c30, T2c35, T2c40) во всех модулях,
где он импортирован (после `st6_forms.enable()`: порядок вызовов важен, st6_forms сбрасывает список до пяти), и оборачивает `ocenka.form_frames`.
Включение — только в командах st9_*. Доля c выбирается по мере близости на шести числах ворот, а не по dev: подгонка одного параметра формы под числа ворот.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st6_forms
from .consts import EPS

C = {"T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40}
FORMS8 = st6_forms.FORMS5 + tuple(C)


def shifted(rows: pd.DataFrame, c: float) -> pd.DataFrame:
    """Прогноз exp(ŷ + c·s²-обуч) в формате evalq (date, ticker, rv, f); при c = 0,25 и 0,50 побитно совпадает с Т2п и Т2а."""
    f = np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), EPS, None)
    return pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": f})


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    st6_forms.enable()
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = FORMS8
    if getattr(ocenka.form_frames, "_st9", False):
        return
    frames0 = ocenka.form_frames

    def form_frames(rows):
        out = frames0(rows)
        for name, c in C.items():
            if name in ocenka.FORMS:
                out[name] = shifted(rows, c)
        return out

    form_frames._st9 = True
    ocenka.form_frames = form_frames
