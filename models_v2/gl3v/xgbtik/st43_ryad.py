"""Лист ЗК-Л2 (блок X-032): чистые функции ряда и дневных потерь ОПОРЫ БЕЗ ДЕРЕВЬЕВ («логарифмическая HAR по панели 17 бумаг», `T28lxc62g_0`) — схема как у рядов версии (`st38_ryad`).

Ряд опоры: `ticker, date, tp, f, rv, step, repl` (+ `f_dev`, если лучшая по dev форма опоры не совпадает с формой версии — h22). `f` — прогноз опоры в ФОРМЕ ВЕРСИИ своего горизонта
(столбец `opora` ряда версии, свои s² опоры); `f_dev` — тот же прогноз в лучшей по dev форме (форма выбрана по dev, `st37_data.best_dev_form`). `repl` — как в ряду версии: строка, где ŷ версии
побитно равен ŷ опоры (выходные дни); у самой опоры замен нет, столбец оставлен ради одинаковых ключей и флагов с рядом версии. Потери: `loss, god, v_m17, tp_le_2025` — как у версии; тест 2019 — `rol`.
Модуль не читает файлов. Прежние файлы пакета не меняются.
"""
from __future__ import annotations

import pandas as pd

from . import st38_ryad as R

OPORA_COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]


def opora_series(series: pd.DataFrame, f_dev=None) -> pd.DataFrame:
    """Ряд опоры из ряда версии (`st38_ryad.make_series`): `f` = столбец `opora` (опора без деревьев, форма версии); `f_dev` — массив длины ряда в лучшей по dev форме или None. Нет столбца `opora` — KeyError."""
    s = series[["ticker", "date", "tp", "opora", "rv", "step", "repl"]].rename(columns={"opora": "f"}).reset_index(drop=True)
    if f_dev is not None:
        if len(f_dev) != len(s):
            raise ValueError("f_dev: длина не равна длине ряда")
        s["f_dev"] = list(f_dev)
    return s


def opora_losses(series: pd.DataFrame, years=R.YEARS_FULL, rol: str | None = None) -> pd.DataFrame:
    """Потери опоры по `f`: те же правила, что у версии (`st38_ryad.make_losses`); столбцы ряда (без `f_dev`) + `loss, god, v_m17, tp_le_2025` (+ `rol`)."""
    base = series[OPORA_COLS].assign(opora=series["f"])
    return R.make_losses(base, years, rol).drop(columns=["opora"])


def year_slice(frame: pd.DataFrame, year: int = R.TEST_YEAR, rol: str | None = None) -> pd.DataFrame:
    """Строки одного года ДАТЫ ПРОГНОЗА (тест 2019 — тот же прогон, что full); `st38_ryad.year_slice`."""
    return R.year_slice(frame, year, rol)


def dev_frame_ok(f_dev, f) -> bool:
    """Форма в лучшей по dev не совпала с формой версии: `f_dev` обязан отличаться от `f` хотя бы в одной строке (иначе столбец не нужен)."""
    return bool((pd.Series(list(f_dev)) != pd.Series(list(f))).any())
