"""Формы ступеней К9-Л2 (карточка К9 п. 3: у q форма одна — G0; у c — прежние одиннадцать `st14_forms.FORMS11`). Прежние модули не меняются.

G0 — «как есть»: f = exp(ŷ) (обрезка снизу EPS), без поправок на дисперсию остатков (s²-столбцы не читаются). Для q это опора · exp(сумма деревьев); числа совпадают с формой exp прежних ступеней,
но имя отдельное: к q прежние формы (T2a, T2b, …) не применяются.

API для обёртки отчёта (К9-Л3), импортировать без побочных эффектов:
  stage_forms(stage) -> tuple         формы ступени: q → ("G0",); остальные ступени К9 (c, T26s_0) → FORMS11;
  form_frames(stage, rows) -> dict    {форма: DataFrame(date, ticker, rv, f)} для строк ячеек ступени (формат evalq); у q — только G0, иначе — `ocenka.form_frames` (включает `st14_forms.enable()`);
  pair_readings(stage, rows) -> dict  метрики пары в двух чтениях (full А / Б, тест 2019, dev) по строкам ячеек ступени: {форма: {full_a, full_b, t19, dev, n_a, n_b}};
  enable()                            опционально: добавляет G0 в `ocenka.FORMS` и в `ocenka.form_frames` ЭТОГО процесса (после `st29_stages.register()` и `st14_forms.enable()`); без вызова `ocenka.FORMS` не меняется.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st14_forms
from .consts import EPS
from .st29_stages import ST29

G0 = "G0"


def stage_forms(stage: str) -> tuple:
    if stage not in ST29:
        raise KeyError(f"{stage}: не ступень круга 9")
    return (G0,) if ST29[stage]["z"] == "q" else tuple(st14_forms.FORMS11)


def g0_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Форма G0: exp(ŷ) как есть."""
    return pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": np.clip(np.exp(rows["yhat"]), EPS, None)})


def form_frames(stage: str, rows: pd.DataFrame) -> dict:
    if ST29[stage]["z"] == "q":
        return {G0: g0_frame(rows)}
    from . import ocenka
    st14_forms.enable()
    return ocenka.form_frames(rows)


def pair_readings(stage: str, rows: pd.DataFrame) -> dict:
    """{форма: {full_a, full_b, t19, dev, n_a, n_b}} (`st26_metrika.pair_two_readings`) по строкам ячеек ступени (с добавленными строками конца декабря 2025) и формам ступени.
    У q — только G0 и без изменения общих реестров процесса; у c и T26s_0 — формы `st14_forms.FORMS11` (включает `st14_forms.enable()`)."""
    from . import st26_metrika as MK
    if ST29[stage]["z"] == "q":
        return {G0: MK.metrics_frame(g0_frame(rows).assign(tdate=rows["tdate"].to_numpy()))}
    st14_forms.enable()
    return MK.pair_two_readings(rows, forms=stage_forms(stage))


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    if getattr(ocenka.form_frames, "_st29", False):
        return
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = tuple(m.FORMS) + (G0,)
    frames0 = ocenka.form_frames

    def frames(rows):
        out = frames0(rows)
        if G0 in ocenka.FORMS:
            out[G0] = g0_frame(rows)
        return {f: out[f] for f in ocenka.FORMS if f in out}

    for a in ("_st9", "_st11", "_st14"):
        setattr(frames, a, getattr(frames0, a, False))
    frames._st29 = True
    ocenka.form_frames = frames
