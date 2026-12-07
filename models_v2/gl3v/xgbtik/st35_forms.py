"""Формы ступеней К11-Л2 — прежние одиннадцать `st14_forms.FORMS11` (`ocenka.FORMS` после `st14_forms.enable()`), хранимое ŷ — ln прогноза RV. Прежние модули не меняются.

API для обёртки отчёта (К11-Л3), импортировать без побочных эффектов; перед вызовом — `st35_stages.register()`:
  stage_forms(stage) -> tuple         формы ступени круга 11 (T28*, в том числе деревья `T12_28*`, `T28*_5`) — `st14_forms.FORMS11`;
  form_frames(stage, rows) -> dict    {форма: DataFrame(date, ticker, rv, f)} (формат evalq; включает `st14_forms.enable()`);
  pair_readings(stage, rows) -> dict  {форма: {full_a, full_b, t19, dev, n_a, n_b}} — метрики пары в двух чтениях по строкам ячеек ступени (с добавленными строками конца декабря 2025).
Ступени других кругов — `KeyError`. Вызовы идут в реестр форм круга 9 (`st29_forms`): ступени круга 11 в нём — со связью "l" (не q).
"""
from __future__ import annotations

import pandas as pd

from . import st29_forms as F29
from .st35_stages import ST35


def _check(stage: str) -> None:
    if stage not in ST35:
        raise KeyError(f"{stage}: не ступень круга 11")


def stage_forms(stage: str) -> tuple:
    _check(stage)
    return F29.stage_forms(stage)


def form_frames(stage: str, rows: pd.DataFrame) -> dict:
    _check(stage)
    return F29.form_frames(stage, rows)


def pair_readings(stage: str, rows: pd.DataFrame) -> dict:
    _check(stage)
    return F29.pair_readings(stage, rows)
