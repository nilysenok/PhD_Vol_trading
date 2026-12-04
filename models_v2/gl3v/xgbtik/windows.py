"""Окна ячейки (бумага, h, якорь Y): обучение, валидация и прогнозный год. Карточка п. 0.4, 0.6, ступень Т4.

Все окна — по датам строк: `date` — день прогноза t, `tp` — дата цели t⁺. Обучение — строки с t⁺ строго раньше первого дня
прогнозируемого периода (очистка перекрытия); окно W лет (Т4) — по дате t не раньше 1 января (Y−W) для итоговой модели
и (Y−1−W) при настройке.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def jan1(year: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=1, day=1)


def split(date: pd.Series, tp: pd.Series, year: int, window: int | None) -> dict:
    """Булевы маски по строкам: tune_train, tune_val (настройка), final_train (итоговая модель), test (год Y).

    Настройка: обучение t⁺ < 1.01.(Y−1), валидация t в году Y−1 с t⁺ < 1.01.Y. Итог: обучение t⁺ < 1.01.Y. Тест: t в году Y.
    """
    d, t = date.to_numpy(), tp.to_numpy()
    jy, jv, jn = np.datetime64(jan1(year)), np.datetime64(jan1(year - 1)), np.datetime64(jan1(year + 1))
    tune_train = t < jv
    final_train = t < jy
    if window is not None:
        tune_train &= d >= np.datetime64(jan1(year - 1 - window))
        final_train &= d >= np.datetime64(jan1(year - window))
    m = {"tune_train": tune_train, "tune_val": (d >= jv) & (d < jy) & (t < jy),
         "final_train": final_train, "test": (d >= jy) & (d < jn)}
    check(m, d, t, jy, jv, window, year)
    return m


def check(m: dict, d, t, jy, jv, window, year) -> None:
    """Страховка: ни одна обучающая строка не имеет цели в валидационном/прогнозном периоде; окно W не шире W лет."""
    assert not (m["tune_train"] & (t >= jv)).any(), "настройка: цель обучающей строки в валидационном году"
    assert not (m["tune_train"] & m["tune_val"]).any(), "настройка: валидация пересекается с обучением"
    assert not (m["final_train"] & (t >= jy)).any(), "итог: цель обучающей строки в прогнозном году"
    assert not (m["final_train"] & m["test"] & (t >= jy)).any()
    if window is not None and m["final_train"].any():
        assert d[m["final_train"]].min() >= np.datetime64(jan1(year - window)), "окно шире W лет"
