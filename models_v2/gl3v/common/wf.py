"""Скользящий контроль: шаги Y (и подшаги Q/M), режимы `purged` и `diss`, окно обучения."""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

STEPS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2027))}
MODES = ("purged", "diss")
FREQS = {"Y": 12, "Q": 3, "M": 1}  # длина подшага в месяцах


class Step(NamedTuple):
    year: int
    train: np.ndarray  # индексы строк `pairs` для обучения
    test: np.ndarray  # индексы строк `pairs` периода теста (год Y или подшаг Q/M внутри года)
    start: Optional[pd.Timestamp] = None  # начало периода теста
    val: Optional[np.ndarray] = None  # режим diss: пары года t = Y−1 (ранняя остановка); в purged — None


def _window(pr: pd.DataFrame, idx: np.ndarray, t_end: pd.Timestamp, window: Optional[int]) -> np.ndarray:
    """Окно обучения: None — расширяющееся; k лет — пары с датой t позже t_end минус k лет."""
    if window is None:
        return idx
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError(f"window должно быть None или целым >= 1, получено {window!r}")
    return idx[(pr.loc[idx, "date"] > t_end - pd.DateOffset(years=int(window))).to_numpy()]


def split(pr: pd.DataFrame, year: int, skip_years: int = 0, mode: str = "purged", freq: str = "Y",
          window: Optional[int] = None, sub: int = 0) -> Step:
    """Шаг Y (или подшаг `sub` внутри года Y при freq Q/M); `pr` — результат data.pairs (столбцы date, tp).

    purged (по умолчанию): обучение — пары с t⁺ <= (начало периода теста − 1 день); для freq='Y' это 31.12.(Y−1);
      skip_years=1 сдвигает границу на год назад (обучение «годы < Y−1» с очисткой, как К0 по t⁺); для Q/M skip_years=0.
      Тест — пары с датой t в периоде. Бросает AssertionError, если в обучении есть t⁺ >= начала теста.
    diss (воспроизведение, без очистки по t⁺): тест — год даты t = Y; val — год Y−1; обучение — год t < Y−1; только freq='Y'.
    window: None — расширяющееся окно; k — последние k лет пар (от конца обучающих данных T_end).
    sub: номер подшага внутри года (Q: 0…3, M: 0…11).
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: допустимы {MODES}")
    if freq not in FREQS:
        raise ValueError(f"freq {freq!r}: допустимы {tuple(FREQS)}")
    date, tp = pr["date"], pr["tp"]
    if mode == "diss":
        if freq != "Y" or sub != 0:
            raise ValueError("режим diss: только годовой шаг (freq='Y', sub=0)")
        t_end = pd.Timestamp(year - 2, 12, 31)
        train = pr.index[date.dt.year < year - 1].to_numpy()
        train = _window(pr, train, t_end, window)
        test = pr.index[date.dt.year == year].to_numpy()
        val = pr.index[date.dt.year == year - 1].to_numpy()
        assert len(train) == 0 or date[train].max() < pd.Timestamp(year - 1, 1, 1)
        return Step(year, train, test, pd.Timestamp(year, 1, 1), val)
    if freq != "Y" and skip_years:
        raise ValueError("skip_years применим только к freq='Y'")
    months = FREQS[freq]
    if not 0 <= sub < 12 // months:
        raise ValueError(f"sub {sub} вне 0…{12 // months - 1} для freq {freq}")
    start = pd.Timestamp(year, 1 + sub * months, 1)
    end = start + pd.DateOffset(months=months)
    edge = start - pd.Timedelta(days=1) - pd.DateOffset(years=skip_years)
    train = _window(pr, pr.index[tp <= edge].to_numpy(), edge, window)
    test = pr.index[(date >= start) & (date < end)].to_numpy()
    assert len(train) == 0 or tp[train].max() < start
    return Step(year, train, test, start)


def walk(pr: pd.DataFrame, scope: str, skip_years: int = 0, mode: str = "purged", freq: str = "Y",
         window: Optional[int] = None):
    """Итератор шагов scope: dev — Y = 2017…2021; full — 2017…2026 (2026 = 01–03.02.2026).

    Для freq Q/M внутри каждого года идут подшаги по порядку; подшаг без пар теста пропускается.
    """
    for y in STEPS[scope]:
        for s in range(12 // FREQS[freq]):
            st = split(pr, y, skip_years, mode, freq, window, s)
            if len(st.test):
                yield st
