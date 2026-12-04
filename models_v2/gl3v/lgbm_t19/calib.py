"""Заморозка параметров на конец валидации 2018 (D_STAR = 2018-12-31): множитель КЛ1 (h5) и закрытые пары слоёв h22.

Правило: параметр, оцениваемый по парам, получает пары с t⁺ ≤ D_STAR и больше ничего; значение, которое общий конвейер имеет на D_STAR, применяется ко всем датам 2019 года.
`frozen_factor` — функция `kal.pit.factor` на пуле + пробной строке даты D_STAR; `frozen_pairs` — `lgbm_h22a.layers.Pairs` с датами, обрезанными сверху D_STAR
(число закрытых пар каждой строки 2019 года равно числу на D_STAR, пары 2019 года в оценку не попадают).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_t19 import cut


def frozen_factor(pool: pd.DataFrame, variant: str = "KL1", d_star: pd.Timestamp = cut.D_STAR) -> float:
    """Множитель калибровки на d_star по закрытым парам пула (t⁺ ≤ d_star). Пул: date, ticker, rv, f, tp; строка пула с датой позже d_star — отказ (пара 2019 года в оценке)."""
    if len(pool) and pd.to_datetime(pool["date"]).max() > d_star:
        raise ValueError(f"пул оценки содержит дату {pd.to_datetime(pool['date']).max().date()} позже {d_star.date()}")
    q = pool[["date", "ticker", "rv", "f", "tp"]]
    probe = pd.DataFrame({"date": [d_star], "ticker": ["_probe"], "rv": [1.0], "f": [1.0], "tp": [d_star + pd.Timedelta(days=1)]})
    return float(pit.factor(pd.concat([q, probe], ignore_index=True), variant)[-1])


def apply_frozen(frame: pd.DataFrame, c: float) -> pd.DataFrame:
    """Прогноз × замороженный множитель."""
    return frame.assign(f=frame["f"].to_numpy(float) * c)


def pit_factors(frame: pd.DataFrame, variant: str = "KL1") -> np.ndarray:
    """Размороженный PIT-множитель общего конвейера (`kal.pit.factor` на всём ряду): известный ответ для сверки."""
    return pit.factor(frame[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True), variant)


def frozen_pairs(date: np.ndarray, tp: np.ndarray, y: np.ndarray, d_star: pd.Timestamp = cut.D_STAR) -> Ly.Pairs:
    """Закрытые пары слоёв с датами, обрезанными сверху d_star: строка с датой > d_star видит ровно пары t⁺ ≤ d_star."""
    top = np.datetime64(d_star, "ns")
    return Ly.Pairs(np.minimum(np.asarray(date, dtype="datetime64[ns]"), top), tp, y)


def freeze_matrix(M: np.ndarray, dates_u: np.ndarray, d_star: pd.Timestamp = cut.D_STAR) -> np.ndarray:
    """Коэффициенты календаря по датам: строки с датой > d_star заменены строкой последней даты ≤ d_star (значение на конец валидации)."""
    du = np.asarray(dates_u, dtype="datetime64[ns]")
    last = int(np.searchsorted(du, np.datetime64(d_star, "ns"), side="right")) - 1
    if last < 0:
        raise ValueError("нет дат валидации до d_star")
    out = np.array(M, float)
    out[last + 1:] = out[last]
    return out
