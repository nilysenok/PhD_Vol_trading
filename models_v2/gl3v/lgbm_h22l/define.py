"""H22-96 / H22-97 (В23-LOSS): определения ступеней — записаны до счёта (REGISTR.md), после просмотра не меняются.

Ступени (членов два: F3 и MON; матрица — действующая, 234 столбца; схема обучения — `lgbm_h22bag.train.fit_one` / `lgbm_irao.probe.fit_model`, кроме названного):
  H22-96 — оба члена с `objective = gamma` (лог-связь) на RV (не ln) + `max_delta_step = 2` (как QO h22 и H5-63); прогноз члена = ожидание RV, в ряд пишется ln прогноза (`raw_score`);
           пары IRAO (23 пары h22, `lgbm_h22t.reglam`) вне обучения — отступление от «те же строки, что база». Монотонность +1 по 7 столбцам у MON остаётся.
  H22-97 — оба члена с весами строк, затухающими по времени: вес = 0,5^((граница обучения − дата d) / 3 года), граница = 31.12.(Y−2) шага Y, год = 365,25 суток; вес зависит только от дат,
           не от целей; без нормировки (сумма весов меньше числа строк — `reg_lambda` относительно сильнее: так записано в карточке); прочее — как у члена, пары IRAO в обучении (строки те же, что база).
b = 0 — весь обучающий набор; b = 1…8 — без 2 % дат схемы H22-60 (зерно генератора 1000·b + s). Зёрна модели 42 / 43 / 44, шаги 2017…2021.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STAGES = ("H22-96", "H22-97")
FIT_ORDER = ("H22-96", "H22-97")
BS = tuple(range(0, 9))
MEMBERS = ("F3", "MON")
N_INPUTS = 234
GAMMA = {"objective": "gamma", "max_delta_step": 2.0}
HALF_YEARS, DAYS_YEAR = 3.0, 365.25
NEW = {"H22-96": {"over": GAMMA, "irao": True, "weights": False}, "H22-97": {"over": {}, "irao": False, "weights": True}}


def spec(stage: str, member: str, on: bool = True) -> dict:
    """Что действует у (ступень, член): over — параметры LightGBM поверх схемы члена, irao — исключение пар IRAO, weights — веса по времени, mono — монотонность MON из 7. on = False — всё выключено
    (известный ответ: действующий член побитно)."""
    if stage not in NEW or member not in MEMBERS:
        raise ValueError(f"ступень {stage!r} или член {member!r} вне определения")
    s = NEW[stage] if on else {"over": {}, "irao": False, "weights": False}
    return {"over": dict(s["over"]), "irao": s["irao"], "weights": s["weights"], "mono": member == "MON"}


def time_weights(dates, border) -> np.ndarray:
    """Вес строки = 0,5^((граница − дата) / 3 года). Только даты; дата позже границы — отказ (вес > 1 был бы заглядыванием в будущее)."""
    age = (pd.Timestamp(border) - pd.to_datetime(pd.Series(np.asarray(dates)))).dt.days.to_numpy(float) / DAYS_YEAR
    if len(age) and age.min() < 0:
        raise ValueError("дата строки позже границы обучения")
    return 0.5 ** (age / HALF_YEARS)


def border_of(Y: int) -> pd.Timestamp:
    """Граница обучения шага Y: 31.12.(Y−2) (пары с t⁺ до этой даты)."""
    return pd.Timestamp(Y - 2, 12, 31)


def expect_flags(stage: str, member: str, on: bool = True) -> dict:
    """Что обязано быть в строке обученной модели: objective (текстом) и max_delta_step."""
    over = spec(stage, member, on)["over"]
    return {"objective": over.get("objective", "regression"), "max_delta_step": over.get("max_delta_step", 0.0)}
