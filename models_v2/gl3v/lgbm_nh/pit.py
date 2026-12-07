"""Проверки отсутствия заглядывания на файле опоры. Границы записаны литералами и арифметикой дат, не масками `anchors` (независимая проверка).

Для каждой строки с `f`: последняя дата и последняя дата цели обучения её оценки раньше даты прогноза; плюс правило своего вида якоря.
"""
from __future__ import annotations

import pandas as pd


class PitError(Exception):
    """Оценка строки видела дату или цель не раньше даты прогноза."""


def violations(df: pd.DataFrame) -> dict:
    """Числа нарушений на строках с `f`: t_max ≥ date, tp_max ≥ date, пустые t_max / tp_max."""
    d = df[df["f"].notna()]
    return {"t_max_ge_date": int((d["t_max"] >= d["date"]).sum()), "tp_max_ge_date": int((d["tp_max"] >= d["date"]).sum()),
            "t_max_pusto": int(d["t_max"].isna().sum()), "tp_max_pusto": int(d["tp_max"].isna().sum())}


def audit(df: pd.DataFrame, n_min: int = 250) -> list:
    """Список нарушений правила якорей (пустой — чисто): годовой якорь, ранний якорь, оценка теста 2019."""
    d, bad = df[df["f"].notna()], []
    god = d[(d["shema"] == "obshchij") & (d["rannij"] == 0)]
    y = god["date"].dt.year
    bad += ["god: якорь не 01.01.Y"] if (god["anchor"] != pd.to_datetime(y.astype(str) + "-01-01")).any() else []
    lim = pd.to_datetime((y - 2).astype(str) + "-12-31")
    bad += ["god: t_max позже 31.12.(Y−2)"] if (god["t_max"] > lim).any() else []
    bad += ["god: tp_max не раньше 01.01.Y"] if (god["tp_max"] >= god["anchor"]).any() else []
    bad += ["god: год раньше 2017"] if (y < 2017).any() else []
    ran = d[(d["shema"] == "obshchij") & (d["rannij"] == 1)]
    bad += ["rannij: якорь не начало квартала"] if (ran["anchor"] != ran["date"].dt.to_period("Q").dt.start_time).any() else []
    bad += ["rannij: tp_max не раньше начала квартала"] if (ran["tp_max"] >= ran["anchor"]).any() else []
    bad += ["rannij: дата раньше 01.10.2015"] if (ran["date"] < pd.Timestamp("2015-10-01")).any() else []
    t19 = d[d["shema"] == "T2019"]
    bad += ["T2019: дата раньше 01.01.2018"] if (t19["date"] < pd.Timestamp("2018-01-01")).any() else []
    bad += ["T2019: обучение позже 31.12.2017"] if ((t19["t_max"] > pd.Timestamp("2017-12-31")) | (t19["tp_max"] > pd.Timestamp("2017-12-31"))).any() else []
    bad += [f"n_train < {n_min}"] if (d["n_train"] < n_min).any() else []
    return bad


def check(df: pd.DataFrame, n_min: int = 250) -> None:
    """Бросает PitError при любом нарушении `violations` или `audit`."""
    v, a = violations(df), audit(df, n_min)
    if any(v.values()) or a:
        raise PitError(f"{v}; {a}")
