"""Определение H22-60 (записано в PORYADOK.md до счёта): B = 16, доля 2 %, блок = дата, зерно генератора 1000·b + s. После просмотра не меняется."""
from __future__ import annotations

import numpy as np
import pandas as pd

B, FRAC = 16, 0.02
SEEDS, YEARS, MEMBERS = (42, 43, 44), (2017, 2018, 2019, 2020, 2021), ("F3", "MON")
CUT_DEV = pd.Timestamp("2021-12-31")


def gen_seed(b: int, seed: int) -> int:
    """Зерно генератора выбора выбрасываемых дат: 1000·b + seed."""
    return 1000 * int(b) + int(seed)


def drop_rows(dates: np.ndarray, fit: np.ndarray, b: int, seed: int, frac: float = FRAC) -> np.ndarray:
    """Индексы строк обучения шага, выброшенные моделью b зерна seed: k = round(frac · число различных дат fit) дат без возвращения (`default_rng(1000·b + seed)`), выбрасываются все строки этих дат.
    dates — даты всех строк панели; выбор опирается только на даты строк fit."""
    fit = np.asarray(fit)
    u, inv = np.unique(np.asarray(dates)[fit], return_inverse=True)
    k = int(np.floor(frac * len(u) + 0.5))
    chosen = np.random.default_rng(gen_seed(b, seed)).choice(len(u), k, replace=False)
    return fit[np.isin(inv, chosen)]


def check_use(pr: pd.DataFrame, use: np.ndarray, test: np.ndarray, Y: int, cut: pd.Timestamp | None = CUT_DEV) -> None:
    """PIT-границы шага: обучение — пары с t⁺ ≤ 31.12.(Y−2) (и ≤ cut, если задана — отказ для dev-листа); тест — даты года Y; наборы не пересекаются."""
    if len(use) == 0:
        raise ValueError(f"шаг {Y}: пустой обучающий набор")
    tp = pr["tp"].to_numpy("datetime64[ns]")
    if tp[use].max() > np.datetime64(pd.Timestamp(Y - 2, 12, 31), "ns"):
        raise ValueError(f"шаг {Y}: в обучении пара с t⁺ после 31.12.{Y - 2}")
    if cut is not None and (tp[use].max() > np.datetime64(cut, "ns") or tp[test].max() > np.datetime64(cut, "ns")):
        raise ValueError(f"шаг {Y}: t⁺ позже {cut.date()} (только dev)")
    if not (pr["date"].dt.year.to_numpy()[test] == Y).all() or np.intersect1d(use, test).size:
        raise ValueError(f"шаг {Y}: тест не год {Y} или пересекается с обучением")
