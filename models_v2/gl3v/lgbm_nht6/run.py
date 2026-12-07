"""Обучение итоговой модели вида P по границе `border` (31.12.2018 — чтение (а); 31.12.2017 — граница круга 3, известный ответ), прогноз строк года теста, наложение замороженных слоёв.

Параметры — действующие (`gbm.lgb_params`, год таблицы 2018, как в круге 3), 175 деревьев без остановки. Охрана `guard_train` — независимые литералы: цель и дата обучающей пары не позже 31.12.2018,
не позже `border`, цель конечна (скрытая цель 2019 года не попадёт в обучение молча). Опора обучающих строк — PIT (`lgbm_nh5.fit.check_train`).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import fit
from models_v2.gl3v.lgbm_nht6 import data, frozen, spec
from models_v2.gl3v.upr8 import gbm


class GuardError(RuntimeError):
    """Обучающая выборка нарушает границу круга."""


def guard_train(pr: pd.DataFrame, idx: np.ndarray, D: fit.Design, border: pd.Timestamp) -> None:
    """Ни одна обучающая пара не имеет цели или даты позже 31.12.2018 и позже `border`; цель конечна."""
    if not len(idx):
        raise GuardError("пустое обучение")
    tp, dt = pd.to_datetime(pr.loc[idx, "tp"]), pd.to_datetime(pr.loc[idx, "date"])
    top = min(border, spec.TRAIN_END)
    if tp.max() > top or dt.max() > top:
        raise GuardError(f"обучающая пара: t⁺ {tp.max().date()} / дата {dt.max().date()} позже {top.date()}")
    if not np.isfinite(D.y[idx]).all():
        raise GuardError("в обучении есть строка без конечной цели")


def train_idx(pr: pd.DataFrame, border: pd.Timestamp) -> np.ndarray:
    """Все пары расписания версии с целью не позже `border` (дата прогноза с начала панели)."""
    return pr.index[pd.to_datetime(pr["tp"]) <= border].to_numpy()


def fit_border(D: data.Data, design: fit.Design, seed: int, border: pd.Timestamp) -> tuple:
    """(модель, число обучающих строк)."""
    idx = train_idx(D.pr, border)
    guard_train(D.pr, idx, design, border)
    fit.check_train(D.pr, idx, design, border.year + 1)  # t⁺ ≤ 31.12.border.year; PIT опоры обучающих строк
    p = gbm.lgb_params(D.sp, seed, spec.HP_YEAR, fit.CFG.n, fit.CFG)
    m = lgb.LGBMRegressor(**p).fit(design.X[idx], design.y[idx])
    if m.booster_.num_trees() != fit.CFG.n:
        raise GuardError("число деревьев не равно заданному")
    return m, len(idx)


def rows_of_year(D: data.Data, design: fit.Design, m, year: int) -> pd.DataFrame:
    """date, ticker, tp, rv (скрытые цели — NaN), f строк года; порядок (date, ticker). Цели не читаются."""
    idx = D.pr.index[(pd.to_datetime(D.pr["date"]).dt.year == year).to_numpy()].to_numpy()
    out = D.pr.loc[idx, ["date", "ticker", "tp"]].assign(rv=D.pr.loc[idx, "y"].to_numpy(), f=fit.predict(m, design, idx))
    return out.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def train_seeds(D: data.Data, border: pd.Timestamp, seeds=spec.SEEDS) -> tuple:
    """({зерно: модель}, {зерно: число строк}, Design)."""
    design = fit.Design(D.Xs, D.ylog, D.m, spec.VID)
    mods, ns = {}, {}
    for s in seeds:
        mods[s], ns[s] = fit_border(D, design, s, border)
    return mods, ns, design


def final_frames(D: data.Data, mods: dict, design: fit.Design, fz: dict, year: int = spec.TEST_YEAR) -> list:
    """Кадры по зёрнам: прогноз года теста + замороженные КЛ1 и срез (из файлов круга 3; не переоцениваются)."""
    return [frozen.apply(rows_of_year(D, design, mods[s], year), fz[s][0], fz[s][1], D.anchors) for s in sorted(mods)]
