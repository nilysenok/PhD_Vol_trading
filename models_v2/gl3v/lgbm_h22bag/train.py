"""Одно обучение H22-60: член (F3 | MON), шаг Y, зерно, номер b (b = 0 — весь набор строк, известный ответ). Схема — `lgbm_irao.probe.fit_model` без изменений (P-деление, n деревьев из json,
gbdt, без остановки, `n_jobs` = 1); меняется только набор выброшенных строк. Функция принимает панель и год, поэтому шаги после 2021 считаются тем же кодом (с `cut=None` и своей панелью — отдельным листом)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as D
from models_v2.gl3v.lgbm_irao import probe as P


def fit_one(member: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols, Y: int, seed: int, b: int, cut: pd.Timestamp | None = D.CUT_DEV) -> dict:
    """{raw: ln-прогноз теста шага, meta}. Проверка PIT — до обучения; b ≥ 1 — без прореженных дат, b = 0 — все строки."""
    if member not in D.MEMBERS or not (0 <= b <= D.B):
        raise ValueError(f"член {member!r} или номер b {b} вне определения")
    fit, _, test = P.split(pr, Y)
    drop = D.drop_rows(pr["date"].to_numpy("datetime64[ns]"), fit, b, seed) if b > 0 else None
    use = fit if drop is None else fit[~np.isin(fit, drop)]
    D.check_use(pr, use, test, Y, cut)
    r = P.fit_model(pr, X, y, cols, Y, seed, drop=drop, mono=(member == "MON"))
    if not np.array_equal(r["use"], use) or not np.array_equal(r["test"], test):
        raise ValueError("набор обучения / теста обучения не совпал с проверенным")
    meta = {"member": member, "year": Y, "seed": seed, "b": b, "n_fit_split": int(len(fit)), "n_use": int(len(use)), "n_drop": 0 if drop is None else int(len(drop)),
            "frac_drop": 0.0 if drop is None else round(len(drop) / len(fit), 6), "n_trees": r["n_trees"], "wall_s": r["wall_s"], "max_tp_fit": str(pr["tp"].iloc[use].max().date()),
            "max_date_test": str(pr["date"].iloc[test].max().date()), "n_test": int(len(test))}
    return {"raw": r["raw"], "meta": meta}
