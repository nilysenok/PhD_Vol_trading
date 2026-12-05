"""Одно обучение В22-REG: (ступень, член, шаг, зерно, b). Схема — `lgbm_h22bag.train.fit_one` (P-деление, n деревьев из json, gbdt, без остановки, `n_jobs = 1`; b = 0 — весь набор, b = 1…8 — без 2 % дат)
плюс параметры ступени (`define.fit_args`). Разбор строки обученной модели (`model_flags`): параметры, с которыми модель обучена, и число линейных листьев с коэффициентами — в мете каждой модели;
несовпадение с ожидаемым ступенью (`define.expect_flags`) — отказ (параметр не дошёл до модели)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22r import define as D
from models_v2.gl3v.lgbm_irao import probe as P

KEYS = ("extra_trees", "feature_fraction_bynode", "linear_tree", "linear_lambda")


def model_flags(booster) -> dict:
    """Из строки модели LightGBM: параметры {extra_trees, feature_fraction_bynode, linear_tree, linear_lambda, monotone}, число деревьев с is_linear=1 (`lin_trees`) и листьев, у которых есть
    линейные коэффициенты (`lin_leaves`: сумма num_features > 0 по листьям), всего листьев (`leaves`)."""
    s = booster.model_to_string()
    out = {k: float(v) for k, v in re.findall(r"\[(%s): ([^\]]*)\]" % "|".join(KEYS), s)}
    mono = re.findall(r"\[monotone_constraints: ([^\]]*)\]", s)
    out["monotone"] = int(sum(int(x) != 0 for x in mono[0].split(","))) if mono and mono[0] else 0
    nf = [list(map(int, ln.split("=", 1)[1].split())) for ln in s.splitlines() if ln.startswith("num_features=")]
    out["lin_trees"] = s.count("is_linear=1")
    out["lin_leaves"] = int(sum(1 for t in nf for v in t if v > 0))
    out["leaves"] = int(sum(len(t) for t in nf)) if nf else 0
    return out


def check_flags(flags: dict, expect: dict, linear: bool) -> None:
    """Параметры ступени обязаны быть в модели (иначе ValueError); при linear — линейные листья с коэффициентами обязаны быть, иначе их не должно быть вовсе."""
    for k, v in expect.items():
        if not abs(flags.get(k, float("nan")) - v) <= 1e-12 * max(1.0, abs(v)):  # отсутствующий ключ (nan) — тоже отказ
            raise ValueError(f"параметр {k} не дошёл до модели: в модели {flags.get(k)}, ожидалось {v}")
    if linear != (flags["lin_leaves"] > 0) or (not linear and flags["lin_trees"] > 0):
        raise ValueError(f"линейные листья: ожидались {linear}, в модели деревьев {flags['lin_trees']}, листьев с коэффициентами {flags['lin_leaves']}")


def fit_one(stage: str, member: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols: list, Y: int, seed: int, b: int, cut: pd.Timestamp | None = DB.CUT_DEV, on: bool = True) -> dict:
    """{raw: ln-прогноз теста шага, meta}. Проверка PIT — до обучения (отказ при t⁺ позже cut); on = False — известный ответ (новые параметры выключены, в ряд не пишется)."""
    if stage not in D.STAGES or member not in D.MEMBERS or b not in D.BS or X.shape[1] != D.N_INPUTS[stage]:
        raise ValueError(f"ступень {stage!r}, член {member!r}, b {b} или число входов {X.shape[1]} вне определения")
    fit, _, test = P.split(pr, Y)
    drop = DB.drop_rows(pr["date"].to_numpy("datetime64[ns]"), fit, b, seed) if b > 0 else None
    use = fit if drop is None else fit[~np.isin(fit, drop)]
    DB.check_use(pr, use, test, Y, cut)
    mono, over = D.fit_args(stage, member, on)
    r = P.fit_model(pr, X, y, cols, Y, seed, drop=drop, mono=mono, **over)
    if not np.array_equal(r["use"], use) or not np.array_equal(r["test"], test):
        raise ValueError("набор обучения / теста обучения не совпал с проверенным")
    fl = model_flags(r["m"].booster_)
    check_flags(fl, D.expect_flags(stage, member, on), D.linear_expected(stage, member, on))
    if mono and fl["monotone"] != 7:
        raise ValueError(f"монотонность MON не дошла до модели: {fl['monotone']} из 7")
    meta = {"member": member, "year": Y, "seed": seed, "b": b, "n_fit_split": int(len(fit)), "n_use": int(len(use)), "n_drop": 0 if drop is None else int(len(drop)),
            "frac_drop": 0.0 if drop is None else round(len(drop) / len(fit), 6), "n_trees": r["n_trees"], "wall_s": r["wall_s"], "max_tp_fit": str(pr["tp"].iloc[use].max().date()),
            "max_date_test": str(pr["date"].iloc[test].max().date()), "n_test": int(len(test)), "n_inputs": len(cols), "extra_trees": int(fl["extra_trees"]),
            "ffbn": fl["feature_fraction_bynode"], "linear_tree": int(fl["linear_tree"]), "lin_lambda": fl.get("linear_lambda", 0.0), "monotone": fl["monotone"], "lin_trees": fl["lin_trees"],
            "lin_leaves": fl["lin_leaves"], "leaves": fl["leaves"]}
    return {"raw": r["raw"], "meta": meta, "model": r["m"]}
