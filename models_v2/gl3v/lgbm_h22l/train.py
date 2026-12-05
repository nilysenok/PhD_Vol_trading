"""Одно обучение В23-LOSS: (ступень, член, шаг, зерно, b). Схема — `lgbm_h22bag.train.fit_one` / `lgbm_irao.probe.fit_model` (P-деление, число деревьев из json, gbdt, без остановки, `n_jobs = 1`;
b = 0 — весь набор, b = 1…8 — без 2 % дат), плюс то, что названо ступенью (`define.spec`): gamma на RV, исключение пар IRAO, веса строк по времени. Свой `fit` нужен только ради `sample_weight`
(`probe.fit_model` весов не принимает и не правится); при выключенном всём путь даёт `probe.fit_model` побитно (известный ответ, `known.py`).
Проверки по строке обученной модели (`model_flags`): objective и max_delta_step дошли до модели; у весов — корень первого дерева (сумма гессианов L2 = сумма весов) равен сумме весов строк."""
from __future__ import annotations

import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22l import define as D
from models_v2.gl3v.lgbm_h22t import reglam
from models_v2.gl3v.lgbm_irao import probe as P

_MASK: dict = {}


def irao_mask(pr: pd.DataFrame) -> np.ndarray:
    """Маска строк панели — 23 задетые пары IRAO (sha файла проверяется до разбора; ключ — только бумага и дата). Кэш по объекту панели."""
    k = id(pr)
    if k not in _MASK:
        _MASK[k] = (pr, reglam.defect_mask(pr, reglam.read_pairs()))
    return _MASK[k][1]


def model_flags(booster) -> dict:
    """Из строки модели LightGBM: objective, max_delta_step, число столбцов монотонности (`monotone`), корень первого дерева (`root_weight`: сумма гессианов)."""
    s = booster.model_to_string()
    obj = re.findall(r"\[objective: ([^\]]*)\]", s)
    mds = re.findall(r"\[max_delta_step: ([^\]]*)\]", s)
    mono = re.findall(r"\[monotone_constraints: ([^\]]*)\]", s)
    t0 = s.split("Tree=0\n", 1)[1].split("\n\n", 1)[0] if "Tree=0\n" in s else ""
    iw = [ln.split("=", 1)[1].split() for ln in t0.splitlines() if ln.startswith("internal_weight=")]
    return {"objective": obj[0] if obj else "", "max_delta_step": float(mds[0]) if mds else float("nan"),
            "monotone": int(sum(int(x) != 0 for x in mono[0].split(","))) if mono and mono[0] else 0, "root_weight": float(iw[0][0]) if iw and iw[0] else float("nan")}


def check_flags(flags: dict, expect: dict) -> None:
    """Параметры ступени обязаны быть в модели (иначе ValueError)."""
    if flags["objective"] != expect["objective"] or not abs(flags["max_delta_step"] - expect["max_delta_step"]) <= 1e-12:
        raise ValueError(f"параметры не дошли до модели: в модели {flags['objective']!r} / max_delta_step {flags['max_delta_step']}, ожидалось {expect}")


def fit_core(Xu: np.ndarray, tu: np.ndarray, params: dict, w: np.ndarray | None):
    """Обучение модели LightGBM; w = None — без весов (побитно `probe.fit_model`)."""
    return lgb.LGBMRegressor(**params).fit(Xu, tu, sample_weight=w)


def fit_one(stage: str, member: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols: list, Y: int, seed: int, b: int, cut: pd.Timestamp | None = DB.CUT_DEV, on: bool = True) -> dict:
    """{raw: ln-прогноз теста шага, meta}. Проверка PIT — до обучения (отказ при t⁺ позже cut); on = False — известный ответ (всё выключено, в ряд не пишется).
    Цель gamma — RV (`pr["y"]`), не положительная в обучении — отказ (ValueError); иначе цель — ln RV (`y`)."""
    if stage not in D.STAGES or member not in D.MEMBERS or b not in D.BS or X.shape[1] != D.N_INPUTS:
        raise ValueError(f"ступень {stage!r}, член {member!r}, b {b} или число входов {X.shape[1]} вне определения")
    sp = D.spec(stage, member, on)
    fit, _, test = P.split(pr, Y)
    drop = DB.drop_rows(pr["date"].to_numpy("datetime64[ns]"), fit, b, seed) if b > 0 else None
    use_b = fit if drop is None else fit[~np.isin(fit, drop)]
    use = reglam.drop_defect(use_b, irao_mask(pr)) if sp["irao"] else use_b
    DB.check_use(pr, use, test, Y, cut)
    gamma = sp["over"].get("objective") == "gamma"
    tgt = pr["y"].to_numpy(float) if gamma else y
    if gamma and not (tgt[use] > 0).all():
        raise ValueError(f"gamma: в обучении {int((tgt[use] <= 0).sum())} строк с RV ≤ 0 — версия не определена")
    w = D.time_weights(pr["date"].to_numpy()[use], D.border_of(Y)) if sp["weights"] else None
    t0 = time.time()
    m = fit_core(X[use], tgt[use], P.params(cols, seed, Y, sp["mono"], **sp["over"]), w)
    raw = m.predict(X[test], raw_score=True)
    fl = model_flags(m.booster_)
    check_flags(fl, D.expect_flags(stage, member, on))
    if sp["mono"] and fl["monotone"] != 7:
        raise ValueError(f"монотонность MON не дошла до модели: {fl['monotone']} из 7")
    if w is not None and abs(fl["root_weight"] - float(w.sum())) > 1e-4 * float(w.sum()):
        raise ValueError(f"веса не дошли до модели: корень дерева {fl['root_weight']}, сумма весов {float(w.sum())}")
    meta = {"member": member, "year": Y, "seed": seed, "b": b, "n_fit_split": int(len(fit)), "n_use": int(len(use)), "n_drop": 0 if drop is None else int(len(drop)),
            "n_irao": int(len(use_b) - len(use)), "frac_drop": 0.0 if drop is None else round(len(drop) / len(fit), 6), "n_trees": int(m.booster_.num_trees()), "wall_s": round(time.time() - t0, 1),
            "max_tp_fit": str(pr["tp"].iloc[use].max().date()), "max_date_test": str(pr["date"].iloc[test].max().date()), "n_test": int(len(test)), "n_inputs": len(cols), "objective": fl["objective"],
            "max_delta_step": fl["max_delta_step"], "weighted": int(w is not None), "w_min": 0.0 if w is None else float(w.min()), "w_sum": 0.0 if w is None else float(w.sum()),
            "monotone": fl["monotone"], "ln_f_min": float(raw.min()), "ln_f_max": float(raw.max())}
    return {"raw": raw, "meta": meta, "model": m}
