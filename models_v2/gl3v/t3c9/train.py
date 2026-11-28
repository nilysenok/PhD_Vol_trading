"""T3, цикл 9: обучение ступеней AG (два подотрезка), MK (рыночные признаки), LV (уровень) на основе NOES (`T3c3.fit_noes`, n = n_json, без остановки) и их контролей к2.

Закрытые `t3/*`, `t3c3/*` только импортируются. После регистрации этот файл не правится.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t3 import c2core
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c9 import feats

EPS = feats.EPS
_P: dict = {}


def panel(scope: str) -> pd.DataFrame:
    """Панель mix (rv и цели — диссертации); кэш в процессе. Отсечка scope — в `data.load` (dev: даты и t⁺ ≤ 2021-12-31)."""
    if scope not in _P:
        _P.clear()
        _P[scope] = data.load(scope, "mix")
    return _P[scope]


def inputs(scope: str):
    """(pr, X, y): пары h = 22 основы NOES (234 признака, y = ln(RV дня t+22 + eps)); строки отсортированы по (ticker, date)."""
    pr, X, y, _, _, _ = c2core.matrix2(22, "mix_med", "ln", scope)
    return pr, X, y


def block_y(pr: pd.DataFrame, scope: str):
    """(ln yn, ln yf) по строкам pr; значения конечны и положительны (подотрезки целиком внутри [t+1, t+22], последняя сессия t⁺)."""
    B = feats.block_targets(panel(scope))
    v = feats.attach(pr, B, ("yn", "yf"))
    assert np.isfinite(v).all() and (v > 0).all(), "цель подотрезка не определена"
    return np.log(v[:, 0] + EPS), np.log(v[:, 1] + EPS)


def extra_cols(step: str, pr: pd.DataFrame, scope: str, lag: int = 0) -> np.ndarray:
    """Новые столбцы ступени MK / LV по строкам pr; родные пропуски остаются NaN (LightGBM берёт их сам, константа не подставляется — Д4)."""
    if step == "MK":
        return feats.attach(pr, feats.market_features(panel(scope), lag), feats.MK_COLS)
    return feats.attach(pr, feats.level_features(panel(scope), lag), feats.LV_COLS)


def combine(near: pd.DataFrame, far: pd.DataFrame) -> pd.DataFrame:
    """Агрегат AG: F = 5/22 · F_near + 17/22 · F_far (уровни RV); ключи и факт RV обязаны совпасть; fn, ff — составные части."""
    k = ["date", "ticker"]
    assert (near[k].to_numpy() == far[k].to_numpy()).all() and np.allclose(near["rv"], far["rv"], rtol=1e-12), "части агрегата на разных строках"
    out = near[k + ["rv"]].copy()
    out["f"] = feats.W_NEAR * near["f"].to_numpy() + feats.W_FAR * far["f"].to_numpy()
    return out.assign(fn=near["f"].to_numpy(), ff=far["f"].to_numpy())


def _fits(pr, X, y, spec, seed, years):
    parts = [f3.fit_noes(pr, X, y, Y, spec, seed) for Y in years]
    return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts]


def forecast(step: str, seed: int, scope: str, years=None, lag: int = 0, spec=None):
    """(кадр ряда, метаданные шагов, число признаков). lag ≠ 0 — контроль к2: AG — цель ближнего подотрезка сдвинута внутри бумаги на lag строк;
    MK — рыночный ряд сдвинут на lag дат; LV — столбцы уровня сдвинуты внутри бумаги на lag строк."""
    spec = spec or f3.noes_spec()
    pr, X, y = inputs(scope)
    years = years or list(wf.STEPS[scope])
    if step == "AG":
        yn, yf = block_y(pr, scope)
        if lag:
            yn = feats.roll_within(yn, pr["ticker"].to_numpy(), lag)
        (fn, mn), (ff, mf) = _fits(pr, X, yn, spec, seed, years), _fits(pr, X, yf, spec, seed, years)
        return combine(fn, ff), {"near": mn, "far": mf}, X.shape[1]
    X2 = np.hstack([X, extra_cols(step, pr, scope, lag)])
    fc, meta = _fits(pr, X2, y, spec, seed, years)
    return fc, meta, X2.shape[1]
