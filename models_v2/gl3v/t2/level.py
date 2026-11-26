"""Поправка уровня X5 (S1–S4): остатки только внутренних блоков шага Y (обучение блока b — пары t⁺ ≤ 31.12.(b−1)), вне обучения подгонки."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import core, steps
from models_v2.gl3v.t2.spec import Spec

LEVELS = ("S1", "S2", "S3", "S4")


def block_f0(ctx, sp: Spec, Y: int, seed: int, hp: dict) -> list:
    """По блокам b = Y−K…Y−1: (F0 на валидации блока, RV дня t+h цели шкалы О) — модель блока с ES patience 50 (потолок по схеме)."""
    t, valid = ctx.target(sp.target)
    cap = steps.json_cap(ctx.h) if sp.trees == "es_json" else steps.CAP
    out = []
    for b in ctx.blocks(Y):
        tr, va = ctx.block(b, valid)
        m, n, _ = steps.fit_es(ctx.X, t, tr, va, hp, seed, cap)
        f0 = ctx.back(sp.target, steps.predict(m, ctx.X, va, n), va)
        ok = ctx.y[va] > 0
        out.append((f0[ok], ctx.y[va][ok]))
    return out


def factor(level: str, blocks: list) -> float:
    """Множитель F = factor·F0: S1 exp(s²/2), s² — дисперсия ln-остатков последнего блока; S2 — (1,4826·MAD)²; S3 — дисперсия по всем блокам; S4 — среднее RV/F0."""
    e = [np.log(y / f) for f, y in blocks]
    if level == "S1":
        return float(np.exp(np.var(e[-1]) / 2.0))
    if level == "S2":
        r = e[-1]
        return float(np.exp((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2 / 2.0))
    if level == "S3":
        return float(np.exp(np.var(np.concatenate(e)) / 2.0))
    if level == "S4":
        return float(np.mean(np.concatenate([y / f for f, y in blocks])))
    raise ValueError(level)


def apply(ctx, sp: Spec, seed: int, df: pd.DataFrame, level: str, years=core.YEARS) -> pd.DataFrame:
    """Копия ряда df (результат state без уровня) с F = factor_Y·F0; множитель по шагам записан в столбец `factor`."""
    out = df.copy()
    out["factor"] = 1.0
    for Y in years:
        hp = steps.hp_for(sp, ctx.h, Y)
        k = factor(level, block_f0(ctx, sp, Y, seed, hp))
        mask = out["step"] == Y
        out.loc[mask, "factor"] = k
        out.loc[mask, "F"] = out.loc[mask, "F0"] * k
    return out
