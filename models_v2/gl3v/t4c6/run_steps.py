"""Р5-T4C6R: применение одной ступени или контроля цикла 6 к входному ряду ln F слота — над готовыми `h1_walk`, `h5_rb`, `h5_ag`, `h5_run`, `h22_lvl`, `h22_sb`.

`apply(ctx, name, lf, seed)` -> ln F (массив по строкам ключа). seed (1…19) — контроль к2: вход ступени переставлен блоками (признак N1/G2 — по 22 сессии бумаги; признаки RB и ln F_it — по 22 внутри бумаги;
b SB — по 66 дат общего календаря), без `np.roll`. Ступени без перестановки (ZY, ZYpool: уровень, а не момент, карточка h22 разд. 5) при seed возвращаются без изменения.
Контроли: N1p, G2p — сдвиг признака на 252 сессии; RBp, AGp — сдвиг на 252 строки бумаги; SBp — сдвиг b на 252 даты календаря; CL — КЛ3 по пулу (только уровень). RBp считается бустингом RB.
Суффикс `:no67`, `:no3` у RB — справочные абляции признаков (карточка h5 разд. 5): без рынка (6–7) и без рычага (3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit as KP
from models_v2.gl3v.t4c6 import h1_walk as W1, h5_ag as AG, h5_rb as RB, h5_run as R5, h22_lvl as LV, h22_sb as SB
from models_v2.gl3v.t4c5 import run_in as RI5

PERM = {"N1", "G2", "RB", "RBlin", "AG", "AG0", "SB"}
DROP = {"no67": [5, 6], "no3": [2]}


def permutable(name: str) -> bool:
    return name.split(":")[0] in PERM


def _cached(ctx: dict, key: tuple, fn):
    if key not in ctx["cache"]:
        ctx["cache"][key] = fn()
    return ctx["cache"][key]


def _x_rb(ctx: dict, fr, control: str | None, seed: int | None, drop: str | None) -> np.ndarray:
    X = _cached(ctx, ("rb", control, seed), lambda: R5.rb_matrix(fr, ctx["panel"], control, seed))
    return X if drop is None else np.delete(X, DROP[drop], axis=1)


def _ag(ctx: dict, fr, imp: bool, control: str | None, seed: int | None) -> np.ndarray:
    return _cached(ctx, ("ag", imp, control, seed), lambda: R5.ag_lnit(fr, ctx["panel"], ctx["s1"], ctx["imp"] if imp else None, control, seed))


def _h5(ctx: dict, name: str, fr, seed: int | None) -> np.ndarray:
    base, _, drop = name.partition(":")
    ctl = "perm" if seed is not None else None
    if base in ("RB", "RBlin", "RBp"):
        fit = RB.run_rblin if base == "RBlin" else RB.run_rb
        return fit(fr, _x_rb(ctx, fr, "shift" if base == "RBp" else ctl, seed, drop or None))[0]
    if base in ("AG", "AG0", "AGp"):
        return AG.walk_ag(fr, _ag(ctx, fr, base != "AG0", "shift" if base == "AGp" else ctl, seed))[0]
    raise KeyError(f"неизвестная ступень h5 {name!r}")


def _h22(ctx: dict, name: str, fr, lf: np.ndarray, seed: int | None) -> np.ndarray:
    key, steps, obs = ctx["key"], ctx["steps"], ctx["obs"]
    if name in ("ZY", "ZYpool"):
        own = LV.level_own(key, obs)
        return LV.zy_walk(key, steps, lf, own if name == "ZY" else LV.level_pool(key, obs, own))[0]
    if name == "CL":
        return LV.cl_walk(key, lf)
    b = ctx["b"]
    if name == "SB":
        return SB.sb_walk(key, steps, lf, b if seed is None else SB.perm_b(key, b, seed=seed))[0]
    if name == "SBp":
        return SB.sb_walk(key, steps, lf, SB.shift_b(key, b), require=False)[0]
    raise KeyError(f"неизвестная ступень h22 {name!r}")


def kl1_ref(ctx: dict) -> np.ndarray:
    """Справочно (h22, карточка разд. 6): B0 + КЛ1 по пулу (`kal.pit`, закрытые пары); диагностика вне (24), не ступень и не пара реестра."""
    key = ctx["key"]
    df = pd.DataFrame({"date": key["date"].to_numpy(), "ticker": key["ticker"].to_numpy(), "rv": key["y"].to_numpy(float), "f": np.exp(ctx["b0"]), "tp": key["tp"].to_numpy()})
    return ctx["b0"] + np.log(KP.factor(df, "KL1"))


def apply(ctx: dict, name: str, lf: np.ndarray, seed: int | None = None) -> np.ndarray:
    h, key = ctx["h"], ctx["key"]
    lf = np.asarray(lf, float)
    if h == 22:
        return _h22(ctx, name, key, lf, seed if permutable(name) else None)  # ZY, ZYpool: уровень не переставляется — ступень применяется как есть
    fr = RI5.frame(key, lf)
    if h == 1:
        if name not in ("N1", "N1p", "G2", "G2p"):
            raise KeyError(f"неизвестная ступень h1 {name!r}")
        return W1.run_step(name + "k" if seed is not None else name, fr, ctx["feat"], lf, steps=ctx["steps"], seed=seed)[0]
    return _h5(ctx, name, fr, seed)
