"""Р4-T23S: ряды кандидатов XGBoost h5 (X1…X4). Спецификация — как `T2-K-v.r2` (8 входов HARJ_D0, H0, ES patience 50 по блоку Y−1, без дообучения),
меняются только потолок деревьев и глубина. Блок ранней остановки в обучении не участвует (№ 99): `ctx.block(Y−1)` делит пары по t⁺."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import ctx as C, steps
from models_v2.gl3v.t2.spec import H0
from models_v2.gl3v.us import spec as S


def hp_of(k: str) -> tuple:
    """(HP, потолок деревьев): H0 с заданной глубиной. Для проверки вложения — cap = steps.CAP, глубина 6."""
    cap, depth = S.CAND[k][2]
    return {**H0, "max_depth": depth}, cap


def make_ctx():
    return C.Ctx(S.H, "mix", False, True, scope="full")


def step(ctx, Y: int, seed: int, hp: dict, cap: int) -> pd.DataFrame:
    """Шаг Y: как `steps.step` при split p1, target abs (блок Y−1, ES, без дообучения), потолок cap."""
    t, valid = ctx.target("abs")
    te = ctx.test(Y, np.ones(ctx.n, dtype=bool))
    tr, va = ctx.block(Y - 1, valid)
    assert ctx.tp[tr].max() <= np.datetime64(f"{Y - 2}-12-31") and ctx.tp[va].max() <= np.datetime64(f"{Y - 1}-12-31"), "блок ES вне t⁺"
    m, n, _ = steps.fit_es(ctx.X, t, tr, va, hp, seed, cap)
    F0 = ctx.back("abs", steps.predict(m, ctx.X, te, n), te)
    return pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": F0, "F": F0, "trees": n, "seed": seed})


def series(ctx, k: str, seed: int, years=S.YEARS, hp_cap: tuple | None = None) -> pd.DataFrame:
    hp, cap = hp_cap or hp_of(k)
    return pd.concat([step(ctx, Y, seed, hp, cap) for Y in years], ignore_index=True)


def compute(k: str) -> None:
    """Три зерна ряда k; регистрация обязана быть; готовый файл не перезаписывается (отказ)."""
    S.registered(k)
    ps = S.paths(k)
    if any(p.exists() for p in ps):
        raise SystemExit(f"US.{k}: ряд уже записан — перезапись запрещена")
    cx, secs = make_ctx(), {}
    for seed, p in zip(S.SEEDS, ps):
        t0 = time.time()
        df = series(cx, k, seed)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)
        secs[str(seed)] = round(time.time() - t0, 1)
    hp, cap = hp_of(k)
    meta = {"id": f"US.{k}", "h": S.H, "hp": hp, "cap": cap, "features": list(cx.cols), "seeds": list(S.SEEDS), "secs": secs,
            "code_sha": S.code_sha("XGB"), "params_sha": S.params_sha(k), "years": list(S.YEARS)}
    (S.OUT / f"Us.{k}.h5.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))


