"""Р5-SIMPXGB: расчёт рядов ступеней упрощения XGBoost (карточка `T2/S2/S2_CARD.md`).

Ступень «без упрощения» (F8, глубина и потолок базы, переобучение каждый год) совпадает с записанным рядом базы побитно: те же `steps.fit_es` / `steps.predict`.
Модель года-якоря A (A = 2017 + ⌊(Y−2017)/k⌋·k) обучается строго по закрытым парам до A: блок ES — год A−1 (t⁺ ≤ 31.12.(A−1)), обучение t⁺ ≤ 31.12.(A−2) (№ 99);
фиксированное число деревьев — на всех парах t⁺ ≤ 31.12.(A−1) без ES. Прогноз года Y ≥ A берёт модель своего якоря.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import ctx as C, steps
from models_v2.gl3v.t2.spec import H0
from models_v2.gl3v.t2s2 import spec as S


def hp_of(cfg: S.Cfg) -> dict:
    """HP базы (H0 для h5; HP диссертационного файла h22 без числа деревьев) с глубиной ступени."""
    base = dict(H0) if cfg.h == 5 else steps.hp_json(cfg.h)
    return {**base, "max_depth": cfg.depth}


def anchor(Y: int, k: int) -> int:
    return 2017 + (Y - 2017) // k * k


def make_ctx(h: int):
    return C.Ctx(h, "mix", False, True, scope="full")


def inputs(ctx, cfg: S.Cfg) -> np.ndarray:
    """Матрица входов ступени: столбцы группы `cfg.cols` в порядке списка (F8 = исходная матрица)."""
    return ctx.X[:, [ctx.cols.index(c) for c in S.COLS[cfg.cols]]]


def leaves(m, n: int) -> int:
    """Число листьев первых n деревьев — число оцениваемых параметров (43)."""
    d = m.get_booster().trees_to_dataframe()
    return int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum())


def fit_anchor(ctx, X, t, valid, cfg: S.Cfg, A: int, seed: int) -> tuple:
    """(модель, число деревьев, сведения) года-якоря A."""
    hp = hp_of(cfg)
    if cfg.fixed is None:
        tr, va = ctx.block(A - 1, valid)
        assert ctx.tp[tr].max() <= np.datetime64(f"{A - 2}-12-31") and ctx.tp[va].max() <= np.datetime64(f"{A - 1}-12-31"), "блок ES вне t⁺"
        t0 = time.perf_counter()
        m, n, _ = steps.fit_es(X, t, tr, va, hp, seed, cfg.cap)
    else:
        tr = ctx.full(A, valid)
        assert ctx.tp[tr].max() <= np.datetime64(f"{A - 1}-12-31"), "обучение с t⁺ после якоря"
        t0 = time.perf_counter()
        m, n = steps.fit_n(X, t, tr, hp, seed, cfg.fixed), cfg.fixed
    return m, n, {"anchor": A, "seed": seed, "trees": int(n), "leaves": leaves(m, n), "fit_sec": round(time.perf_counter() - t0, 3)}


def series(ctx, cfg: S.Cfg, seed: int, years=S.YEARS) -> tuple:
    """(таблица date, ticker, step, y, F0, F, trees, seed; сведения о моделях). Модель якоря строится один раз."""
    t, valid = ctx.target("abs")
    X, models, fr = inputs(ctx, cfg), {}, []
    for Y in years:
        A = anchor(Y, cfg.refit)
        if A not in models:
            models[A] = fit_anchor(ctx, X, t, valid, cfg, A, seed)
        m, n, _ = models[A]
        te = ctx.test(Y, np.ones(ctx.n, dtype=bool))
        F0 = ctx.back("abs", steps.predict(m, X, te, n), te)
        fr.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": F0, "F": F0, "trees": n, "seed": seed}))
    return pd.concat(fr, ignore_index=True), [v[2] for v in models.values()]


def compute(k: str, cfg: S.Cfg) -> None:
    """Три зерна ступени k; регистрация обязана быть; готовый ряд не перезаписывается (отказ)."""
    S.registered(k, cfg)
    ps = S.paths(k, cfg.h)
    if any(p.exists() for p in ps):
        raise SystemExit(f"T2S2.{k} h{cfg.h}: ряд уже записан — перезапись запрещена")
    S.OUT.mkdir(parents=True, exist_ok=True)
    cx, info = make_ctx(cfg.h), []
    for seed, p in zip(S.SEEDS, ps):
        df, inf = series(cx, cfg, seed)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)
        info += inf
    meta = {"id": f"T2S2.{k}", "h": cfg.h, "cfg": cfg.__dict__, "hp": hp_of(cfg), "features": S.COLS[cfg.cols], "models": info,
            "code_sha": S.code_sha(), "params_sha": S.params_sha(k, cfg), "years": list(S.YEARS)}
    (S.OUT / f"{k}_h{cfg.h}.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
