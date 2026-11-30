"""T2S6: движок XGBoost h22 для листа устойчивости (`S6_CARD.md`) — тот же ряд, что `t2s5`/`t2s4`, плюс объявленные карточкой изменения:
min_child_weight, reg_lambda, subsample, сдвиг даты переоценки на месяцы назад (диагностика).

Модель якоря A (A = 2017 + ⌊(Y−2017)/k⌋·k, k = `cfg.refit`) обучается строго по закрытым парам до A: с ES — блок ES год A−1 (t⁺ ≤ 31.12.(A−1)), обучение t⁺ ≤ 31.12.(A−2) (№ 99, № 228);
с фиксированным числом деревьев — на всех парах t⁺ ≤ 31.12.(A−1), без ES. Сдвиг `shift = s > 0`: все границы t⁺ отодвинуты на s месяцев назад (переоценка проведена на s месяцев раньше;
вперёд не считается — заглядывание). Без изменений ступень совпадает с рядом `T2S4.Kc` побитно (тест вложения). Закрытые `t2/*`, `t2s5/*` только импортируются.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import steps
from models_v2.gl3v.t2s5 import calc as c5

make_ctx, anchor, input_idx, leaves, refuse_overwrite, NJOBS = c5.make_ctx, c5.anchor, c5.input_idx, c5.leaves, c5.refuse_overwrite, c5.NJOBS


@dataclass(frozen=True)
class Cfg(c5.Cfg):
    """Спецификация `t2s5.calc.Cfg` + объявленные изменения: min_child_weight, reg_lambda, subsample (None — HP диссертации), рамка калибровки (`cal`), сдвиг переоценки (мес.)."""
    mcw: float | None = None
    lam: float | None = None
    sub: float | None = None
    cal: str = "KL0"
    shift: int = 0


def hp_of(cfg: Cfg) -> dict:
    """HP диссертации (`params_h22.json` без числа деревьев) с глубиной ступени и объявленными изменениями."""
    hp = {**steps.hp_json(cfg.h), "max_depth": cfg.depth, "n_jobs": NJOBS}
    for key, val in (("min_child_weight", cfg.mcw), ("reg_lambda", cfg.lam), ("subsample", cfg.sub)):
        if val is not None:
            hp[key] = val
    return hp


def cut(year: int, shift: int) -> np.datetime64:
    """Граница t⁺: 31.12.year, отодвинутая на `shift` месяцев назад (конец месяца). Вперёд (shift < 0) — заглядывание: отказ."""
    if shift < 0:
        raise ValueError("сдвиг переоценки вперёд не считается (заглядывание)")
    d = pd.Timestamp(int(year), 12, 31) - pd.DateOffset(months=int(shift))
    return np.datetime64(d.to_datetime64())


def blocks(ctx, valid, A: int, shift: int) -> tuple:
    """(обучение, блок ES) якоря A: обучение — t⁺ ≤ 31.12.(A−2), ES — даты года A−1 с t⁺ ≤ 31.12.(A−1); обе границы сдвинуты на `shift` месяцев."""
    tr = np.flatnonzero((ctx.tp <= cut(A - 2, shift)) & valid)
    va = np.flatnonzero((ctx.year == A - 1) & (ctx.tp <= cut(A - 1, shift)) & valid)
    assert len(tr) and len(va) and ctx.tp[tr].max() <= cut(A - 2, shift) and ctx.tp[va].max() <= cut(A - 1, shift), "блок ES вне t⁺"
    assert not np.intersect1d(tr, va).size, "блок ES входит в обучение (№ 99)"
    return tr, va


def fit_anchor(ctx, X, t, valid, cfg: Cfg, A: int, seed: int) -> tuple:
    """(модель, число деревьев, сведения) якоря A. Блок ES не входит в обучение (№ 99); обучение не видит пар с t⁺ после границы якоря (№ 228)."""
    hp = hp_of(cfg)
    if cfg.fixed is None:
        tr, va = blocks(ctx, valid, A, cfg.shift)
        t0 = time.perf_counter()
        m, n, _ = steps.fit_es(X, t, tr, va, hp, seed, cfg.cap)
    else:
        tr = np.flatnonzero((ctx.tp <= cut(A - 1, cfg.shift)) & valid)
        assert ctx.tp[tr].max() <= cut(A - 1, cfg.shift) and ctx.tp[tr].max() < np.datetime64(pd.Timestamp(A, 1, 1)), "обучение с t⁺ после якоря"
        t0 = time.perf_counter()
        m, n = steps.fit_n(X, t, tr, hp, seed, cfg.fixed), cfg.fixed
    return m, n, {"anchor": A, "seed": seed, "trees": int(n), "leaves": leaves(m, n), "fit_sec": round(time.perf_counter() - t0, 3)}


def series(ctx, cfg: Cfg, seed: int, years) -> tuple:
    """(таблица date, ticker, step, y, F0, F, trees, seed, rv_m0; сведения о моделях). Модель якоря строится один раз."""
    t, valid = ctx.target("abs")
    X, models, fr = ctx.X[:, input_idx(ctx, cfg)], {}, []
    for Y in years:
        A = anchor(Y, cfg.refit)
        if A not in models:
            models[A] = fit_anchor(ctx, X, t, valid, cfg, A, seed)
        m, n, inf = models[A]
        te = ctx.test(Y, np.ones(ctx.n, dtype=bool))
        if "pred_sec_sber" not in inf:
            sb = te[ctx.ticker[te] == "SBER"]
            t0 = time.perf_counter()
            steps.predict(m, X, sb, n)
            inf["pred_sec_sber"], inf["pred_year"] = round(time.perf_counter() - t0, 4), Y
        F0 = ctx.back("abs", steps.predict(m, X, te, n), te)
        fr.append(pd.DataFrame({"date": ctx.date[te], "ticker": ctx.ticker[te], "step": Y, "y": ctx.y[te], "F0": F0, "F": F0, "trees": n, "seed": seed, "rv_m0": ctx.m0[te]}))
    return pd.concat(fr, ignore_index=True), [v[2] for v in models.values()]


def compute(cfg: Cfg, paths: list, years, meta: dict) -> None:
    """Ряды по зёрнам `cfg.seeds` в `paths` (рядом — `.json` с мета); готовый ряд не перезаписывается; регистрацию проверяет вызывающий до вызова."""
    assert len(paths) == len(cfg.seeds)
    refuse_overwrite(list(paths) + [Path(p).with_suffix(".json") for p in paths])
    Path(paths[0]).parent.mkdir(parents=True, exist_ok=True)
    cx = make_ctx(cfg.h)
    names = [cx.cols[i] for i in input_idx(cx, cfg)]
    for seed, p in zip(cfg.seeds, paths):
        df, inf = series(cx, cfg, seed, years)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        Path(p).with_suffix(".json").write_text(json.dumps({**meta, "cfg": asdict(cfg), "hp": hp_of(cfg), "seed": seed, "features": names, "models": inf, "years": list(years)}, indent=1, sort_keys=True, default=str))
