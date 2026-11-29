"""T2S4 (XGBoost h22 K3: глубина и зерно, `LIST_X22.md`) — движок обучения; им же пользуется `t2s3` (XGBoost h1, `LIST_X1.md`).

Модель якоря A (A = 2017 + ⌊(Y−2017)/k⌋·k, k = `cfg.refit`) обучается строго по закрытым парам до A:
с ES — блок ES год A−1 (t⁺ ≤ 31.12.(A−1)), обучение t⁺ ≤ 31.12.(A−2) (№ 99); с фиксированным числом деревьев (`cfg.fixed`) — на всех
парах t⁺ ≤ 31.12.(A−1), без блока и без ES. Прогноз года Y ≥ A берёт модель своего якоря. Ступень «без упрощения» совпадает с рядом базы побитно.
Закрытые `t2/*` только импортируются.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t2 import ctx as C, steps

NJOBS = 4  # потоки XGBoost по распоряжению дирижёра (вместо 1 в карточках); побитность с рядами базы проверяет тест вложения
COLS = {"F1": ["rv_m0"], "ALL": None}  # F1 — единственный вход K3; ALL — все 234 признака T2-FULL


@dataclass(frozen=True)
class Cfg:
    """Полная спецификация ступени: горизонт, входы, глубина, потолок ES, число деревьев без ES, период переобучения (лет), зёрна."""
    h: int
    cols: str
    depth: int
    cap: int
    fixed: int | None
    refit: int
    seeds: tuple


def hp_of(cfg: Cfg) -> dict:
    """HP диссертации (`params_h{h}.json` без числа деревьев) с глубиной ступени."""
    return {**steps.hp_json(cfg.h), "max_depth": cfg.depth, "n_jobs": NJOBS}


def anchor(Y: int, k: int) -> int:
    return 2017 + (Y - 2017) // k * k


def make_ctx(h: int):
    return C.Ctx(h, "mix", False, h != 1, scope="full")


def inputs(ctx, cfg: Cfg) -> np.ndarray:
    names = COLS[cfg.cols]
    return ctx.X if names is None else ctx.X[:, [ctx.cols.index(c) for c in names]]


def leaves(m, n: int) -> int:
    """Число листьев первых n деревьев — число оцениваемых параметров (43)."""
    d = m.get_booster().trees_to_dataframe()
    return int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum())


def fit_anchor(ctx, X, t, valid, cfg: Cfg, A: int, seed: int) -> tuple:
    """(модель, число деревьев, сведения) якоря A. Блок ES не входит в обучение (№ 99), обучение не видит пар с t⁺ после якоря."""
    hp = hp_of(cfg)
    if cfg.fixed is None:
        tr, va = ctx.block(A - 1, valid)
        assert ctx.tp[tr].max() <= np.datetime64(f"{A - 2}-12-31") and ctx.tp[va].max() <= np.datetime64(f"{A - 1}-12-31"), "блок ES вне t⁺"
        assert not np.intersect1d(tr, va).size, "блок ES входит в обучение (№ 99)"
        t0 = time.perf_counter()
        m, n, _ = steps.fit_es(X, t, tr, va, hp, seed, cfg.cap)
    else:
        tr = ctx.full(A, valid)
        assert ctx.tp[tr].max() <= np.datetime64(f"{A - 1}-12-31"), "обучение с t⁺ после якоря"
        t0 = time.perf_counter()
        m, n = steps.fit_n(X, t, tr, hp, seed, cfg.fixed), cfg.fixed
    return m, n, {"anchor": A, "seed": seed, "trees": int(n), "leaves": leaves(m, n), "fit_sec": round(time.perf_counter() - t0, 3)}


def series(ctx, cfg: Cfg, seed: int, years) -> tuple:
    """(таблица date, ticker, step, y, F0, F, trees, seed, rv_m0; сведения о моделях). Модель якоря строится один раз."""
    t, valid = ctx.target("abs")
    X, models, fr = inputs(ctx, cfg), {}, []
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


def refuse_overwrite(paths) -> None:
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise SystemExit(f"ряд уже записан, перезапись запрещена (новая спецификация — новый id): {ex}")


def compute(cfg: Cfg, paths: list, years, meta_path: Path, meta: dict) -> None:
    """Ряды по зёрнам `cfg.seeds` в `paths`, мета — в `meta_path`. Готовый ряд не перезаписывается; регистрацию проверяет вызывающий до вызова."""
    assert len(paths) == len(cfg.seeds)
    refuse_overwrite(list(paths) + [meta_path])
    Path(paths[0]).parent.mkdir(parents=True, exist_ok=True)
    cx, info = make_ctx(cfg.h), []
    for seed, p in zip(cfg.seeds, paths):
        df, inf = series(cx, cfg, seed, years)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        df.to_parquet(Path(p).with_suffix(".tmp"))
        os.replace(Path(p).with_suffix(".tmp"), p)
        info += inf
    Path(meta_path).write_text(json.dumps({**meta, "cfg": asdict(cfg), "hp": hp_of(cfg), "models": info, "years": list(years)}, indent=1, sort_keys=True, default=str))
