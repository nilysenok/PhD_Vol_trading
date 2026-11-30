"""T2S5: движок XGBoost h1, h5, h22 — ступени упрощения (`S5_CARD.md`). Входы — группы по смыслу, объявленные в карточке (не по важности).

Модель якоря A (A = 2017 + ⌊(Y−2017)/k⌋·k, k = `cfg.refit`) обучается строго по закрытым парам до A: с ES — блок ES год A−1 (t⁺ ≤ 31.12.(A−1)), обучение t⁺ ≤ 31.12.(A−2) (№ 99, № 228);
с фиксированным числом деревьев — на всех парах t⁺ ≤ 31.12.(A−1), без ES. Прогноз года Y ≥ A берёт модель своего якоря. Ступень «без упрощения» совпадает с рядом базы побитно (тест вложения).
Закрытые `t2/*` только импортируются. Мета ряда пишется по зёрнам рядом с `.parquet`.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import ctx as C, steps
from models_v2.gl3v.t2.spec import H0

NJOBS = 2  # потоки XGBoost по заданию листа (в карточках прежних листов 1; побитность с рядами базы проверяет `control`)
OWN = tuple(data.OWN_FEATURES)
IDX_RE = re.compile(r"^(rv|close|idx)_(MOEXMM|IMOEX|MOEXTL|MOEXEU|CNYRUB_TOM|RVI|MOEXCH|MOEXFN|MOEXCN|RGBI|MOEXOG)(_|$)")
GLOBAL_RAW = ("brent", "vix", "sp500", "gold", "dxy", "eem", "wti", "tbill_3m", "treasury_10y", "treasury_5y")
J8 = ["rv", "rv_w0", "rv_m0", "jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]  # ядро HAR-J h1 (`rv` = `rv_d0`)
SMALL = {"F8": list(data.HARJ_D0), "F7": [c for c in data.HARJ_D0 if c != "jump_annualized"], "F4": ["rv_d0", "rv_w0", "rv_m0", "jump"], "F3": ["rv_d0", "rv_w0", "rv_m0"], "F1": ["rv_m0"]}


@dataclass(frozen=True)
class Cfg:
    """Полная спецификация ступени: горизонт, группа входов, глубина, потолок ES, число деревьев без ES, период переобучения (лет), HP-набор (h0 | json), зёрна."""
    h: int
    cols: str
    depth: int
    cap: int
    fixed: int | None
    refit: int
    hp: str
    seeds: tuple


def split234() -> dict:
    """Четыре смысловые группы 234 входов h1: OWN 23, IDX 99, GLOBAL 80, MACRO 32 (порядок как в config.json)."""
    names = data.feature_names("diss")
    own = [c for c in names if c in set(OWN)]
    idx = [c for c in names if IDX_RE.match(c)]
    glob = [c for c in names if c in GLOBAL_RAW or c.startswith("yahoo_")]
    used = set(own) | set(idx) | set(glob)
    return {"OWN": own, "IDX": idx, "GLOBAL": glob, "MACRO": [c for c in names if c not in used]}


def full_cols(h: int) -> list:
    return list(data.HARJ_D0) if h != 1 else data.feature_names("diss") + ["rv_w0", "rv_m0"]


def group_names(key: str, h: int) -> list:
    """Имена входов группы `key` (объявлены в карточке): h1 — ALL, X202, X122, X23, J8; h5, h22 — F8, F7, F4, F3, F1."""
    if h == 1:
        g = split234()
        return {"ALL": data.feature_names("diss"), "X202": g["OWN"] + g["IDX"] + g["GLOBAL"], "X122": g["OWN"] + g["IDX"], "X23": g["OWN"], "J8": J8}[key]
    return SMALL[key]


def n_inputs(cfg: Cfg) -> int:
    return len(group_names(cfg.cols, cfg.h))


def hp_of(cfg: Cfg) -> dict:
    base = dict(H0) if cfg.hp == "h0" else steps.hp_json(cfg.h)
    return {**base, "max_depth": cfg.depth, "n_jobs": NJOBS}


def anchor(Y: int, k: int) -> int:
    return 2017 + (Y - 2017) // k * k


def make_ctx(h: int):
    return C.Ctx(h, "mix", h == 1, h != 1, scope="full")


def input_idx(ctx, cfg: Cfg) -> list:
    """Индексы входов группы в порядке столбцов матрицы (как у прежних листов); число найденных обязано равняться размеру группы."""
    want = set(group_names(cfg.cols, cfg.h))
    idx = [i for i, c in enumerate(ctx.cols) if c in want]
    assert len(idx) == len(want), "входов группы нет в матрице"
    return idx


def leaves(m, n: int) -> int:
    """Число листьев первых n деревьев — число оцениваемых параметров (43)."""
    d = m.get_booster().trees_to_dataframe()
    return int(((d["Feature"] == "Leaf") & (d["Tree"] < n)).sum())


def fit_anchor(ctx, X, t, valid, cfg: Cfg, A: int, seed: int) -> tuple:
    """(модель, число деревьев, сведения) якоря A. Блок ES не входит в обучение (№ 99); обучение не видит пар с t⁺ после якоря (№ 228)."""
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


def refuse_overwrite(paths) -> None:
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        raise SystemExit(f"ряд уже записан, перезапись запрещена (новая спецификация — новый id): {ex}")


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
