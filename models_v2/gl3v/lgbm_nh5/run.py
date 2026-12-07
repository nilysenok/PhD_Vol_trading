"""Счёт dev (t⁺ ≤ 31.12.2021): входы с предикатом даты, обучения видов, слои версии (КЛ1 PIT → срез) действующим кодом `lgbm_h5a`, сверка с сохранённым dev-рядом.

Слои не переписаны: `lgbm_h5a.frames.seed_frame` (КЛ1), `layer.attach/slice_stage`, `dev.staged/series_of`. Ряд вида — `DEV_<вид>.parquet` (F_s*, G_s*, w_s* по зёрнам).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import access
from models_v2.gl3v.lgbm_h5a import dev as h5dev, frames as h5frames, layer, read as h5read, spec as h5spec
from models_v2.gl3v.lgbm_nh5 import fit, opora, spec
from models_v2.gl3v.lgbm_t19 import h5 as t19h5
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s4 import fit as lf


@dataclass
class World:
    spec: dict
    pr: pd.DataFrame
    Xs: np.ndarray
    ylog: np.ndarray
    m: pd.DataFrame  # опора в порядке строк пар
    panel: pd.DataFrame
    anchors: pd.DataFrame
    log: list


def load(ext=spec.EXT, op_path=spec.OPORA, paths: h5spec.Paths | None = None, scope: str = "dev") -> World:
    """Пары и матрица h5 (15 входов F15) с предикатом даты при чтении (dev: ≤ 2021-12-31; full: ≤ 2026-02-03), панель RV и якоря m252, опора строк пар."""
    log: list = []
    paths, bound = paths or h5spec.Paths(), spec.CUT_DEV if scope == "dev" else spec.LIMIT
    sp = t19h5.spec_of(ext)
    with access.source(ext, bound + pd.Timedelta(days=1)) as sh:
        pr, X, y, cols = eng.matrix(spec.H, sp["feat"], scope)
    log.extend(sh.calls)
    if pr["date"].max() > bound or pr["tp"].max() > bound:
        raise h5read.Refusal(f"пары позже {bound.date()}")
    idx = lf.sel_idx(cols, spec.GROUP)
    P = h5frames.panel(paths, bound, False, log)
    m = opora.attach(pr, opora.read(op_path, bound, log))
    return World(sp, pr, X[:, idx], y, m, P, layer.anchor_m252(P), log)


def raw_frames(W: World, view: str, years=spec.DEV_YEARS, seeds=spec.SEEDS) -> tuple:
    """(сырые ряды по зёрнам, мета обучений) вида на годах `years`."""
    D = fit.Design(W.Xs, W.ylog, W.m, view)
    out, meta = [], []
    for s in seeds:
        d, mt = fit.raw_series(W.pr, D, W.spec, s, years)
        out.append(d)
        meta += mt
    return out, meta


def layered(W: World, raws: list, bound=spec.CUT_DEV) -> list:
    """Кадры зёрен после КЛ1 PIT и среза (код версии): столбцы F, G, w."""
    fr = []
    for d in raws:
        z = h5frames.seed_frame(d, W.panel)
        fr.append(layer.attach(h5read.guard_frame(z, bound, False, "вид"), W.anchors))
    return h5dev.staged(fr)


def run_view(W: World, view: str, years=spec.DEV_YEARS, bound=spec.CUT_DEV) -> tuple:
    """(таблица ряда по зёрнам, мета обучений, секунды)."""
    t0 = time.time()
    raws, meta = raw_frames(W, view, years)
    return h5dev.series_of(layered(W, raws, bound)), meta, round(time.time() - t0, 1)


def compare_ref(S: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Сверка с сохранённым dev-рядом версии: ключи, tp, rv и max |Δ ln| по F и G на зёрнах и ансамбле."""
    keys = len(S) == len(ref) and all((S[c].to_numpy() == ref[c].to_numpy()).all() for c in ("date", "ticker", "tp"))
    if not keys:
        return {"keys_equal": False, "max": float("nan")}
    d = {}
    for col in ("F", "G"):
        per = {s: float(np.max(np.abs(np.log(S[f"{col}_s{s}"].to_numpy(float)) - np.log(ref[f"{col}_s{s}"].to_numpy(float))))) for s in spec.SEEDS}
        ens = float(np.max(np.abs(np.mean([np.log(S[f"{col}_s{s}"].to_numpy(float)) for s in spec.SEEDS], axis=0)
                                  - np.mean([np.log(ref[f"{col}_s{s}"].to_numpy(float)) for s in spec.SEEDS], axis=0))))
        d[col] = {**per, "ens": ens}
    rv = float(np.max(np.abs(S["rv"].to_numpy(float) - ref["rv"].to_numpy(float))))
    return {"keys_equal": True, "rv_max": rv, **d, "max": max(max(v.values()) for v in d.values())}


def known_answer(W: World) -> tuple:
    """Гейт G2: вид N (без опоры) на тех же 9 обучениях = сохранённый dev-ряд H5-7.SREZ (допуск 1e-12)."""
    S, meta, sec = run_view(W, "N")
    ref = pd.read_parquet(spec.REF_SERIES)
    return S, compare_ref(S, ref), meta, sec
