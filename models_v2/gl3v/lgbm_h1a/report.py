"""Сбор таблицы 2 × 2, контролей и строки H1-5 из записанных рядов (обучений нет). Только чтение рядов `data/regen/gl3v_lgbm/h1a/` и входов из `ext`.

Правила — карточки H1-1…H1-3, H1-5 и PORYADOK разд. 1 (зарегистрированы до счёта): слагаемое 0,5 %, ворота цепочки 1,5 %, (ж) «оба» лучше лучшей из одиночных.
Контроль (е): статистика — эффект ряда зерна 42 против парного ряда базы; p = (1 + #{контроль ≥ реальный}) / 21.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h1a import guard, metrics, shift, walk
from models_v2.gl3v.t3 import post

SEEDS = walk.SEEDS
BASE_M17 = 0.278139  # задание: сохранённый F2f dev


def load(cfg: str) -> dict:
    return {s: metrics.read(walk.series_path(cfg, s)) for s in SEEDS}


def base_check(ext: Path = guard.EXT) -> dict:
    """G3: М17 dev базы своим проходом и сохранённого F2f; |разность| и максимум |Δ ln f| по всем строкам и зёрнам."""
    mine, saved = load("BASE"), metrics.saved_f2f(ext)
    d = 0.0
    for s in SEEDS:
        a, b = mine[s].sort_values(["ticker", "date"]).reset_index(drop=True), saved[s].sort_values(["ticker", "date"]).reset_index(drop=True)
        if not (a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"])):
            raise RuntimeError(f"seed {s}: ключи базы расходятся с сохранённым рядом")
        d = max(d, float(np.abs(np.log(a["f"]) - np.log(b["f"])).max()))
    L = evalq.align({"mine": metrics.geo(mine), "saved": metrics.geo(saved)})
    mm, ms = metrics.m17(L, "mine"), metrics.m17(L, "saved")
    return {"m17_mine": mm, "m17_saved": ms, "diff_to_task": abs(mm - BASE_M17), "max_dln_f": d, "ok": abs(mm - BASE_M17) <= 1e-6}


def ctrl_gains(group: str, base: dict) -> tuple:
    """(реальный эффект seed 42, [эффекты 20 реализаций контроля], лаги)."""
    real = metrics.seed_gain(base, metrics.read(walk.series_path(group, 42)), 42)
    lg = shift.lags()
    cg = [metrics.seed_gain(base, metrics.read(walk.series_path(f"C{group}{k:02d}", 42)), 42) for k in range(shift.N_REAL)]
    return real, cg, lg


def config_row(cfg: str, base: dict, with_ctrl: bool) -> dict:
    r = metrics.compare(base, load(cfg))
    r["p_ctrl"], r["ctrl"] = None, None
    if with_ctrl:
        real, cg, lg = ctrl_gains(cfg, base)
        r["p_ctrl"], r["ctrl"] = metrics.control_p(real, cg), {"real42": real, "gains": cg, "lags": lg}
    r["cond"] = metrics.conditions(r, p_ctrl=r["p_ctrl"])
    r["cfg"] = cfg
    return r


def tr_k1p(ext: Path, seed: int) -> pd.DataFrame:
    """Ряд TR dev (`T3c10.TR`) с поправкой K1p той же функцией, что у базы (`t3.post.apply_k`)."""
    fc = metrics.read(ext / f"data/regen/gl3v/T3/T3c10.TR.h1.s{seed}.parquet")
    es = metrics.read(ext / f"data/regen/gl3v/T3/T3c10.TR.h1.es.s{seed}.parquet")
    return post.apply_k("K1p", fc, es)


def ens_row(base: dict, ext: Path = guard.EXT) -> dict:
    """H1-5: ln F = ½ ln F2f + ½ ln F_TR (вес назначен заранее); по зёрнам — пары (F2f_s, TR_s)."""
    out = {}
    for s in SEEDS:
        tr = tr_k1p(ext, s).sort_values(["ticker", "date"]).reset_index(drop=True)
        b = base[s].sort_values(["ticker", "date"]).reset_index(drop=True)
        if not (tr["date"].equals(b["date"]) and tr["ticker"].equals(b["ticker"])):
            raise RuntimeError(f"seed {s}: ключи TR и F2f расходятся")
        out[s] = b.assign(f=np.exp(0.5 * np.log(b["f"]) + 0.5 * np.log(tr["f"])))
    r = metrics.compare(base, out)
    r["cond"], r["cfg"], r["p_ctrl"], r["ctrl"] = metrics.conditions(r), "H1-5", None, None
    return r


def build(ext: Path = guard.EXT) -> dict:
    base = load("BASE")
    rows = {c: config_row(c, base, c in ("VOL", "BOTH")) for c in ("VOL", "RNG", "BOTH")}
    b = rows["BOTH"]
    best = min(rows["VOL"]["m17"], rows["RNG"]["m17"])
    b["cond"]["zh"] = bool(b["m17"] < best)
    b["gain_vs_best_single"] = (1 - b["m17"] / best) * 100
    return {"check": base_check(ext), "rows": rows, "ens": ens_row(base, ext), "m17_base": rows["VOL"]["m17_base"]}
