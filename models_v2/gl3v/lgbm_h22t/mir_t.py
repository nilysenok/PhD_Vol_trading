"""Среда оценки листа и известный ответ: кадр dev с календарём «как известно на d» (`lgbm_h22m.pipeline`, база ENS.K), зёрна F3 (`n42…n44`), воспроизведение ENS.K и шагов общих моделей.

Строка 1 счёта — база ENS.K: М17 dev 0,434424 и побитное совпадение с сохранённым dev-рядом `H22-11.ENS.K.h22.dev.parquet` (читается только dev-файл). Слои — `lgbm_h22c.env.Env` через `FullEnv` без правки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import pipeline, window as W
from models_v2.gl3v.lgbm_h22n import ens, known
from models_v2.gl3v.lgbm_h22t import reglam as rg, rjady, shagi_t

CAND = W.CANDS["H22-11.ENS.K"]
M17_BASE, M17_TOL = 0.434424, 5e-7
SAVED = {"F3": ("T3c3.NOES.h22.s{}.parquet", 42, (2017, 2021)), "MON": ("T3c11.M22.h22.s{}.parquet", 42, (2017,))}


def build_env(root, log: list | None = None) -> tuple:
    """(e, f_base, S): среда слоёв с PIT-календарём, финальный ряд ENS.K (код ворот), ряды ENS.pre / ENS.ALL / по зёрнам тем же кодом слоёв (для сверки и сравнения)."""
    o = pipeline.build(root, W.DEV, CAND, "pit", log)
    e, D, S = o["e"], o["e"].D, {}
    for s in rg.SEEDS:
        D[f"n{s}"] = load.geo(root, [load.T3 + f"T3c3.NOES.h22.s{s}.parquet"], D, log)
    mon_s = {s: D[f"m{s}"].to_numpy() for s in rg.SEEDS}
    ens.add_series(e, S, "ENS", D["mon"].to_numpy(), mon_s, 0.0)
    return e, o["f"], S


def base_line(root) -> dict:
    """Воспроизведение базы: М17 dev, max |Δ ln F| к сохранённому dev-ряду ENS.K и к ряду слоёв этого листа (ENS.ALL)."""
    log: list = []
    e, f, S = build_env(root, log)
    D = e.D
    ref = pd.read_parquet(W.Paths(CAND).dev_series)
    mx, eq = run.dev_diff(D, f, ref, same_keys=True)
    mine = float(np.abs(np.log(S["ENS.ALL"]) - np.log(f)).max())
    return {"m17": run.m17_of(D, f, run.YEARS_DEV), "dlnf_saved": mx, "bit_saved": eq, "dlnf_layers": mine, "rows": len(D), "reads": log}


def known_answer(root, w=None) -> tuple:
    """Общая модель без исключения воспроизводит сохранённые ряды побитно: F3 (NOES s42, шаги 2017 и 2021), MON (M22 s42, шаг 2017). (все ли побитно, строки отчёта)."""
    pr, X, y, cols, excl = w or rjady.world(root)
    lines, ok = [], True
    for kind, (pat, seed, years) in SAVED.items():
        saved = load.read_series(root, load.T3 + pat.format(seed))
        for Y in years:
            mine = shagi_t.global_step(kind, pr, X, y, cols, Y, seed, excl)["test"]
            d, keys_ok, bit = known.diff(mine, saved[saved["date"].dt.year == Y])
            lines.append(f"known: {kind} seed {seed} год {Y}: строк {len(mine)}, max |Δ ln F| = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
            ok = ok and keys_ok and bit and d == 0.0
    return ok, lines
