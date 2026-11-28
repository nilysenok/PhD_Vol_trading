"""Р4-T23S: ряды кандидатов LightGBM h5 (L2, L3): спецификация `T3c6.U5s` (U5, 23 собственных признака), листьев в 4 и 8 раз меньше U5.
L1 — это `T3c6.U5s` цикла 6, не пересчитывается. Блок ранней остановки не входит в обучение (`eng.make_split`, очистка по t⁺)."""
from __future__ import annotations

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c6 import fit as f6
from models_v2.gl3v.us import spec as S


def spec_of(k: str) -> dict:
    """Спецификация U5 (full) с num_leaves = max(2 или 4, round(n / d)) на каждом шаге; для L1 (d = 2, минимум 4) — побитно `U5s`."""
    d = S.CAND[k][2]
    lo = 4 if d == 2 else 2
    return f6._leaves(f5.spec_of("U5", "full"), S.H, lambda n: max(lo, round(n / d)))


def forecast(k: str, seed: int, years=S.YEARS):
    spec = spec_of(k)
    pr, X, y, cols = eng.matrix(S.H, spec["feat"], "full")
    idx = f6.own_idx(cols)
    parts = [eng.fit_one(pr, X[:, idx], y, Y, spec, S.H, seed) for Y in years if Y in wf.STEPS["full"]]
    return pd.concat([q["test"] for q in parts], ignore_index=True), [q["meta"] for q in parts], [cols[i] for i in idx]


def compute(k: str) -> None:
    S.registered(k)
    ps = S.paths(k)
    if any(p.exists() for p in ps):
        raise SystemExit(f"US.{k}: ряд уже записан — перезапись запрещена")
    for seed, p in zip(S.SEEDS, ps):
        t0 = time.time()
        fc, steps, cols = forecast(k, seed)
        assert np.isfinite(fc["f"]).all() and (fc["f"] > 0).all()
        meta = {"id": f"US.{k}", "h": S.H, "seed": seed, "spec": spec_of(k), "features": cols, "sec": round(time.time() - t0, 1), "lightgbm": lgb.__version__,
                "code_sha": S.code_sha("LGB"), "params_sha": S.params_sha(k), "data_sha": keys.data_sha(), "years": list(S.YEARS), "steps": steps}
        fc.to_parquet(p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)
        p.with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=float))
