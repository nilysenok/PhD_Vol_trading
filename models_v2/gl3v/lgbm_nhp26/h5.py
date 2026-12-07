"""h5 `H5-NHS.DS`, шаг 2026: модель GF175 якоря 2025 (`t3s3.fit.model_year(2026, 2) = 2025`) обучается заново теми же функциями, что ряды `_add_` (`upr8.gbm.lgb_fit_model`, 175 деревьев, F15);
прогноз 2025 года сверяется с рядом `_add_`, прогноз 2026 дописывается. КЛ1 PIT и срез — код версии `lgbm_h5a`, затем слой `S` (`lgbm_nhs.forms.slay`). Всё пересчитывается по всем датам;
части 2017–2025 сверяются с рядами ворот (база D и версия D+S) по ln, 1e-12.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import guard, spec

SEEDS = (42, 43, 44)


def raw_2026(root: Path) -> tuple:
    """({зерно: ряд GF175 за 2025 и 2026 годы}, мета): панель и признаки читаются с предикатом даты < 2026-02-04."""
    from models_v2.gl3v.lgbm_h1f import access
    from models_v2.gl3v.lgbm_t19 import h5 as t19h5
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3s4 import fit as lf
    from models_v2.gl3v.upr8 import gbm
    sp = t19h5.spec_of(root)
    with access.source(root, spec.UNTIL):
        pr, X, y, cols = eng.matrix(5, sp["feat"], "full")
    guard.check_dates(pr, "пары h5")
    Xs = X[:, lf.sel_idx(cols, "F15")]
    c, out, meta = gbm.LCfg(175, "fit", 2, "F15", SEEDS), {}, []
    for s in SEEDS:
        m, sc, n_fit = gbm.lgb_fit_model(pr, Xs, y, 2025, sp, s, c)  # якорь 2025 покрывает годы 2025 и 2026
        parts = []
        for Y in (2025, 2026):
            te = pr.index[pr["date"].dt.year == Y].to_numpy()
            parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=eng._pred(m, Xs[:, sc], te)))
        out[s] = pd.concat(parts, ignore_index=True)
        meta.append({"seed": s, "n_fit": int(n_fit), "n_trees": int(m.booster_.num_trees())})
    return out, meta


def _saved_raw(paths, s: int) -> pd.DataFrame:
    """Ряд GF175 зерна из ворот: `_dev_` + `_add_` (даты ≤ 2025-12-30), предикат даты < 2026-01-01."""
    from models_v2.gl3v.lgbm_h5a import frames as H5F, read
    cut = pd.Timestamp("2026-01-01")
    return pd.concat([read.read(paths.series(part, s), H5F.COLS, cut, True) for part in ("dev", "add")], ignore_index=True)


def run(root: Path = spec.EXT) -> dict:
    from models_v2.gl3v.lgbm_h5a import dev as h5dev, frames as H5F, layer, read, spec as hs
    from models_v2.gl3v.lgbm_nhs import forms, source
    t0, log, paths = time.time(), [], hs.Paths(root=Path(root))
    raw, meta = raw_2026(root)
    raws = []
    for s in SEEDS:
        saved = _saved_raw(paths, s)
        new25 = raw[s][raw[s]["date"].dt.year == 2025]
        guard.sverka(new25, saved[saved["date"].dt.year == 2025], what=f"GF175 зерно {s}, год 2025 (пересчёт = ряд `_add_`)")
        raws.append(pd.concat([saved, raw[s][raw[s]["date"].dt.year == 2026]], ignore_index=True))
    P = H5F.panel(paths, spec.UNTIL, True, log)
    A = layer.anchor_m252(P)
    fr = [layer.attach(read.guard_frame(H5F.seed_frame(d, P), spec.UNTIL, True, "h5 зерно"), A) for d in raws]
    S = h5dev.series_of(h5dev.staged(fr))
    guard.check_dates(S, "ряд D h5")
    gate_d = pd.read_parquet(spec.REG / "h5a/H5-7.SREZ.full.h5.parquet")
    part = guard.split_year(S)[0]
    mx_d = max(guard.sverka(part, gate_d, f"G_s{s}", f"G_s{s}", f"h5 база D, зерно {s}") for s in SEEDS)
    op = source.read_opora(5, spec.LIMIT)
    base = source.Base(5, [source.attach(source._frame(S, f"G_s{s}"), op, False) for s in SEEDS], label="DS")
    frames, _ = forms.slay(base)
    gate_s = pd.read_parquet(spec.REG / spec.VERSIONS["h5"][2])
    mx = max(guard.sverka(guard.split_year(f)[0], gate_s[(gate_s["seed_i"] == i) & (~gate_s["k1"])], "F", "F", f"h5 D+S, зерно {i}") for i, f in enumerate(frames))
    n26 = int((pd.to_datetime(S["date"]).dt.year == 2026).sum())
    return {"h5": {"frames": frames, "col": "F", "mx": max(mx, mx_d), "info": {"строк_2026_на_зерно": n26, "обучения": meta, "max_dln_база_D": mx_d, "секунд": round(time.time() - t0)}}}
