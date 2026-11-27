"""T1, дополнения C3B_ADD1 (после просмотра): сильный контроль HAR-C — сдвиг только блока ln C при сохранённом ln RV.
RC: ln RV (d, w, m) + ln C (d, w, m); SC: то же, блок ln C сдвинут циклически внутри бумаги на лаги реализации (те же 20 лагов и seed, что у основного контроля C3B).
База без проверяемого компонента — K6x0 (RV без C), читается из цикла 2. Расчёт — t1c4.c4_walk (цикл как у C3B). Замкнутые модули цикла 3B не правятся."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine
from models_v2.gl3v.t1c3 import c3_feat
from models_v2.gl3v.t1c3b import cb_feat, cb_spec
from models_v2.gl3v.t1c4 import c4_walk

PFX = "T1-C3B-"
CYCLE = "3B1"
H2 = cb_spec.H2
ITEMS = {"RC": "select", "SC": "control"}
BASE_K6X0 = "T1-C2-K6x0"  # база без проверяемого блока C (чтение)
CFG = cb_spec.HARC
OWN = ("ad_engine",)
DEP = (cb_feat, cb_spec, c3_feat, c4_walk)


def code_sha() -> str:
    h = hashlib.sha256(c2_engine.code_sha().encode())
    for m in DEP:
        h.update(m.__name__.encode() + Path(m.__file__).read_bytes())
    for m in OWN:
        h.update(m.encode() + (Path(__file__).parent / f"{m}.py").read_bytes())
    return h.hexdigest()


def params_sha(sfx: str, scope: str) -> str:
    extra = {"seed": cb_spec.SEED, "k": cb_spec.K_DRAWS, "margin": cb_spec.MARGIN} if sfx == "SC" else {}
    return hashlib.sha256(json.dumps({"cfg": c2_engine.cfg_full(CFG), "variant": sfx, "scope": scope, **extra}, sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    return c2_engine.data_sha()


def draws(sfx: str) -> list:
    return list(range(cb_spec.K_DRAWS)) if sfx == "SC" else [None]


def build(p: pd.DataFrame, sfx: str, draw: int | None = None, lags: dict | None = None) -> tuple:
    """(X, ok): RC — [ln RV(3), ln C(3)]; SC — блок ln C (последние три столбца) сдвинут на лаги реализации draw."""
    C, okc, _ = c3_feat.harc_block(p)
    R = c3_feat.rv_cols(p)
    if sfx == "SC":
        lags = lags if lags is not None else cb_spec.draw_lags(cb_feat.valid_counts(p, okc))
        C = cb_feat.shift_block(C, okc, p["ticker"].to_numpy(), {t: int(v[draw]) for t, v in lags.items()})
    return np.hstack([R, C]), okc & np.isfinite(R).all(axis=1)


def forecast(sfx: str, h: int, scope: str = "dev", draw: int | None = None) -> pd.DataFrame:
    """Ряд прогнозов (date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool); К3 нет."""
    p = engine.panel(scope)
    X, ok = build(p, sfx, draw)
    return c2_engine.apply_k3(c4_walk.walk(X, ok, p, h, scope, CFG), None).rename(columns={"tp": "t_plus"})
