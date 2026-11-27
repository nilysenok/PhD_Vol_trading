"""T1, цикл 4 (h = 22): ряды гипотез H1–H3 и контролей C1–C3 (карточка C4_CARD). Расчёт — c4_walk; хэш кода — замыкание c2_engine + модули цикла."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine
from models_v2.gl3v.t1c3b import cb_feat, cb_spec
from models_v2.gl3v.t1c4 import c4_feat, c4_spec as S, c4_walk

OWN = ("c4_spec", "c4_feat", "c4_walk", "c4_engine")
DEP = (cb_feat, cb_spec)  # модули цикла 3B, дающие сдвиг блока и поле лагов


def code_sha() -> str:
    h = hashlib.sha256(c2_engine.code_sha().encode())
    for m in DEP:
        h.update(m.__name__.encode() + Path(m.__file__).read_bytes())
    for m in OWN:
        h.update(m.encode() + (Path(__file__).parent / f"{m}.py").read_bytes())
    return h.hexdigest()


def params_sha(sfx: str, scope: str) -> str:
    extra = {"seed": S.SEED, "k": S.K_DRAWS, "margin": S.MARGIN, "win_q": S.WIN_Q}
    return hashlib.sha256(json.dumps({"cfg": c2_engine.cfg_full(S.B0), "variant": sfx, "scope": scope, **extra}, sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    return c2_engine.data_sha()


def forecast(sfx: str, h: int = S.H, scope: str = "dev", draw: int | None = None) -> pd.DataFrame:
    """Ряд прогнозов (date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool) гипотезы/контроля `sfx`. К3 нет (F = 1)."""
    assert h == S.H, "цикл 4 — только h = 22"
    sfx = sfx[len(S.FULL_ID):] if sfx.startswith(S.FULL_ID) else sfx  # FH1 = full гипотезы H1
    assert scope == "dev" or sfx in S.HYP, "full — только для гипотез, контролей на full нет"
    p = engine.panel(scope)
    if sfx == "C2":
        fr = level_control(p, scope)
    else:
        X, ok = c4_feat.build(p, sfx, draw)
        fr = c4_walk.walk(X, ok, p, S.H, scope, S.B0, "C" if sfx == "H2" else "O")
    return c2_engine.apply_k3(fr, None).rename(columns={"tp": "t_plus"})


def level_control(p: pd.DataFrame, scope: str) -> pd.DataFrame:
    """C2: ряд B0 (FINAL, читается) со сдвигом ln F на κ шага — уровень, который даёт цель H2 без изменения наклонов."""
    _, ok = c4_feat.base(p)
    kap = c4_walk.kappa_steps(p, S.H, scope, S.B0, ok)
    b = pd.read_parquet(engine.OUT / f"{S.REF if scope == 'dev' else S.FULL_REF}_h{S.H}.parquet")
    fr = b[["date", "ticker", "step", "tp" if "tp" in b else "t_plus", "y", "lnf", "n_train"]].rename(columns={"t_plus": "tp"})
    return fr.assign(lnf=fr["lnf"].to_numpy() + fr["step"].map(kap).to_numpy(float))
