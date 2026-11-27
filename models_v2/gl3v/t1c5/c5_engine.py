"""T1, цикл 5 (h = 22): ряды гипотез H1–H2 и контролей L1–L2, S1–S2 (карточка C5_CARD). База — сохранённый ряд FINAL (читается); обучение не меняется.
Интерфейс `c4_runner.Cycle`: code_sha, params_sha, data_sha, forecast."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine
from models_v2.gl3v.t1c5 import c5_slope, c5_spec as S

OWN = ("c5_spec", "c5_slope", "c5_engine")


def base_path(scope: str) -> Path:
    return engine.OUT / f"{S.REF if scope == 'dev' else S.FULL_REF}_h{S.H}.parquet"


def code_sha() -> str:
    h = hashlib.sha256(Path(pit.__file__).read_bytes())
    for m in OWN:
        h.update(m.encode() + (Path(__file__).parent / f"{m}.py").read_bytes())
    return h.hexdigest()


def params_sha(sfx: str, scope: str) -> str:
    extra = {k: getattr(S, k) for k in ("SEEDS", "K_DRAWS", "MARGIN", "MIN_POOL", "MIN_G", "B_LO", "B_HI")}
    return hashlib.sha256(json.dumps({"variant": sfx, "scope": scope, "kind": S.KINDS[sfx[len(S.FULL_ID):] if sfx.startswith(S.FULL_ID) else sfx], **extra}, sort_keys=True).encode()).hexdigest()


def data_sha() -> str:
    h = hashlib.sha256(c2_engine.data_sha().encode())
    for sc in ("dev", "full"):
        h.update(base_path(sc).read_bytes())
    return h.hexdigest()


def frame(scope: str) -> pd.DataFrame:
    """Базовый ряд с 2017 года в формате kal.pit: date, ticker, rv, f, tp (+ служебные столбцы ряда)."""
    b = pd.read_parquet(base_path(scope))
    return b[b["date"].dt.year >= 2017].rename(columns={"y": "rv", "t_plus": "tp"}).reset_index(drop=True)


def forecast(sfx: str, h: int = S.H, scope: str = "dev", draw: int | None = None) -> pd.DataFrame:
    """Ряд (date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool) гипотезы/контроля `sfx`; FH1 = full гипотезы H1."""
    assert h == S.H, "цикл 5 — только h = 22"
    sfx = sfx[len(S.FULL_ID):] if sfx.startswith(S.FULL_ID) else sfx
    assert scope == "dev" or sfx in S.HYP, "full — только для гипотез"
    fr = frame(scope)
    lag = 0 if draw is None else int(c5_slope.lags_of(fr["date"].nunique(), sfx)[draw])
    out = c5_slope.apply(fr, sfx, lag)
    out["f"] = np.clip(np.exp(out["lnf"].to_numpy()) * out["F"].to_numpy(), 1e-10, None)
    out["s2"], out["n_pool"] = 0.0, 0
    return out.rename(columns={"rv": "y", "tp": "t_plus"})[["date", "ticker", "step", "t_plus", "y", "lnf", "n_train", "F", "s2", "n_pool", "f"]]
