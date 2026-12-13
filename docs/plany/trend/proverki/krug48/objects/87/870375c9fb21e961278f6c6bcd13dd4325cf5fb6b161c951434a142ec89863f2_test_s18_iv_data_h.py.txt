"""Помощник тестов IV-DATA: загрузка модуля (боевого или копии-мутанта из IV_DATA_PATH), эталонный φ, подмена источников, снимок файлов.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w3_core as W3
from models_v2.s18 import cm_feat as CF

ROOT = Path(__file__).resolve().parents[1]
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
W5G = ROOT / "data/regen/harj_x1/W5/w5g.parquet"
FEAT = ROOT / "data/regen/harj_struct/CM/feat.parquet"
WATCH = [ROOT / "data/regen/harj_struct", ROOT / "data/regen/harj_x1", ROOT / "docs/otchety/harj_struct", ROOT / "docs/otchety/harj_x1"]
MUT = os.environ.get("IV_DATA_PATH")
_cache = {}


def mod():
    if "m" not in _cache:
        if MUT:
            spec = importlib.util.spec_from_file_location("models_v2.s18.iv_data", MUT)
            m = importlib.util.module_from_spec(spec)
            sys.modules["models_v2.s18.iv_data"] = m
            spec.loader.exec_module(m)
            _cache["m"] = m
        else:
            _cache["m"] = importlib.import_module("models_v2.s18.iv_data")
    return _cache["m"]


def phi():
    d, P = mod().phi_iv()
    return pd.DatetimeIndex(d), np.asarray(P, dtype=float)


def sources():
    """Эталонные источники (копии): rck, w5g, feat, w3."""
    return pd.read_parquet(RCK), pd.read_parquet(W5G), CF.load_feat().copy(), W3.load().copy()


def reference(rck, w5, feat, x):
    """φ1…φ4 разд. 4, собранные независимо от кода автора."""
    d = pd.DatetimeIndex(rck["d"])
    M = x.set_index("d")["M"].reindex(d).to_numpy()
    f = feat.loc[d]
    p1 = np.log(rck["F"].to_numpy() / M)
    p4 = np.log(f["rv"].to_numpy() / (f["c_m"] + f["p_m"] + f["u_m"]).to_numpy())
    return np.column_stack([p1, rck["pi"].to_numpy(), w5.set_index("d")["gap"].reindex(d).to_numpy(float), p4])


def corrupt(src, i, kinds, rng, upto_i=False):
    """Порча строк > i (или == i при upto_i) в выбранных источниках; прочие — без изменений."""
    rck, w5, feat, x = (s.copy() for s in src)
    d = pd.DatetimeIndex(rck["d"])
    sel = (np.arange(len(rck)) == i) if upto_i else (np.arange(len(rck)) > i)
    fm = (feat.index == d[i]) if upto_i else (feat.index > d[i])
    if "rck" in kinds:
        rck.loc[sel, "F"] = rng.uniform(0.5, 5, sel.sum())
        rck.loc[sel, "pi"] = rng.uniform(0.01, 0.99, sel.sum())
        rck.loc[sel, "rv"] = rng.uniform(0.5, 5, sel.sum())
    if "w5g" in kinds:
        w5.loc[sel, "gap"] = 1 - w5.loc[sel, "gap"]
        w5.loc[sel, "F"] = rng.uniform(0.5, 5, sel.sum())
    if "feat" in kinds:
        for c in ("rv", "c_m", "p_m", "u_m", "c", "p", "u"):
            feat.loc[fm, c] = feat.loc[fm, c].to_numpy() * rng.uniform(0.3, 3, fm.sum())
    if "w3" in kinds:
        x.loc[sel, "K2"], x.loc[sel, "K3"] = rng.uniform(0.5, 5, sel.sum()), rng.uniform(0.5, 5, sel.sum())
        x.loc[sel, "M"] = np.sqrt(x.loc[sel, "K2"] * x.loc[sel, "K3"])
    return rck, w5, feat, x


class Patched:
    """Подмена источников для модуля: pandas.read_parquet по имени файла, cm_feat.load_feat, x1_w3_core.load (в т. ч. привязанные имена)."""

    def __init__(self, mp, frames):
        rck, w5, feat, x = frames
        orig_rp, o_lf, o_ld = pd.read_parquet, CF.load_feat, W3.load
        by_name = {"rck.parquet": rck, "w5g.parquet": w5, "feat.parquet": feat}

        def rp(path, *a, **k):
            n = Path(str(path)).name
            return by_name[n].copy() if n in by_name else orig_rp(path, *a, **k)

        mp.setattr(pd, "read_parquet", rp)
        mp.setattr(CF, "load_feat", lambda: feat.copy())
        mp.setattr(W3, "load", lambda: x.copy())
        for name, o, new in (("load_feat", o_lf, lambda: feat.copy()), ("load", o_ld, lambda: x.copy())):
            for m in (mod(),):
                for k, v in list(vars(m).items()):
                    if v is o:
                        mp.setattr(m, k, new)


def snapshot(roots=WATCH):
    out = {}
    for r in roots:
        for p in (sorted(r.rglob("*")) if r.exists() else []):
            if p.is_file() and not p.name.startswith("GATES_"):   # файлы гейтов правят авторы листов параллельно
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest() if st.st_size < 2e7 else "")
    return out
