"""Ряды листа В3-H1B: TR-версии (REPRO — без признаков; VOLTR, BOTHTR — с признаками H1A) и контроль (е) для диапазона (CRNG00…19, схема базы, зерно 42).

Ряд: `data/regen/gl3v_lgbm/h1b/<cfg>.s<seed>.parquet` (+ `.es.s<seed>.parquet` у TR, `.json`). Ключ (Д5) = спецификация, вид ряда, столбцы, лаг, хэш признаков, хэш кода (включая код листа H1A и `t3c10.fit`), данные.
Готовый ряд с тем же ключом не пересчитывается; с иным — FileExistsError. Признаки — только чтение `data/regen/gl3v_lgbm/h1a/FEATURES.parquet`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import feats, guard, shift
from models_v2.gl3v.lgbm_h1a import walk as w1a
from models_v2.gl3v.lgbm_h1b import tr
from models_v2.gl3v.t3 import eng, keys
from models_v2.gl3v.t3c10 import fit as t3fit

ROOT = w1a.ROOT
OUT = ROOT / "data/regen/gl3v_lgbm/h1b"
FEAT = w1a.OUT / "FEATURES.parquet"  # H1A, только чтение
SEEDS, CTRL_SEED = w1a.SEEDS, 42
TR_CFG = {"REPRO": [], "VOLTR": feats.GROUPS["VOL"], "BOTHTR": feats.GROUPS["BOTH"]}
_MY = [Path(__file__).with_name(n) for n in ("run.py", "tr.py", "calib.py")]


def ctrl_cfg(k: int) -> str:
    return f"CRNG{k:02d}"


def code_sha() -> str:
    own = eng.code_sha(*_MY, t3fit.__file__)
    return hashlib.sha256((own + w1a.code_sha()).encode()).hexdigest()


def key_of(cfg: str, seed: int, kind: str, names: list, lag, fp: str) -> str:
    body = {"cfg": cfg, "kind": kind, "spec": w1a.spec(), "h": 1, "seed": seed, "cols": list(names), "lag": lag, "features": fp,
            "k": "none" if kind == "tr" else "K1p", "code": code_sha(), "data": keys.data_sha()}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def path(cfg: str, seed: int, es: bool = False) -> Path:
    return OUT / (f"{cfg}.es.s{seed}.parquet" if es else f"{cfg}.s{seed}.parquet")


def _write(p: Path, df: pd.DataFrame) -> None:
    df.to_parquet(p.with_suffix(".tmp"))
    os.replace(p.with_suffix(".tmp"), p)


def run_series(cfg: str, seed: int, names: list, kind: str, lag=None, threads: int = 3, ext: Path = guard.EXT) -> str:
    """'done' или 'cached'; шаги только 2017–2021."""
    if kind not in ("tr", "base") or (kind == "tr" and lag is not None):
        raise ValueError("вид ряда: tr (без сдвига) или base")
    w1a.use_root(ext)
    F = pd.read_parquet(FEAT) if names else None
    key = key_of(cfg, seed, kind, names, lag, feats.fingerprint(F, names) if names else "none")
    pq, js = path(cfg, seed), path(cfg, seed).with_suffix(".json")
    if pq.exists():
        if json.loads(js.read_text())["key"] != key:
            raise FileExistsError(f"{pq.name}: ряд другой спецификации/кода, перезапись отказана")
        return "cached"
    inp = w1a.inputs(ext)
    X2 = w1a.build_matrix(inp, F, names, lag)
    t0, es = time.time(), None
    if kind == "tr":
        fc, es, meta = tr.fit_steps(inp, X2, seed, threads)
    else:
        fc, meta = w1a.fit_steps(inp, X2, seed, threads)
    OUT.mkdir(parents=True, exist_ok=True)
    if es is not None:
        _write(path(cfg, seed, True), es)
    _write(pq, fc)
    js.write_text(json.dumps({"cfg": cfg, "kind": kind, "seed": seed, "cols": names, "lag": lag, "key": key, "code_sha": code_sha(), "steps": meta,
                              "wall_s": time.time() - t0, "t_plus_max": str(inp[0]["tp"].max().date())}, indent=1, default=float))
    journal(cfg, seed, lag, len(meta), time.time() - t0, key)
    return "done"


def journal(cfg, seed, lag, n, wall, key) -> None:
    """Журнал обучений шага (только дополняется): TR — по два обучения на шаг, считаем шаги, как у листа H1A."""
    p = OUT / "JOURNAL.csv"
    new = not p.exists()
    with p.open("a") as f:
        if new:
            f.write("time,cfg,seed,lag,n_trainings,wall_s,key\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{cfg},{seed},{'' if lag is None else lag},{n},{wall:.1f},{key[:16]}\n")


def jobs(name: str) -> list:
    """Список (cfg, seed, names, kind, lag) группы: repro | tr | ctrl-rng."""
    lags = shift.lags()
    if name == "repro":
        return [("REPRO", s, [], "tr", None) for s in SEEDS]
    if name == "tr":
        return [(c, s, TR_CFG[c], "tr", None) for c in ("BOTHTR", "VOLTR") for s in SEEDS]
    return [(ctrl_cfg(k), CTRL_SEED, feats.GROUPS["RNG"], "base", lags[k]) for k in range(shift.N_REAL)]
