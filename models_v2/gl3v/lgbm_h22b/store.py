"""H22B: ряды шагов, ключ (Д5), журнал обучений. Ряд шага — один файл; повторная запись с иным содержимым — отказ.

Имя: `H22B.<kind>.s<seed>.Y<год>.<sha8>.parquet`; sha8 — хэш спецификации обучения, данных и кода обучения (inputs, rel, train, store + закрытые eng/fit).
kind: `Z` — основной ряд ẑ; `ZP` — контроль (цель обучения переставлена).
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22b import inputs, rel, train
from models_v2.gl3v.t3 import core, eng, keys
from models_v2.gl3v.t3c3 import fit as f3fit

OUT = inputs.OUT
RES = inputs.ROOT / "docs/plany/lgbm/rezultat/H22B"
LOG = RES / "RUNLOG.csv"
_HERE = Path(__file__).parent
CODE_FILES = [_HERE / f"{n}.py" for n in ("inputs", "rel", "train", "store")] + [Path(eng.__file__), Path(f3fit.__file__), Path(core.__file__)]


def code_sha() -> str:
    return eng.code_sha(*CODE_FILES)


@functools.lru_cache(maxsize=None)
def spec_sha() -> str:
    d = {"spec": train.spec(), "features": rel.RELCOLS, "nmin": rel.NMIN, "eps": rel.EPS, "h": train.H, "target": "ln(y+eps) − mean by tp, closed pairs",
         "params": core.load_params(train.H), "data": keys.data_sha(), "code": code_sha()}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def path(kind: str, seed: int, Y: int) -> Path:
    return OUT / f"H22B.{kind}.s{seed}.Y{Y}.{spec_sha()[:8]}.parquet"


def put(p: Path, df: pd.DataFrame) -> None:
    """Запись ряда; если файл есть — содержимое обязано совпасть, иначе отказ."""
    if p.exists():
        old = pd.read_parquet(p)
        same = old.shape == df.shape and np.array_equal(old["zhat"].to_numpy(), df["zhat"].to_numpy(), equal_nan=True)
        if not same:
            raise SystemExit(f"отказ: ряд {p.name} уже записан с иным содержимым")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(p)


def log(kind: str, r: dict, file: str, trained: int) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    m = r["meta"]
    with LOG.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "kind", "seed", "year", "n_fit", "n_trees", "max_tp_fit", "cpu_s", "trained", "file"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), kind, m["seed"], m["year"], m["n_fit"], m["n_trees"], m["max_tp_fit"],
                    f"{m['cpu_s']:.1f}", trained, file])


def ensure(ctx, kind: str, seed: int, Y: int) -> pd.DataFrame:
    """Ряд шага: есть файл — читается (обучения нет), иначе обучается и пишется."""
    p = path(kind, seed, Y)
    if p.exists():
        return pd.read_parquet(p)
    pr, X, ok = ctx
    r = train.fit_step(pr, X, ok, Y, seed, perm_seed=seed if kind == "ZP" else None)
    put(p, r["test"])
    log(kind, r, p.name, 1)
    return r["test"]


def read_all(kind: str, seed: int, years=train.DEV_YEARS) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(path(kind, seed, Y)) for Y in years], ignore_index=True)
