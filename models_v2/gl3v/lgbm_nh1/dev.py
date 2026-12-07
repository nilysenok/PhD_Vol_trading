"""dev-проход вида: входы → опора (PIT-проверка) → вид → 45 обучений → ряды частей. `--dev-equal` — вид N (без опоры) обязан равняться сохранённому ряду `H1-5.OBA`.

Кэш единиц привязан к sha ЯДРА (spec, support, design, steps) и к sha матрицы: правка таблиц и ворот кэш не сбрасывает, правка ядра — отказ (удалить каталог).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1f import devcmp, pipe
from models_v2.gl3v.lgbm_nh1 import design, spec, steps, support

CORE = ("spec.py", "support.py", "design.py", "steps.py")


def core_sha() -> str:
    h = hashlib.sha256()
    for n in CORE:
        h.update(n.encode() + (Path(__file__).parent / n).read_bytes())
    return h.hexdigest()


def key_of(X: np.ndarray, vid: str) -> str:
    return hashlib.sha256(core_sha().encode() + vid.encode() + np.ascontiguousarray(X).tobytes()).hexdigest()


def prepare(vid: str, env, c=spec.BASE) -> tuple:
    """(inp_вид, X_вид, al, pr): входы dev, опора выровнена и проверена на PIT."""
    inp, F = env.inputs(c)
    X2 = pipe.matrix(c, inp, F)
    al = None if vid == spec.GATE_VID else env.support(inp[0])
    if al is not None:
        support.check_pit(al)
    inp_v, X = design.apply(vid, inp, X2, al)
    return inp_v, X, al, inp[0]


def save(mine: dict, path: Path) -> None:
    longs = [mine[k][s].assign(part=k, seed=s) for k in devcmp.PARTS for s in sorted(mine[k])]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(longs, ignore_index=True).to_parquet(path)


def load(path: Path) -> dict:
    df, out = pd.read_parquet(path), {}
    for k in devcmp.PARTS:
        out[k] = {int(s): g.drop(columns=["part", "seed"]).dropna(axis=1, how="all").reset_index(drop=True) for s, g in df[df["part"] == k].groupby("seed")}
    return out


def run_dev(vid: str, env, out: Path | None = None, threads: int = 3) -> dict:
    out, t0 = Path(out or spec.OUT), time.time()
    inp, X, al, pr = prepare(vid, env)
    print(f"{vid}: входы и опора готовы за {time.time() - t0:.0f} с; строк {len(pr)}, с опорой {0 if al is None else int(support.has(al).sum())}", file=sys.stderr, flush=True)
    mine = steps.run(inp, X, env.spec(), env.years, threads, True, out / f"{vid}.DEV_PROGRESS", key_of(X, vid))
    p = spec.paths(vid, out) if vid != spec.GATE_VID else {"dev": out / "N.dev.parquet", "dev_meta": out / "N.dev.json"}
    save(mine, p["dev"])
    meta = {"vid": vid, "core_sha256": core_sha(), "wall_s": time.time() - t0, "n_rows": int(len(pr)), "steps": mine["meta"],
            "n_models": sum(len(m["chain"]) + 2 * len(m["tr"]) for m in mine["meta"].values()), "reads": [list(r) for r in getattr(env, "reads", [])]}
    Path(p["dev_meta"]).write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return mine


def dev_equal(env, out: Path | None = None, threads: int = 3, mine: dict | None = None) -> dict:
    """Вид N против сохранённого dev-ряда действующей версии: макс. |Δ ln F| ≤ 1e-12, ключи равны, М17 dev = 0,267819 ± 5e-7. Успех пишет отметку."""
    out = Path(out or spec.OUT)
    mine = mine or run_dev(spec.GATE_VID, env, out, threads)
    d = devcmp.diff(mine, env.saved(spec.BASE))
    m17 = devcmp.m17_dev_of(mine["ens"])
    ok = bool(d["keys_equal"] and d["max_dln_f"] <= 1e-12 and abs(m17 - spec.M17_ACTING) <= spec.TOL)
    res = {"ok": ok, "max_dln_f": d["max_dln_f"], "parts": d["parts"], "keys_equal": d["keys_equal"], "bitwise": d["bitwise"], "m17_dev": m17, "core_sha256": core_sha()}
    if ok:
        (out / f"{spec.GATE_VID}.DEV_EQUAL.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
