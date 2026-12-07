"""h1 по тикерам «с нуля» на опоре (вид `O`): цепочка RG4 + K1p БЕЗ звена TR и без добавок h1a (упрощение записано в карточке).

Входы — 234 (`mix_nan`) + vol20, vol60, lx, lx5 (`lgbm_h1a.walk.build_matrix`, импорт); параметры шага — `eng._params` спецификации цепочки (`chain_h1.json`, RG4) с правилом малой выборки
(`reglam.small_params`: листьев 4, min_child_samples = max(20, ⌈0,05·n⌉), потолок — число деревьев шага); окно шага — `eng.make_split` (P, ES — год Y−1), проверка `walk.split_problems`.
K1p — `t3.post.apply_k` по ES-прогнозам моделей по тикерам. Сравнение: `H1-5.OBA` dev (0,267819) — у действующей есть TR и добавки (потолок строки «к действующей»).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard, metrics, walk as w1a
from models_v2.gl3v.lgbm_h1f import devcmp, spec as h1spec
from models_v2.gl3v.lgbm_h22t import reglam as rg
from models_v2.gl3v.lgbm_nhtik import inputs, opora, rjady, shag
from models_v2.gl3v.t3 import core, eng, keys, post

THREADS = 3
NAMES = ("vol20", "vol60", "lx", "lx5")
HERE = Path(__file__).resolve()


def step1(pr, X2, y, H, sp: dict, Y: int, seed: int) -> dict:
    fit, es, test, _ = eng.make_split(pr, Y, sp)
    bad = w1a.split_problems(pr, fit, es, test, Y)
    if bad:
        raise guard.DevError(f"шаг {Y}: {bad}")
    p0 = {**eng._params(sp, 1, seed, Y), "n_jobs": THREADS}
    mk = lambda n, N: rg.small_params(p0, n, int(p0["n_estimators"]))  # noqa: E731
    te, meta = shag.ticker_run(pr, X2, y, H, fit, es, test, mk, core.PATIENCE)
    es_df = meta.pop("_es").assign(step=Y)
    return {"test": te, "es": es_df, "meta": {**meta, "h": 1, "year": Y, "seed": seed}}


def world1(root) -> tuple:
    """(мир, H, dsha, step_fn, доп. файлы кода) для `cmd._worlds`."""
    inp = w1a.inputs(Path(root))
    F = pd.read_parquet(w1a.OUT / "FEATURES.parquet")
    X2, sp = w1a.build_matrix(inp, F, list(NAMES)), w1a.spec()
    pr, y = inp[0], inp[2]
    H = opora.init_vector(pr, 1)
    dsha = inputs.sha_of(keys.data_sha(), hashlib.sha256((w1a.OUT / "FEATURES.parquet").read_bytes()).hexdigest())
    return (pr, X2, y), H, dsha, (lambda s, Y: step1(pr, X2, y, H, sp, Y, s)), (HERE, Path(w1a.__file__))


def _frames(root) -> tuple:
    """({зерно: кадр с K1p}, {зерно: сырой кадр}): K1p по ES-прогнозам шагов (`post.apply_k`)."""
    _, _, ds, _, extra = world1(root)
    code = rjady.code_sha(extra)
    raw, _ = rjady.load(1, ds, code)
    es = rjady.load_es(1, ds, code)
    return {s: post.apply_k("K1p", raw[s], es[s]) for s in raw}, raw


def _mix(a: dict, b: dict) -> dict:
    out = {}
    for s in a:
        m = a[s].merge(b[s][["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_b"), validate="one_to_one")
        out[s] = m.assign(f=np.exp(0.5 * np.log(m["f"]) + 0.5 * np.log(m["f_b"])))[["date", "ticker", "rv", "f"]]
    return out


def rows1(root) -> list:
    base = devcmp.saved_dev(h1spec.CANDS["H1-5.OBA"])["ens"]
    k1p, _ = _frames(root)
    out = []
    for lab, cand in (("сама", k1p), ("½ + ½", _mix(k1p, base))):
        m = metrics.compare(base, cand)
        L = metrics.evalq.align({"b": metrics.geo(base), "c": metrics.geo(cand)})
        out.append({"h": 1, "вид": lab, "М17": m["m17"], "база": m["m17_base"], "к действующей, %": m["gain"], "бумаг лучше": int(m["tickers_better"]),
                    "без 2020, %": metrics.gain(L, "b", "c", [2017, 2018, 2019, 2021])})
    return out
