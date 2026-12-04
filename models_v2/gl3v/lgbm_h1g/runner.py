"""Проход кандидата по зёрнам с записью листьев и ВОЗОБНОВЛЕНИЕМ: цепочка и TR каждого зерна — отдельные единицы, результат единицы пишется в `cache` атомарно.

Те же функции, что у `lgbm_h1f.pipe.run`, в том же порядке (матрица → для зерна: цепочка, затем TR → `pipe.combine`): ряд побитно равен `pipe.run` (тест). Единица, уже лежащая в
кэше, не обучается заново; кэш привязан к sha кода и к sha матрицы признаков (иное — `CacheError`, ничего не подмешивается). Команды листа ограничены 10 минутами:
убитый процесс продолжает с последней записанной единицы. Деревья и листья каждой модели единицы хранятся вместе с ней (`leaves.info`).
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.lgbm_h1f import pipe
from models_v2.gl3v.lgbm_h1g import leaves, spec


class CacheError(RuntimeError):
    """Кэш возобновления от другого кода или других входов."""


def _x2_sha(X2: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(X2).tobytes()).hexdigest()


def _unit(cache: Path | None, sha: str, x2: str, name: str, fn):
    """(результат, деревья и листья моделей) единицы `name`: из кэша или обучением `fn()`."""
    f = None if cache is None else Path(cache) / f"{name}.pkl"
    if f is not None and f.exists():
        d = pickle.loads(f.read_bytes())
        if d["sha"] != sha or d["x2"] != x2:
            raise CacheError(f"{f}: кэш другого кода или других входов; удалить каталог {f.parent} и начать заново")
        return d["res"], d["infos"]
    t0 = time.time()
    with leaves.record() as models:
        res = fn()
    infos = [leaves.info(m) for m in models]
    print(f"единица {name}: {len(models)} моделей за {time.time() - t0:.0f} с", file=sys.stderr, flush=True)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"sha": sha, "x2": x2, "res": res, "infos": infos}))
        os.replace(tmp, f)
    return res, infos


def run(c, inp: tuple, F, sp: dict, years: tuple, threads: int, cache: Path | None, sha: str) -> tuple:
    """(ряды как у `pipe.run`, строки листьев: деревья и листья каждой модели по порядку обучения)."""
    X2 = pipe.matrix(c, inp, F)
    x2 = _x2_sha(X2)
    out = {k: {} for k in ("chain", "tr_raw", "tr_es")}
    out["meta"], infos = {}, []
    for s in spec.SEEDS:
        (out["chain"][s], m1), i1 = _unit(cache, sha, x2, f"s{s}.chain", lambda s=s: pipe.chain(inp, X2, sp, s, threads, years))
        (out["tr_raw"][s], out["tr_es"][s], m2), i2 = _unit(cache, sha, x2, f"s{s}.tr", lambda s=s: pipe.tr(inp, X2, sp, s, threads, years))
        out["meta"][s] = {"chain": m1, "tr": m2}
        infos += i1 + i2
    out.update(pipe.combine(out["chain"], out["tr_raw"], out["tr_es"]))
    return out, leaves.rows(infos, c.name, spec.SEEDS, years)
