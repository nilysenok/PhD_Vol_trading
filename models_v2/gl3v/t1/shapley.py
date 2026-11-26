"""T1: точное разложение Шепли (полный факториал 2^m) по удержанным ступеням, карточка разд. 3.6 п. 3.
v(S) = изм D1 ячейки против К0, %; вклад ступени — среднее предельных эффектов по перестановкам; Σ вкладов = изм FINAL."""
from __future__ import annotations

import itertools
import math

import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import cycle, engine, runner, spec


def cell_id(on: dict) -> str:
    return "SH-" + ("+".join(on.values()) if on else "K0")


def values(on: dict, h: int) -> dict:
    """v(S) для всех 2^m подмножеств (ключ — frozenset ступеней); ячейка считается как отдельная конфигурация."""
    q0 = runner.d1_of(engine.forecast({}, h))
    out, frames = {}, {}
    stages = list(on)
    for r in range(len(stages) + 1):
        for sub in itertools.combinations(stages, r):
            s = {k: on[k] for k in sorted(sub, key=spec.ORDER.index)}
            fr = runner.run(spec.PFX + cell_id(s), spec.compose(s), h, "dev", "diag")
            frames[frozenset(sub)] = engine.for_eval(fr)
            out[frozenset(sub)] = (runner.d1_of(fr) / q0 - 1) * 100
    return out, frames


def shapley(on: dict, h: int) -> pd.DataFrame:
    v, frames = values(on, h)
    m, stages = len(on), list(on)
    rows = []
    for s in stages:
        others = [x for x in stages if x != s]
        phi = 0.0
        for r in range(m):
            w = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
            for sub in itertools.combinations(others, r):
                phi += w * (v[frozenset(sub) | {s}] - v[frozenset(sub)])
        rows.append({"h": h, "stage": s, "variant": on[s], "single_vs_K0": v[frozenset([s])], "shapley": phi,
                     "leave_one_out": v[frozenset(stages)] - v[frozenset(others)], "cells": 2 ** m})
    df = pd.DataFrame(rows)
    df.attrs["final"] = v[frozenset(stages)]
    return df, frames


def by_year(frames: dict, stages: list, h: int) -> pd.DataFrame:
    """изм по годам: FINAL и одиночные ступени против К0 (табл. разложения по годам)."""
    base = engine.for_eval(engine.forecast({}, h))
    names = {"FINAL": frozenset(stages), **{s: frozenset([s]) for s in stages}}
    L = evalq.align({"K0": base, **{k: frames[v] for k, v in names.items()}})
    by = evalq.by_year(L, ["K0"] + list(names))
    return pd.DataFrame({k: (by[k] / by["K0"] - 1) * 100 for k in names}).assign(h=h)
