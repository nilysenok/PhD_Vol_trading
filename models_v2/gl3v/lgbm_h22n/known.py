"""Известный ответ (G3): свой проход схемы F3 (`members.fit_step("F3k")`, панель этого пакета, фильтр при чтении) воспроизводит сохранённые dev-ряды NOES и F3 побитно.

Сохранённые ряды — `data/regen/gl3v/T3/T3c3.NOES.h22.s{42,43,44}.parquet`, `T3c3.F3.h22.s0.parquet` в data-root (чтение; строки t⁺ > 2021 в них нет — отказ `load.guard_dev`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22n import members as M, panel, store
from models_v2.gl3v.t3 import c2final


def diff(mine: pd.DataFrame, saved: pd.DataFrame) -> tuple:
    """(max |Δ ln F|, совпали ли ключи, равны ли побитно) по ключам (date, ticker) сохранённого ряда."""
    a = mine.set_index(["date", "ticker"])["f"]
    b = saved.set_index(["date", "ticker"])["f"]
    if len(a) != len(b) or not a.index.equals(b.index):
        j = a.reindex(b.index)
        if j.isna().any() or len(a) != len(b):
            return float("inf"), False, False
        a = j
    return float(np.abs(np.log(a.to_numpy()) - np.log(b.to_numpy())).max()), True, bool(np.array_equal(a.to_numpy(), b.to_numpy()))


def data_sha_old(root) -> str:
    """Ключ входов в формате закрытого пути (`t3.keys.data_sha`): sha256 'sha(features_all)|sha(features_pit_v3)'."""
    f = lambda rel: hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest()  # noqa: E731
    return hashlib.sha256(f"{f(panel.DISS_REL)}|{f(panel.PIT_REL)}".encode()).hexdigest()


def run(root, budget_s: float) -> int:
    done, total, sec = store.run_member("F3k", root, budget_s)
    if done < total:
        print(f"known: {done}/{total} шагов F3, {sec:.0f} с; повторить команду")
        return 3
    frames, _ = store.load_member("F3k", root)
    saved_json = json.loads((Path(root) / load.T3 / "T3c3.NOES.h22.s42.json").read_text())
    print(f"known: data_sha входов: свой {data_sha_old(root)[:16]}, у сохранённого NOES {saved_json['data_sha'][:16]}")
    worst, ok = 0.0, data_sha_old(root) == saved_json["data_sha"]
    for s in M.SEEDS:
        d, keys_ok, bit = diff(frames[s], load.read_series(root, load.T3 + f"T3c3.NOES.h22.s{s}.parquet"))
        print(f"known: NOES seed {s}: max |Δ ln F| = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
        worst, ok = max(worst, d), ok and keys_ok and bit
    d, keys_ok, bit = diff(c2final.geo(list(frames.values())), load.read_series(root, load.T3 + "T3c3.F3.h22.s0.parquet"))
    print(f"known: F3 max |Δ ln F| = {d}, ключи совпали: {keys_ok}, побитно: {bit}")
    ok = ok and keys_ok and bit and d == 0.0 and worst == 0.0
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1
