"""Независимый оракул простой (рекомендованной, роль `simple` манифеста FIX) версии HAR-J: есть ли она на h и её числа на общих ключах.

Не использует `calc.version_of` / `snap.pick` / `has_simple` (путь построения таблиц): версию выбирает по роли манифеста, числа считает заново из её ряда (№ 182 в, 225 а).
"""
from __future__ import annotations

import functools
import json

import numpy as np
import pandas as pd

from . import calc, metr, snap as S, spec


def manifest_has(h: int) -> bool:
    """В манифесте `FIX_h<h>.json` у HAR-J есть версия с ролью simple (на h22 её нет — только точная)."""
    d = json.loads((spec.DOCS / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8"))
    return any(v.get("model") == "HAR-J" and v.get("role") == "simple" for v in d["versions"])


def version(snap: dict, h: int) -> dict | None:
    """Версия HAR-J с ролью simple из снимка манифестов; нет — None."""
    got = [v for v in snap["fix"][str(h)]["versions"] if v["model"] == "HAR-J" and v["role"] == "simple"]
    return got[0] if got else None


def row(snap: dict, h: int, keys: pd.DataFrame) -> dict | None:
    """Метрики простой версии на заданных общих ключах (+ `own_m17` на её собственных ключах); нет версии — None."""
    v = version(snap, h)
    if v is None:
        return None
    frames = calc.frames_of(v)
    idx = pd.MultiIndex.from_frame(keys[["date", "ticker"]])
    F =np.column_stack([f.set_index(["date", "ticker"])["f"].reindex(idx).to_numpy(float) for f in frames])
    k, ls = calc._own(frames)
    return metr.row_for(keys, keys["rv"].to_numpy(), F) | {"own_m17": metr.m17_of(k, ls), "m17_full_cal": v["m17_full_cal"]}


@functools.lru_cache(maxsize=2)
def _oracle(snap_json: str) -> dict:
    snap = json.loads(snap_json)
    out = {}
    for h in spec.HS:
        if version(snap, h) is None:
            continue
        meta = {m: calc.version_of(snap, m, h) for m in spec.MODELS if m != "HAR-J"}
        frames = {m: calc.frames_of(x) for m, x in meta.items() if "files" in x}
        frames["HAR-J"] = calc.frames_of(version(snap, h))
        keys, _ = metr.align(frames)
        out[h] = row(snap, h, keys)
    return out


def oracle(snap: dict | None = None) -> dict:
    """{h: метрики простой версии} для h, где она есть; общие ключи — как у семи рядов таблиц (с простой HAR-J)."""
    return _oracle(json.dumps(snap if snap is not None else S.read(), sort_keys=True))
