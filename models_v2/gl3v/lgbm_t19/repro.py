"""Воспроизводимость В10-T19b: новые прогнозы на строках прежнего (урезанного) прогона В9-T19 совпадают с прежними рядами `t19/urezano/` побитно.

Новые ряды переобучены (моделей в кэше нет); обучающие выборки не изменились (t⁺ ≤ 2017 / 2018), поэтому на 4 267 / 4 199 / 3 910 прежних строках прогноз обязан совпасть.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_t19 import cut, h1, h5

URE = h1.OUT / "urezano"
KEY = ["date", "ticker"]


def vs_old(new: pd.DataFrame, old: pd.DataFrame, col: str = "f") -> tuple:
    """(max |Δ ln f| прежних строк против новых, число прежних строк); прежний ключ не найден в новых — inf."""
    m = old[KEY + [col]].merge(new[KEY + [col]], on=KEY, how="left", suffixes=("_o", "_n"), validate="one_to_one")
    if m[col + "_n"].isna().any():
        return float("inf"), len(m)
    return float(np.abs(np.log(m[col + "_o"]) - np.log(m[col + "_n"])).max()), len(m)


def _row(what: str, d: float, n: int) -> dict:
    return {"check": what, "max_dln": d, "n": n, "ok": d == 0.0 and n > 0}


def worst(pairs) -> tuple:
    """(max Δ, суммарное число строк) по списку (Δ, n)."""
    return max(d for d, _ in pairs), sum(n for _, n in pairs)


def h1_rows() -> list:
    out = []
    for name in ("H1-5.VOL", "H1-5.OBA"):
        res = []
        for s in cut.SEEDS:
            new, old = pd.read_parquet(h1.path_of(h1.cand(name), s)), pd.read_parquet(URE / f"{name}.t19.s{s}.parquet")
            res += [vs_old(new[new["part"] == p], old[old["part"] == p]) for p in ("chain", "tr_a", "tr_b", "es")]
        out.append(_row(f"{name}: новые прогнозы на прежних строках (chain, TR а, TR б, ES; 3 зерна) = прежние ряды", *worst(res)))
    return out


def h5_rows() -> list:
    res = [vs_old(pd.read_parquet(h5.OUT / f"{h5.ID}.t19.s{s}.parquet"), pd.read_parquet(URE / f"{h5.ID}.t19.s{s}.parquet")) for s in cut.SEEDS]
    return [_row(f"{h5.ID}: новый сырой прогноз на прежних строках (3 зерна) = прежний ряд", *worst(res))]


def h22_rows(out: Path) -> list:
    res = []
    for s in cut.SEEDS:
        new, old = pd.read_parquet(out / f"h22.t19.s{s}.parquet"), pd.read_parquet(URE / f"h22.t19.s{s}.parquet")
        res += [vs_old(new[new["part"] == p], old[old["part"] == p]) for p in ("f3", "mon")]
    return [_row("h22: F3 и MON шага 2019 на прежних строках (3 зерна) = прежние ряды", *worst(res))]
