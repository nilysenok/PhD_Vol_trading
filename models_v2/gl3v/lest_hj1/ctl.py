"""LEST HJ1: контроль воспроизведения. (1) метрика: М17 готовых рядов опоры K1E1 нашей функцией = записанному (`UPR11/decisions_HJ1.json`, допуск 1e-6); (2) расчёт: ряды K1E1 (dev и full), E2, G80, G94 (dev),
пересчитанные движком листа, совпадают с сохранёнными (`T1/T1s5.Z.K1E1…`, `T1/T1S7.h1.*`) — относительный допуск 1e-9 по f. Сохранённые ряды читаются с фильтром по дате ≤ 2025 (≥ 2026 не материализуется).
Full: у сохранённого ряда K1E1 17 строк (дата 2025-12-30) имеют цель t⁺ в 2026 (2026-01-05); окно листа — по дате цели до 31.12.2025, поэтому наш full на 17 строк короче: сверка по общим ключам, лишние строки перечислены.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core

from . import calc, spec as S

R = S.ROOT / "data/regen/gl3v/T1"
DEC = S.ROOT / "docs/otchety/gl3v/UPR11/decisions_HJ1.json"
TOL_M, TOL_F = 1e-6, 1e-9
STORED = {("K1E1", "dev"): "T1s5.Z.K1E1.KL0.dev.h1.parquet", ("K1E1", "full"): "T1s5.Z.K1E1.KL0.full.h1.parquet",
          ("E2", "dev"): "T1S7.h1.E2.KL0.dev.parquet", ("G80", "dev"): "T1S7.h1.G80.KL0.dev.parquet", ("G94", "dev"): "T1S7.h1.G94.KL0.dev.parquet"}


def read_stored(name: str, window: str) -> pd.DataFrame:
    d = pd.read_parquet(R / STORED[(name, window)], filters=[("date", "<=", pd.Timestamp(f"{S.LAST_YEAR}-12-31"))])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d[["date", "ticker", "rv", "f", "tp"]]


def metric_repro() -> dict:
    """М17 сохранённого K1E1 нашей функцией против записанного в решении UPR11 (dev 0,28474…, full 0,37627…)."""
    rec = json.loads(DEC.read_text())["base"]["m17"]
    out = {}
    for w in ("dev", "full"):
        fr = read_stored("K1E1", w)
        L = core.pair_losses([fr], [fr], S.H, w)
        mine = float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS[w]))["a"])
        out[w] = {"mine": mine, "recorded": float(rec[w]), "abs_diff": abs(mine - float(rec[w])), "ok": abs(mine - float(rec[w])) <= TOL_M}
    return out


def compare(mine: pd.DataFrame, stored: pd.DataFrame) -> dict:
    """Сверка на общих ключах (date, ticker): число строк, лишние у сохранённого (с целью позже 2025), максимум относительного расхождения f, равенство rv и tp."""
    m = mine.merge(stored, on=["date", "ticker"], how="outer", suffixes=("", "_s"), indicator=True)
    both = m[m["_merge"] == "both"]
    only_s, only_m = m[m["_merge"] == "right_only"], m[m["_merge"] == "left_only"]
    rel = np.abs(both["f"] - both["f_s"]) / np.abs(both["f_s"])
    return {"n_mine": len(mine), "n_stored": len(stored), "n_common": len(both), "only_mine": len(only_m), "only_stored": len(only_s),
            "only_stored_tp_max": str(pd.to_datetime(only_s["tp_s"]).min().date()) if len(only_s) else None,
            "only_stored_all_after_2025": bool((pd.to_datetime(only_s["tp_s"]) > pd.Timestamp(f"{S.LAST_YEAR}-12-31")).all()) if len(only_s) else True,
            "max_rel_f": float(rel.max()), "max_abs_f": float(np.abs(both["f"] - both["f_s"]).max()), "rv_equal": bool(np.allclose(both["rv"], both["rv_s"], rtol=1e-12, atol=0)),
            "tp_equal": bool((both["tp"] == both["tp_s"]).all()), "ok": bool(rel.max() <= TOL_F and len(only_m) == 0 and (only_s["tp_s"] > pd.Timestamp(f"{S.LAST_YEAR}-12-31")).all())}


def recompute(name: str, window: str) -> dict:
    """Пересчёт ступени / опоры движком листа и сверка с сохранённым рядом."""
    st = S.by_name(name)
    return compare(calc.series_of(st, window), read_stored(name, window))
