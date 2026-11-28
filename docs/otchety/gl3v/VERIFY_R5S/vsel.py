"""Р5-VERS: выбор калибровки правилом (24) на собственном ряде версии (толкование (37)) — своя реализация."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

import vlib as V

ORDER = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # простое → сложное (КЛ5 нет)
REL_MIN, YEARS_MIN, P_MAX, TIE = 0.5, 3, 0.10, 0.5


def _lrv(x, lag):
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
    return v


def contrast_p1(L: pd.DataFrame, h: int) -> float:
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index().to_numpy()
    if len(z) < 3 or float(np.std(z)) == 0.0:
        return 1.0
    t = z.mean() / np.sqrt(_lrv(z, max(h - 1, 1)) / len(z))
    return float(sps.norm.sf(t))


def years_better(L: pd.DataFrame) -> int:
    k = 0
    for y in range(2017, 2022):
        s = L[L["year"] == y]
        q = s.groupby("ticker")[["a", "b"]].mean()
        k += int(len(q) == 17 and q["a"].mean() < q["b"].mean())
    return k


def select(raw: list, h: int, variants=ORDER) -> dict:
    """raw — кадры (по зёрнам) без калибровки. Возвращает таблицу вариантов и выбор. Строгий dev."""
    rows, base_m = {}, None
    for v in variants:
        L = V.pair([V.calibrated(d, v) for d in raw], raw, h, "dev")
        a, b = V.m17(L, "a"), V.m17(L, "b")
        base_m = b
        r = {"M17": a, "rel": (1 - a / b) * 100, "yb": years_better(L), "p1": contrast_p1(L, h)}
        r["acc"] = bool(r["rel"] >= REL_MIN and r["yb"] >= YEARS_MIN and r["p1"] < P_MAX)
        rows[v] = r
    ok = {v: r for v, r in rows.items() if r["acc"]}
    pick = "KL0"
    if ok:
        best = min(r["M17"] for r in ok.values())
        pick = next((v for v in variants if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), "KL0")
    return {"rows": rows, "pick": pick, "M17_KL0": base_m}


def final_frames(raw: list, pick: str) -> list:
    return [V.calibrated(d, pick) for d in raw]
