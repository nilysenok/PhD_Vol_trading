"""Цикл 1 гибрида: правило R1 карточки (разд. 5) — принятие ступени X против базы B. Пороги не менять (объявлены до счёта).

(а) 1 − D1_X/D1_B ≥ 0,5 %; (б) лучше в ≥ 3 из 5 лет и ни в одном году не хуже более чем на 5 %; (в) лучше на ≥ 10 из 17 бумаг;
(г) односторонний DM (Ньюи–Уэст, лаг max(h−1, 1), дневной ряд) p < 0,10; (д) не хуже базы на зерне 42 (D1);
(е) против собственного контроля: D1_X ≤ D1_ctl и DM p < 0,10 (у каждого контроля ступени).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t4 import c1_data as D

ADV_MIN, YEARS_BETTER, YEAR_WORST, TICK_BETTER, P_MAX = 0.005, 3, 0.05, 10, 0.10
TIE = 0.003


def _L(fr, series: dict) -> pd.DataFrame:
    return evalq.align({k: D.series(fr, v) for k, v in series.items()})


def r1(fr, h: int, base, alt, base42, alt42, ctls: dict | None = None) -> dict:
    """base, alt — ln прогнозов (зёрна: геометрическое среднее); base42, alt42 — то же на зерне 42; ctls — {имя: ln прогноза контроля}."""
    ctls = ctls or {}
    L = _L(fr, {"B": base, "X": alt, **{f"C_{k}": v for k, v in ctls.items()}})
    names = ["B", "X"] + [f"C_{k}" for k in ctls]
    d1 = evalq.d1(L, names, D.DEV_YEARS)
    yr = evalq.by_year(L, ["B", "X"])
    tk = evalq.by_ticker(L, ["B", "X"], D.DEV_YEARS)
    L42 = _L(fr, {"B": base42, "X": alt42})
    d142 = evalq.d1(L42, ["B", "X"], D.DEV_YEARS)
    dm = stats.dm(L, "B", "X", h)["nw"]["p1"]
    out = dict(d1_base=float(d1["B"]), d1_alt=float(d1["X"]), adv=float(1 - d1["X"] / d1["B"]),
               years_better=int((yr["X"] < yr["B"]).sum()), year_worst=float((yr["X"] / yr["B"] - 1).max()),
               tickers_better=int((tk["X"] < tk["B"]).sum()), p_dm=float(dm), d1_alt42=float(d142["X"]), d1_base42=float(d142["B"]))
    out["a"] = out["adv"] >= ADV_MIN
    out["b"] = out["years_better"] >= YEARS_BETTER and out["year_worst"] <= YEAR_WORST
    out["c"] = out["tickers_better"] >= TICK_BETTER
    out["d"] = out["p_dm"] < P_MAX
    out["e42"] = out["d1_alt42"] <= out["d1_base42"]
    ctl_ok, det = True, {}
    for k in ctls:
        p = stats.dm(L, f"C_{k}", "X", h)["nw"]["p1"]
        ok = bool(d1["X"] <= d1[f"C_{k}"] and p < P_MAX)
        det[k] = dict(d1=float(d1[f"C_{k}"]), p=float(p), ok=ok)
        ctl_ok &= ok
    out["ctl"], out["f_ctl"] = det, ctl_ok
    out["base_pass"] = bool(out["a"] and out["b"] and out["c"] and out["d"] and out["e42"])
    out["pass"] = bool(out["base_pass"] and ctl_ok)
    return out


def reasons(r: dict) -> str:
    names = {"a": "а<0,5%", "b": "б годы", "c": "в бумаги<10", "d": "г DM p>=0,10", "e42": "д зерно 42", "f_ctl": "е контроль"}
    bad = [v for k, v in names.items() if not r[k]]
    return "; ".join(bad) if bad else "прошла"


def pick(cands: dict, complexity: dict) -> str | None:
    """cands — {имя: r1-результат}, прошедшие; максимум adv; различие < 0,3 % → проще."""
    if not cands:
        return None
    best = max(cands, key=lambda k: cands[k]["adv"])
    near = [k for k in cands if cands[best]["adv"] - cands[k]["adv"] < TIE]
    return min(near, key=lambda k: (complexity[k], -cands[k]["adv"]))
