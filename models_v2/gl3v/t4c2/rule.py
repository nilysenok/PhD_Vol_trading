"""Цикл 2 гибрида: правило принятия R1 цикла 1 (пороги те же, `t4.c1_r1`), но решение — по М17 dev (толкование (34), ↺ 1 карточки).

Показатель решения: М17 dev = равновзвешенное среднее по бумагам QLIKE бумаги (`common.m17`); по годам — М17 года (внутри года — бумага, затем среднее).
(а) 1 − М17_X/М17_B ≥ 0,5 %; (б) лучше в ≥ 3 из 5 лет (М17 года) и ни в одном году не хуже более чем на 5 %; (в) лучше на ≥ 10 из 17 бумаг;
(г) односторонний DM (Ньюи–Уэст, лаг max(h−1,1)) p < 0,10; (д) не хуже базы на зерне 42 (М17); (е) против контроля — не хуже по М17 и DM p < 0,10.
D1 dev считается рядом (`d1_*`, `adv_d1`); `sign_diverge` = знаки преимущества по М17 и по D1 различаются (флаг в отчёт, решение дирижёра).
`strict=False` — только для синтетики с числом бумаг ≠ 17 (боевой путь — строго, `M17Refusal` при ≠ 17).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, stats
from models_v2.gl3v.t4 import c1_data as D, c1_r1 as R

pick, reasons = R.pick, R.reasons
ADV_MIN, YEARS_BETTER, YEAR_WORST, TICK_BETTER, P_MAX = R.ADV_MIN, R.YEARS_BETTER, R.YEAR_WORST, R.TICK_BETTER, R.P_MAX


def _mean(T: pd.DataFrame, strict: bool) -> pd.Series:
    return M17.m17(T) if strict else T.mean(axis=0)


def m17_dev(L: pd.DataFrame, names: list, strict: bool = True) -> pd.Series:
    return _mean(M17.per_ticker(L, names, D.DEV_YEARS), strict)


def m17_years(L: pd.DataFrame, names: list, strict: bool = True) -> pd.DataFrame:
    """М17 по годам dev: строки — годы, столбцы — ряды."""
    return pd.DataFrame({y: _mean(M17.per_ticker(L, names, [y]), strict) for y in D.DEV_YEARS if y in set(L["year"])}).T


def _L(fr, series: dict) -> pd.DataFrame:
    return evalq.align({k: D.series(fr, v) for k, v in series.items()})


def r1(fr, h: int, base, alt, base42, alt42, ctls: dict | None = None, strict: bool = True) -> dict:
    """base, alt — ln прогнозов; base42, alt42 — на зерне 42; ctls — {имя: ln прогноза контроля}. Решение — по М17 dev."""
    ctls = ctls or {}
    L = _L(fr, {"B": base, "X": alt, **{f"C_{k}": v for k, v in ctls.items()}})
    names = ["B", "X"] + [f"C_{k}" for k in ctls]
    mm, d1 = m17_dev(L, names, strict), evalq.d1(L, names, D.DEV_YEARS)
    yr = m17_years(L, ["B", "X"], strict)
    T = M17.per_ticker(L, ["B", "X"], D.DEV_YEARS)
    L42 = _L(fr, {"B": base42, "X": alt42})
    m42 = m17_dev(L42, ["B", "X"], strict)
    dm = stats.dm(L, "B", "X", h)["nw"]["p1"]
    out = dict(m17_base=float(mm["B"]), m17_alt=float(mm["X"]), d1_base=float(d1["B"]), d1_alt=float(d1["X"]),
               adv=float(1 - mm["X"] / mm["B"]), adv_d1=float(1 - d1["X"] / d1["B"]),
               years_better=int((yr["X"] < yr["B"]).sum()), year_worst=float((yr["X"] / yr["B"] - 1).max()),
               tickers_better=int((T["X"] < T["B"]).sum()), p_dm=float(dm), d1_alt42=float(m42["X"]), d1_base42=float(m42["B"]))
    out["sign_diverge"] = bool(np.sign(out["adv"]) != np.sign(out["adv_d1"]))
    out["a"] = out["adv"] >= ADV_MIN
    out["b"] = out["years_better"] >= YEARS_BETTER and out["year_worst"] <= YEAR_WORST
    out["c"] = out["tickers_better"] >= TICK_BETTER
    out["d"] = out["p_dm"] < P_MAX
    out["e42"] = out["d1_alt42"] <= out["d1_base42"]
    ctl_ok, det = True, {}
    for k in ctls:
        p = stats.dm(L, f"C_{k}", "X", h)["nw"]["p1"]
        ok = bool(mm["X"] <= mm[f"C_{k}"] and p < P_MAX)
        det[k] = dict(m17=float(mm[f"C_{k}"]), d1=float(d1[f"C_{k}"]), p=float(p), ok=ok)
        ctl_ok &= ok
    out["ctl"], out["f_ctl"] = det, ctl_ok
    out["base_pass"] = bool(out["a"] and out["b"] and out["c"] and out["d"] and out["e42"])
    out["pass"] = bool(out["base_pass"] and ctl_ok)
    return out
