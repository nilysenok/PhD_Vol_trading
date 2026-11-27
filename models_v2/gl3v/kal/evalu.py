"""Оценка калиброванных рядов против КЛ0 и правило выбора на строгом dev (раздел 4 `KAL/PROTOKOL_KAL.md`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq, m17, m17_extra, stats
from ..common.m17_table import TOL_EQ, WINDOWS
from . import spec

REL_MIN = 0.5  # снижение М17 dev против КЛ0, %
YEARS_MIN = 3  # из 5 лет dev
P_MAX = 0.10  # односторонний DM-контраст М17
TIE = 0.5  # допустимое ухудшение выбранной против лучшей принятой, %


def pair_L(base: list, alt: list) -> pd.DataFrame:
    """Таблица потерь на общих строках: a — калиброванный ряд, b — КЛ0 (среднее потерь по зёрнам)."""
    fr = {f"b{i}": d for i, d in enumerate(base)} | {f"a{i}": d for i, d in enumerate(alt)}
    L = evalq.align(fr)
    L["a"] = L[[f"a{i}" for i in range(len(alt))]].mean(axis=1)
    L["b"] = L[[f"b{i}" for i in range(len(base))]].mean(axis=1)
    return L[["date", "ticker", "rv", "year", "a", "b"]]


def window(L: pd.DataFrame, h: int, w: str) -> pd.DataFrame:
    """Окно dev (строго t⁺ ≤ 31.12.2021, ключи dev-панели) или full."""
    return m17_extra.strict(L, h) if w == "dev" else L


def contrast_p(L: pd.DataFrame, h: int, years) -> dict:
    """Односторонний DM-контраст М17: z_t = Σ_i (L0 − Lk)/(17·n_i) по дате, t Ньюи–Уэста с лагом max(h − 1, 1); p1 — «КЛk лучше КЛ0»."""
    sub = L[L["year"].isin(list(years))]
    n = sub.groupby("ticker")["a"].transform("size").to_numpy(float)
    z = pd.Series((sub["b"] - sub["a"]).to_numpy() / (m17.N_TICKERS * n), index=sub["date"].to_numpy()).groupby(level=0).sum().sort_index()
    if len(z) < 3 or float(np.std(z.to_numpy())) == 0.0:
        return {"t": float("nan"), "p1": 1.0}
    r = stats.t_nw(z.to_numpy(), stats.lag_for(h))
    return {"t": r["t"], "p1": r["p1"]}


def years_better(L: pd.DataFrame, years) -> int:
    """Число лет (по году даты прогноза), где М17 калиброванного ряда ниже, чем у КЛ0."""
    yr, _ = m17.m17_by_year(L, ["a", "b"], list(years))
    return int((yr["a"] < yr["b"]).sum())


def check(L: pd.DataFrame, h: int, w: str) -> dict:
    """Показатели окна: М17 и D1 обоих рядов, снижение М17 в %, счёт бумаг, лет лучше, DM-контраст."""
    years = WINDOWS[w]
    Lw = window(L, h, w)
    r = m17.robust(Lw, ["a", "b"], years, base="b", tol=TOL_EQ)
    a, b = r["a"]["m17"], r["b"]["m17"]
    out = {"window": w, "n_rows": int(Lw["year"].isin(years).sum()), "M17": a, "M17_KL0": b, "rel_pct": (1.0 - a / b) * 100.0,
           "D1": float(evalq.d1(Lw, ["a"], years)["a"]), "D1_KL0": float(evalq.d1(Lw, ["b"], years)["b"]),
           "n_impr": r["a"]["n_impr"], "n_worse": r["a"]["n_worse"], "n_eq": r["a"]["n_eq"], "years_better": years_better(Lw, years)}
    return out | {f"dm_{k}": v for k, v in contrast_p(Lw, h, years).items()}


def accepted(d: dict) -> bool:
    """Три условия правила принятия на dev."""
    return d["rel_pct"] >= REL_MIN and d["years_better"] >= YEARS_MIN and d["dm_p1"] < P_MAX


def choose(dev: dict) -> str:
    """`dev[variant]` — результат `check(…, "dev")`. Из принятых — самая простая, если её М17 не хуже лучшей принятой более чем на TIE %; иначе KL0."""
    ok = {v: d for v, d in dev.items() if accepted(d)}
    if not ok:
        return "KL0"
    best = min(d["M17"] for d in ok.values())
    for v in spec.ORDER:
        if v in ok and ok[v]["M17"] <= best * (1.0 + TIE / 100.0):
            return v
    return "KL0"
