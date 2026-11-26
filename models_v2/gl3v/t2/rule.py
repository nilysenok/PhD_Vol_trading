"""Правило принятия ступени A1–A7 (карточка 4.2), tie-break (4.2) и условия X4b (4.3). Метрика — D1_dev, среднее 3 зёрен."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t2.spec import SEEDS

YEARS = tuple(range(2017, 2022))
THR = {"X1d": 0.5, "X2b": 0.5}  # остальные необязательные ступени — 1,0 %
ORDER = {"X3": ("X3c", "X3a", "X3b"), "X4": ("X4a", "X4b"), "X6": ("X6a", "X6b"), "X5": ("S1", "S2", "S4", "S3")}


def _frames(ser: dict, name: str) -> dict:
    return {f"{name}{s}": d[["date", "ticker", "rv", "f"]] for s, d in ser.items()}


def d1_seed(ser: dict, name: str = "m") -> dict:
    """D1_dev по зёрнам одного ряда."""
    out = {}
    for s, d in ser.items():
        L = evalq.align({name: d[["date", "ticker", "rv", "f"]]})
        out[s] = float(evalq.d1(L, [name], YEARS)[name])
    return out


def _align_pair(prev: dict, new: dict):
    """Потери по зёрнам и их среднее по зёрнам: (L с колонками prev,new — среднее; список L по зёрнам)."""
    Ls = []
    for s in prev:
        Ls.append(evalq.align({"prev": prev[s][["date", "ticker", "rv", "f"]], "new": new[s][["date", "ticker", "rv", "f"]]}))
    Lm = Ls[0].copy()
    for c in ("prev", "new"):
        Lm[c] = np.mean([L[c].to_numpy() for L in Ls], axis=0)
    return Lm, Ls


def _out_share(ser: dict) -> float:
    """Доля тикер-лет с медианой F/RV вне [0,5; 2] (в %), среднее по зёрнам."""
    vals = []
    for d in ser.values():
        d = d[d["rv"] > 0]
        r = (d["f"] / d["rv"]).groupby([d["ticker"], d["date"].dt.year]).median()
        vals.append(100.0 * float(((r < 0.5) | (r > 2.0)).mean()))
    return float(np.mean(vals))


def _out_share_alt(ser: dict) -> float:
    """Толкование 2 для A6: доля тикер-лет, где медиана F / медиана RV (а не медиана отношений) вне [0,5; 2], в %, среднее по зёрнам."""
    vals = []
    for d in ser.values():
        d = d[d["rv"] > 0]
        g = d.groupby([d["ticker"], d["date"].dt.year])
        r = g["f"].median() / g["rv"].median()
        vals.append(100.0 * float(((r < 0.5) | (r > 2.0)).mean()))
    return float(np.mean(vals))


def _small_trees(ser: dict) -> int:
    """Сумма по зёрнам числа шагов с числом деревьев < 10."""
    return int(sum((d.groupby("step")["trees"].first() < 10).sum() for d in ser.values()))


def compare(prev: dict, new: dict, h: int, thr: float, full: bool = True) -> dict:
    """Критерии A1–A7 нового ряда относительно предыдущего. prev/new: {seed: кадр (date, ticker, rv, f, step, trees)}."""
    Lm, Ls = _align_pair(prev, new)
    dp =np.array([evalq.d1(L, ["prev"], YEARS)["prev"] for L in Ls])
    dn = np.array([evalq.d1(L, ["new"], YEARS)["new"] for L in Ls])
    # D1 по среднему зёрен берём как среднее D1 по зёрнам (линейно); Lm даёт то же значение
    gain = evalq.rel_adv(float(dn.mean()), float(dp.mean()))
    half_range = 0.5 * 100.0 * (dp.max() - dp.min()) / dp.mean()
    by = evalq.by_year(Lm, ["prev", "new"]).loc[list(YEARS)]
    tick = evalq.by_ticker(Lm, ["prev", "new"], YEARS)
    dm = stats.dm(Lm, "prev", "new", h)
    out_p, out_n = _out_share(prev), _out_share(new)
    sm_p, sm_n = _small_trees(prev), _small_trees(new)
    r = {"gain_pct": gain, "thr": max(thr, half_range), "half_range": half_range,
         "years_better": int((by["new"] < by["prev"]).sum()),
         "seeds_gain": [evalq.rel_adv(float(a), float(b)) for a, b in zip(dn, dp)],
         "tickers_better": int((tick["new"] < tick["prev"]).sum()), "p_nw1": dm["nw"]["p1"], "t_nw": dm["nw"]["t"],
         "p_simple1": dm["simple"]["p1"], "out_prev": out_p, "out_new": out_n, "trees_lt10_prev": sm_p,
         "trees_lt10_new": sm_n, "q2020_ratio": float(by.loc[2020, "new"] / by.loc[2020, "prev"]),
         "D1_prev": float(dp.mean()), "D1_new": float(dn.mean()), "sd_new": float(dn.std(ddof=1)),
         "year_gain": {int(y): evalq.rel_adv(float(by.loc[y, "new"]), float(by.loc[y, "prev"])) for y in YEARS}}
    r["A"] = {"A1": gain >= r["thr"], "A2": r["years_better"] >= 4, "A3": all(g > 0 for g in r["seeds_gain"]),
              "A4": r["tickers_better"] >= 12, "A5": r["p_nw1"] <= 0.10, "A6": (out_n - out_p) <= 2.0 and sm_n <= sm_p,
              "A7": r["q2020_ratio"] <= 1.05}
    r["pass"] = all(r["A"].values())
    # A6, толкование 2 (медиана F / медиана RV): записывается рядом, решение принимается по основному (медиана отношений, карточка 1.3)
    oa_p, oa_n = _out_share_alt(prev), _out_share_alt(new)
    r.update({"out_prev_alt": oa_p, "out_new_alt": oa_n, "A6_alt": (oa_n - oa_p) <= 2.0 and not sm_n > sm_p})
    r["pass_alt"] = r["A6_alt"] and all(v for k, v in r["A"].items() if k != "A6")
    return r


def winner_alt(names: tuple, vs_prev: dict):
    """Победитель при толковании 2 для A6: первый по порядку простоты с pass_alt (без замены более сложной; справочно)."""
    return next((n for n in names if n in vs_prev and vs_prev[n].get("pass_alt")), None)


def simpler_equiv(res: dict) -> bool:
    """A2–A7 (без порога A1) для сравнения с простейшим прошедшим."""
    return all(v for k, v in res["A"].items() if k != "A1")


def choose(names: tuple, prev: dict, cands: dict, h: int, thr: float) -> tuple:
    """Победитель ступени по порядку простоты: первый прошедший A1–A7; более сложный заменяет, если лучше текущего на ≥ 1,0 % при A2–A7.
    Возвращает (имя|None, {имя: результат compare к prev}, {имя: результат compare к победителю})."""
    vs_prev = {n: compare(prev, cands[n], h, thr) for n in names if n in cands}
    passed = [n for n in names if n in vs_prev and vs_prev[n]["pass"]]
    if not passed:
        return None, vs_prev, {}
    win, vs_win = passed[0], {}
    for n in passed[1:]:
        c = compare(cands[win], cands[n], h, 1.0)
        vs_win[n] = c
        if c["pass"]:  # выигрыш ≥ 1,0 % (A1 с порогом не ниже половины размаха) и A2–A7 к текущему победителю
            win = n
    return win, vs_prev, vs_win
