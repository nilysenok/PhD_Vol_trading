"""T3, цикл 1: поправка уровня K (post-hoc по ES-остаткам), контроль к1, правила R1/R2 карточки (разд. 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t3 import core

EPS = core.EPS
YEARS = range(2017, 2022)
KINDS = ("K1", "K1p", "K2", "K3", "K4", "K5", "K6")


def resid(es: pd.DataFrame) -> pd.Series:
    """ln-остатки ES-блока: ln(RV + eps) − ln f_es."""
    return np.log(es["rv"] + EPS) - np.log(es["f_es"])


def _s2(e: np.ndarray) -> float:
    return float(np.var(e, ddof=1)) if len(e) > 1 else 0.0


def c_for(kind: str, es: pd.DataFrame, Y: int):
    """Множитель(и) поправки шага Y: число или Series по бумаге (K4). `es` — ES-прогнозы всех шагов ≤ Y."""
    cur = es[es["step"] == Y]
    e = resid(cur).to_numpy()
    if kind == "K1":
        return float(np.exp(_s2(e) / 2))
    if kind == "K1p":
        prev = es[es["step"] == Y - 1]
        return float(np.exp(_s2(resid(prev).to_numpy()) / 2)) if len(prev) else 1.0
    if kind == "K2":
        mad = float(np.median(np.abs(e - np.median(e))))
        return float(np.exp((1.4826 * mad) ** 2 / 2))
    if kind == "K3":
        sub = es[es["step"].between(Y - 2, Y)]
        return float(np.exp(_s2(resid(sub).to_numpy()) / 2))
    if kind == "K4":
        pool = _s2(e)
        er = resid(cur)
        g = er.groupby(cur["ticker"])
        n, s2 = g.size(), g.var(ddof=1).fillna(0.0)
        return np.exp(((n * s2 + 50 * pool) / (n + 50)) / 2)
    if kind == "K5":
        return float(np.mean(cur["rv"] / cur["f_es"]))
    if kind == "K6":
        return float(np.mean(np.exp(e)))
    raise ValueError(kind)


def apply_k(kind: str, fc: pd.DataFrame, es: pd.DataFrame) -> pd.DataFrame:
    """Копия прогноза с множителем поправки шага (год даты) для каждой строки."""
    out = fc.copy()
    yr = out["date"].dt.year
    for Y in sorted(yr.unique()):
        c = c_for(kind, es, int(Y))
        m = yr == Y
        out.loc[m, "f"] = out.loc[m, "f"].to_numpy() * (out.loc[m, "ticker"].map(c).to_numpy() if isinstance(c, pd.Series) else c)
    return out


def control_c1(pr: pd.DataFrame, y: np.ndarray, split_fn, kind: str, years=range(2017, 2022)):
    """Контроль к1: расширяющееся среднее ln RV по бумаге на fit-части × та же поправка (остатки ES-блока этого контроля)."""
    lr = pd.Series(y, index=pr.index)
    fcs, ess = [], []
    for Y in years:
        fit, es, test, _ = split_fn(pr, Y)
        mu = lr.loc[fit].groupby(pr.loc[fit, "ticker"]).mean()
        e_f = np.exp(pr.loc[es, "ticker"].map(mu).to_numpy())
        t_f = np.exp(pr.loc[test, "ticker"].map(mu).to_numpy())
        ess.append(pr.loc[es, ["date", "ticker"]].assign(rv=pr.loc[es, "y"].to_numpy(), f_es=e_f, step=Y))
        fcs.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=t_f))
    fc, es = pd.concat(fcs, ignore_index=True), pd.concat(ess, ignore_index=True)
    return apply_k(kind, fc, es) if kind else fc


def compare(base: dict, cand: dict, h: int) -> dict:
    """R2-метрики кандидата против базы; base, cand — {seed: прогноз}. Сравнение по ряду потерь, усреднённому по seed."""
    fr = {f"b{s}": df for s, df in base.items()} | {f"c{s}": df for s, df in cand.items()}
    L = evalq.align(fr)
    bc, cc = [f"b{s}" for s in base], [f"c{s}" for s in cand]
    L["_b"], L["_c"] = L[bc].mean(axis=1), L[cc].mean(axis=1)
    d1 = evalq.d1(L, ["_b", "_c"] + bc + cc, years=YEARS)
    by = evalq.by_year(L, ["_b", "_c"]).loc[list(YEARS)]
    yg = (1 - by["_c"] / by["_b"]) * 100
    bt = evalq.by_ticker(L, ["_b", "_c"], YEARS)
    nw = stats.dm(L, "_b", "_c", h)["nw"]
    paired = set(base) == set(cand) and len(base) > 1
    seeds_ok = bool(all(d1[f"c{s}"] < d1[f"b{s}"] for s in base)) if paired else None
    out = {"D1_base": float(d1["_b"]), "D1_cand": float(d1["_c"]), "gain_pct": float(evalq.rel_adv(d1["_c"], d1["_b"])),
           "years_better": int((yg > 0).sum()), "worst_year_pct": float(yg.min()), "year_gain_pct": yg.round(2).tolist(),
           "tickers_better": int((bt["_c"] < bt["_b"]).sum()), "dm_nw_p1": float(nw["p1"]), "dm_nw_t": float(nw["t"]),
           "seeds_all_better": seeds_ok, "n": int(L["year"].isin(list(YEARS)).sum())}
    out["by_year_cand"] = by["_c"].round(4).tolist()
    return out


def r2_pass(m: dict) -> bool:
    # (б) «ни в одном году не хуже более чем на 5 %»: ровно −5,0 допустимо (граница включена)
    ok = m["gain_pct"] >= 1.0 and m["years_better"] >= 3 and (m["worst_year_pct"] > -5.0 or m["worst_year_pct"] == -5.0) and m["tickers_better"] >= 10 \
        and m["dm_nw_p1"] < 0.10
    return bool(ok and (m["seeds_all_better"] is not False))
