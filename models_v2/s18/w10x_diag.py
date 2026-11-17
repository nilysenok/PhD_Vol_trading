"""W10, роль M: диагностики разд. 4в плана `W10/W10_STAT_PLAN.md` — 24.02.2022, годы, концентрация выигрыша, цена ошибок. Чистые функции по массивам; ничего не пишут.
Справочно, без поправки, не критерий и не правило; вердикты — только по 2198 датам. Эталонные реализации — `sign_w10.py` статистика (G8)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w5_eval_t as T5
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import a_eval_yr as YR

DAY = pd.Timestamp("2022-02-24")
TOL = 1e-10
GROUPS = ("hi", "mid", "lo", "na")


def day_cols(ls: dict, h: str, b: str, tp, delta: float) -> dict:
    """Вклад дня c = 100·(l_h − l_b)(день)/(n·Q_b); Δ без вклада дня = Δ − c (тождество 1e-10); Δ и p DM на 2197 датах в своей базе, тот же протокол."""
    tp = pd.DatetimeIndex(tp)
    day = np.asarray(tp == DAY)
    d, n, qb = ls[h] - ls[b], len(tp), float(ls[b].mean())
    c = 100.0 * float(d[day].sum()) / (n * qb)
    direct = 100.0 * float(d[~day].sum()) / (n * qb)
    if abs((delta - c) - direct) > TOL:
        raise SystemExit("тождество Δ − c нарушено для %s против %s — отказ" % (h, b))
    r = AT._row("main", "M-0224", "", h, b, ls, tp, ~day)
    return dict(c_day_20220224=c, delta_wo_day=delta - c, delta_2197=r["delta_pct"], p_dm_2197=r["p_dm"], on_day=bool(delta < 0 and r["delta_pct"] >= 0))


def conc(lh, lb, tp) -> dict:
    """g_t = l_b − l_h (плюс — ряд лучше), G = Σ g; k₁ = ⌈0,01 n⌉, k₅ = ⌈0,05 n⌉; доли — от G (при G ≤ 0 не определены); месяцы — календарные месяцы t⁺."""
    g = np.asarray(lb, float) - np.asarray(lh, float)
    G, n = float(g.sum()), len(g)
    o = np.argsort(-g, kind="stable")
    k1, k5 = math.ceil(0.01 * n), math.ceil(0.05 * n)
    gm = pd.Series(g).groupby(np.asarray(pd.DatetimeIndex(tp).strftime("%Y-%m")), sort=True).sum()
    top3 = list(gm.sort_values(ascending=False, kind="stable").index[:3])
    share = (lambda s: s / G) if G > 0 else (lambda s: float("nan"))

    def dwo(k):
        keep = np.ones(n, bool)
        keep[o[:k]] = False
        return 100.0 * float((np.asarray(lh)[keep] - np.asarray(lb)[keep]).mean()) / float(np.asarray(lb)[keep].mean())
    return dict(G=G, k1=k1, k5=k5, share_top1=share(float(g[o[:k1]].sum())), share_top5=share(float(g[o[:k5]].sum())), share_top3m=share(float(gm[top3].sum())),
                months_top3="|".join(top3) if G > 0 else "нет чистого выигрыша (G ≤ 0)", delta_wo_top1=dwo(k1), delta_wo_top5=dwo(k5))


def thresholds(rv, tp, d, mode: str = "pit"):
    """PIT-пороги q90, q10 (np.percentile, linear) по RV пар, закрытых к d_i (t⁺_j ≤ d_i); закрытых < 252 — NaN. Режимы `all`, `self` — только мутанты самопроверки."""
    tpv, dv, rv = np.asarray(tp, "datetime64[ns]"), np.asarray(d, "datetime64[ns]"), np.asarray(rv, float)
    q90, q10 = np.full(len(rv), np.nan), np.full(len(rv), np.nan)
    for i in range(len(rv)):
        c = (tpv <= dv[i]) if mode == "pit" else (tpv <= tpv[i]) if mode == "self" else np.ones(len(rv), bool)
        if c.sum() >= 252:
            q90[i], q10[i] = np.percentile(rv[c], 90), np.percentile(rv[c], 10)
    return q90, q10


def groups(rv, q90, q10):
    return np.where(np.isnan(q90), "na", np.where(rv > q90, "hi", np.where(rv < q10, "lo", "mid")))


def price_rows(lh, lb, gr, hid: str, h: str, b: str, delta: float) -> list:
    """Группы по реализованной RV: доля дат, Q_h, Q_b, Δ_g в % Q_b группы, вклад c_g = 100·Σ(l_h − l_b)/(n·Q_b); Σ c_g = Δ. Только описание: принадлежность известна после RV."""
    n, qb = len(lh), float(np.mean(lb))
    cs = {g: 100.0 * float((lh - lb)[gr == g].sum()) / (n * qb) for g in GROUPS}
    gap = abs(sum(cs.values()) - delta)
    out = []
    for g in GROUPS:
        m = gr == g
        qh_, qb_ = (float(lh[m].mean()), float(lb[m].mean())) if m.any() else (np.nan, np.nan)
        out.append(dict(hypothesis=hid, series=h, base=b, split="rv_pit", kind="group", period=g, n=int(m.sum()), share_dates=float(m.mean()), q_h=qh_, q_b=qb_,
                        delta_pct=100.0 * (qh_ / qb_ - 1.0) if m.any() else np.nan, contrib_pct=cs[g], delta_total_pct=delta, p_dm=np.nan, sum_gap=gap))
    return out


def year_rows(tp, ls: dict, hid: str, h: str, b: str) -> list:
    """Периоды `a_eval_yr.years` (2018…2025, 2026_до_27.02, 2026_F, половины h1/h2): вклад c_p, Σ c_p = Δ (по kind), Δ и p DM периода (лаг nw_lag(n периода))."""
    yr = YR.years(tp, {h: ls[h], b: ls[b]}, [(h, b)])
    yr = yr[yr["base"] != "-"]
    mk = T5.masks(tp)
    gap = {k: abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for k, g in yr.groupby("kind")}
    out = []
    for _, r in yr.iterrows():
        m = mk[r["period"]]
        dm = S.dm_nw(ls[b][m], ls[h][m], S.nw_lag(int(m.sum()))) if m.sum() >= 30 else dict(p_one=np.nan)
        out.append(dict(hypothesis=hid, series=h, base=b, split="period", kind=r["kind"], period=r["period"], n=int(r["n"]), share_dates=float(m.mean()), q_h=r["q_series"], q_b=r["q_base"],
                        delta_pct=r["delta_pct"], contrib_pct=r["contrib_pct"], delta_total_pct=r["delta_total_pct"], p_dm=dm["p_one"], sum_gap=gap[r["kind"]]))
    return out
