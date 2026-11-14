"""S-AL (Ж-270; `docs/otchety/harj_struct/S_AL_SPEC.md`, разд. 3, 8), лист AL-CORE: правило К1 и общий проход двух процедур R.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Меняется ровно одно: тай-брейк выбора λ. Старая процедура — `r_walk` без правок (импортом).
Правило: w_λ = #{b: G_{λ,b} < 0}; A = {w ≥ 2}; нет A — λ* = 0; W = max w, ничья T = {w = W}; |T| = 1 — этот λ; |T| ≥ 2 — λ* = argmin Ḡ_λ по T
(Ḡ = (G₁ + G₂ + G₃)/3, float64, в порядке блоков; точное равенство Ḡ — больший λ). `tie = "large"` — старая процедура побитно.
Публичное API:
- `decide_al(G, tie="gbar") -> (λ*, w)` — как `r_walk.decide`; `tied(G)` — есть ли ничья среди допущенных;
- `month2(ctx, P, days, c0) -> {"old": dict, "new": dict}`: G — один вызов `r_walk.choose(ctx, P, "R", "blocks")`; "old" — схема и значения `r_walk.fit_month` побитно;
  "new" — та же схема при λ* = decide_al(G, "gbar") (при совпадении λ* — те же θ и C) + поле `tie`;
- `walk2(ctx, positions=None) -> {"old": DataFrame, "new": DataFrame}` — помесячный цикл `r_walk.month_bounds`, `r_loss.pool_of`, сборка `r_walk.assemble("rck", ctx, parts)`
  + колонки `tie` (ничья в месяце выпуска), `lam_other` (λ* другой процедуры).
Проверки — `al_core_chk.py`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import copy

import numpy as np

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
TIES = ("gbar", "large")


def _w_ok(G: dict) -> tuple:
    w = {lam: sum(g < 0 for g in G[lam]) for lam in RW.LAMS}
    return w, [lam for lam in RW.LAMS if w[lam] >= RW.MIN_W]


def _ties(G: dict) -> tuple:
    w, ok = _w_ok(G)
    if not ok:
        return w, []
    top = max(w[k] for k in ok)
    return w, [lam for lam in ok if w[lam] == top]


def tied(G: dict) -> bool:
    return len(_ties(G)[1]) > 1


def decide_al(G: dict, tie: str = "gbar") -> tuple:
    """G: λ → [G по блокам]. Возвращает (λ*, w); λ* = 0.0 — θ = 0."""
    if tie not in TIES:
        raise ValueError("tie: %r не из %s" % (tie, TIES))
    w, T = _ties(G)
    if not T:
        return 0.0, w
    if len(T) == 1 or tie == "large":
        return max(T), w
    gbar = {lam: sum(G[lam]) / len(G[lam]) for lam in T}
    best = min(gbar.values())
    return max(lam for lam in T if gbar[lam] == best), w


def _month(ctx, P, days, c0, lam: float, w: dict, G: dict) -> dict:
    """Тело `r_walk.fit_month` после выбора λ* (схема и значения те же)."""
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(RL.n_par(ctx.arch)), C=np.asarray(c0, float).copy())
    cm = RW.stats_of(ctx.x0_train, P, "R")
    out.update(active=True, lam=lam, w=tuple(w[k] for k in RW.LAMS), c=cm[0], m=cm[1])
    for i, k in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        th = RL.fit_r(ctx.view_train(P), ctx.arch, lam, out["c"], out["m"], RW.LOSS_MODE["R"], corr=ctx.corr(P))
        out.update(theta=np.mean(th, axis=0), C=np.exp(RL.predict_lnc(th, ctx.view(days), ctx.arch)))
    return out


def month2(ctx, P, days, c0) -> dict:
    if len(P) < RW.MIN_POOL:
        old = RW.fit_month(ctx, P, days, c0, "R", "blocks")
        return {"old": old, "new": dict(copy.deepcopy(old), tie=False)}
    lam_o, w, G = RW.choose(ctx, P, "R", "blocks")
    lam_n = decide_al(G, "gbar")[0]
    old = _month(ctx, P, days, c0, lam_o, w, G)
    new = copy.deepcopy(old) if lam_n == lam_o else _month(ctx, P, days, c0, lam_n, w, G)
    new["tie"] = tied(G)
    return {"old": old, "new": new}


def walk2(ctx, positions=None) -> dict:
    n, nan = len(ctx.x), float("nan")
    c8, po, pn = ctx.x["C"].to_numpy(float), [], []
    tie, lo, ln = np.zeros(n, bool), np.full(n, nan), np.full(n, nan)
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        r = month2(ctx, RL.pool_of(ctx.arch, ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b])
        po.append((a, b, r["old"]))
        pn.append((a, b, r["new"]))
        tie[a:b], lo[a:b], ln[a:b] = r["new"]["tie"], r["old"]["lam"], r["new"]["lam"]
    old, new = RW.assemble("rck", ctx, po), RW.assemble("rck", ctx, pn)
    old["tie"], new["tie"], old["lam_other"], new["lam_other"] = tie, tie, ln, lo
    return {"old": old, "new": new}
