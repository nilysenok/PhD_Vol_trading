"""Р7-K9, K9-2: ступень F5cs (h5, условная при принятии F5c) — доверие по состоянию под процедурой R (карточка h5 разд. 3).

ln F = ln F5c + Σ_s δ_s·1[s(d) = s]·(ln HH½ − ln P5½), s — PIT-терциль σ бумаги (`stupeni.pit_state_sigma`); κ_s = ⅓ + δ_s, δ_s ∈ [−0,2; 0,3] (границы сетки карточки — ограничения L-BFGS-B ↺),
три параметра. θ = δ = 0 ⇔ F5cs ≡ F5c побитно (вложенный контроль, право отказа процедуры R). Оператора S и свободных членов нет.
Помесячно (первый торговый день месяца D): пул — пары с t⁺ < D строго (`t4c7.walk.closed`, не «закрыто + 1»), включение — ≥ 252 закрытых дат; блоки валидации — 3 последних по min(84, n/6) дат t⁺,
T_b — пары с t⁺ раньше первой даты d блока минус эмбарго h = 5 сессий (`t4c7.walk.blocks_of`, `RSpec(embargo=h)` явно, № 99, 228); потеря обучения — ρ_κ (режим R `proc_r_loss`, c и m по T_b) + λΣδ²,
λ ∈ {0,1; 0,01; 0,001} (`common.proc_r.GRID`); валидация — обычная QLIKE в М17-свёртке на итоге F5cs; точка допущена при выигрыше против θ = 0 минимум в 2 блоках из 3
(`common.proc_r.decide`, ничья — более сильное сжатие). F5csp — то же на состоянии, сдвинутом на 252 сессии бумаги (первые 252 — средний терциль)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common.proc_r_loss import loss_grad, stats_of
from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c9 import stupeni as ST

BOX = (-0.2, 0.3)                                    # сетка δ_s карточки: {−0,2; …; 0,3} — границы допустимого δ
LAMS = (1e-1, 1e-2, 1e-3)
EMBARGO_H = 5
N_STATES = 3


def design(z, state) -> np.ndarray:
    """X (n × 3): (ln HH½ − ln P5½)·1[s]."""
    z, s = np.asarray(z, float), np.asarray(state, int)
    return z[:, None] * (s[:, None] == np.arange(N_STATES)[None, :])


def fit(X, lnf0, y, T, lam: float, box=BOX) -> np.ndarray:
    """δ на пуле T: потеря ρ_κ (режим R) + λΣδ², границы `box`; старт 0."""
    x0 = np.asarray(y, float) * np.exp(-np.asarray(lnf0, float))
    c, m = stats_of(x0, T, "R")
    pen = np.ones(X.shape[1])
    fun = lambda th: loss_grad(th, X[T], lnf0[T], np.log(y[T]), lam, c, m, "R", pen)  # noqa: E731
    r = minimize(fun, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", bounds=[box] * X.shape[1], options=dict(maxiter=500, ftol=1e-10))
    return r.x


def qv(y, lnf, tk) -> float:
    """Валидационная потеря: М17-свёртка обычной QLIKE (как `t4c7.walk.m17`)."""
    return W.m17(y, lnf, tk)


def fit_month(X, lnf0, y, d, tp, tk, D, days, h: int = EMBARGO_H, lams=LAMS, embargo=None, closed=W.closed) -> dict:
    """Одна переоценка в первый торговый день D. -> dict(theta (3), g на `days`, active, lam, won, G (λ × блок))."""
    emb = h if embargo is None else embargo
    P = closed(tp, D)
    nd = len(np.unique(d[P]))
    out = dict(D=D, active=False, lam=0.0, won=0, theta=np.zeros(X.shape[1]), g=np.zeros(len(days)), G={x: [] for x in lams}, n_dates=nd, n_pairs=len(P))
    if nd < W.RSpec().min_pool:
        return out
    bl = W.blocks_of(d, tp, P, W.RSpec(embargo=emb))
    G = {x: [] for x in lams}
    for T, V in bl:
        base = qv(y[V], lnf0[V], tk[V])
        for x in lams:
            th = fit(X, lnf0, y, T, x)
            G[x].append(qv(y[V], lnf0[V] + X[V] @ th, tk[V]) - base)
    lam, w = PR.decide(G, "blocks", W.RSpec().rule_k, tuple(lams))
    out.update(active=True, lam=lam, won=(w[lam] if lam else 0), G=G)
    if lam > 0.0:
        th = fit(X, lnf0, y, P, lam)
        out.update(theta=th, g=X[days] @ th)
    return out


def walk(fr: dict, hh, state, h: int = EMBARGO_H, lams=LAMS, embargo=None, closed=W.closed) -> tuple:
    """Помесячный проход F5cs. -> (ln F5cs на всех строках, [снимки месяцев]). Месяцы без точки и до первого активного — ln F5c побитно."""
    p5 = fr["b0"]
    lnf0 = ST.f5c(p5, hh)
    X = design(np.asarray(hh) - p5, state)
    d, tp, tk, y = fr["d"], fr["tp"], fr["tk"], fr["y"]
    refit = W.refit_dates(d)
    ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
    out, snaps = lnf0.copy(), []
    for D, E in zip(refit, ends):
        days = np.flatnonzero((d >= D) & (d < E))
        r = fit_month(X, lnf0, y, d, tp, tk, D, days, h, lams, embargo, closed)
        out[days] = lnf0[days] + r["g"]
        snaps.append({k: v for k, v in r.items() if k != "g"})
    return out, snaps


def f5cs(fr: dict, hh=None, state=None) -> tuple:
    hh = fr["hh"] if hh is None else hh
    st = fr["state"] if state is None else state
    return walk(fr, hh, st)


def f5csp(fr: dict, hh=None) -> tuple:
    """Контроль: состояние s сдвинуто на 252 сессии бумаги без переноса (первые 252 — средний терциль)."""
    st = ST.shifted(fr["state"], fr["tk"], fr["d"], fill=1.0).astype(int)
    return walk(fr, fr["hh"] if hh is None else hh, st)


def level_dev(d_theta) -> float:
    """Отклонение допустимости: максимум выхода θ за границы BOX (0 — внутри)."""
    t = np.asarray(d_theta, float)
    return float(max(0.0, (BOX[0] - t).max(), (t - BOX[1]).max()))


def snaps_table(snaps: list):
    import pandas as pd
    rows = []
    for s in snaps:
        g = s["G"]
        rows.append(dict(D=str(np.datetime_as_string(s["D"], unit="D")), active=bool(s["active"]), lam=float(s["lam"]), won=int(s["won"]), n_dates=int(s["n_dates"]), n_pairs=int(s["n_pairs"]),
                         d0=float(s["theta"][0]), d1=float(s["theta"][1]), d2=float(s["theta"][2]), **{f"G{i}_{j}": float(g[x][j]) if g[x] else float("nan") for i, x in enumerate(g) for j in range(3)}))
    return pd.DataFrame(rows)
