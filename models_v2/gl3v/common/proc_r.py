"""Процедура R серий S, общий модуль главы 3 (Р5-RPORT, толкование (104)). Часть 2: пул, блоки, правило, помесячный проход.
Статус: DEVELOPMENT. Потеря и подгонка — `proc_r_loss.py`. Источник: `models_v2/s18/r_walk.py` (не импортируется).
Интерфейс для панели: `Panel(X, lnf0, y, d, tp, tk)` — X (n×k) признаки, lnf0 = ln F⁰ (ядро и слои), y = RV цели, d — дата признаков, tp — t⁺ (дата закрытия цели, tp > d), tk — код бумаги.
- `Cfg`: `mode` "R" | "plain" | "Rm1"; `rule` "blocks" (2 из 3) | "single" (одна валидация); `val` = 126 (`r_walk.py:33`) и `nb` = 3 — число дат t⁺ в блоке валидации; `min_pool` = 630 (`r_walk.py:33`);
  `min_w` = 2; `lams`; `std` "none" | "pool" | "ticker" (признаки по обучающему пулу T; «по бумаге» — с откатом на общие значения); `s_op` — оператор S; `own` — свой θ у каждой бумаги, иначе общий; `pen` — маска штрафа.
- `closed_pool(tp, D)` — только пары t⁺ ≤ D по возрастанию t⁺ (`r_loss.py:96-104`); `blocks(tp, P, nb, val)` — [(T_b, V_b)]: V_b — b-й от конца блок из val дат t⁺, T_b — пары раньше него (`r_walk.py:46-48`).
- `decide(G, rule, min_w, lams)` — `r_walk.py:51-59`: w_λ = #{b: G < 0}; допуск w ≥ min_w; нет допущенных — θ = 0; иначе λ* = argmax w, ничья — больший λ; «single»: минимум G, ничья — θ = 0, иначе больший λ.
- `choose` — `r_walk.py:71-82` (G_{λ,b} = mean_V[ell(y, ln F⁰ + g(θ̂_{T_b}))] − mean_V ell(y, ln F⁰), обучение по T_b со своими c, m и стандартизацией); `fit_month` — `r_walk.py:85-97`; `walk(panel, refit, cfg)` — помесячная переоценка в датах `refit`: пул — закрытые пары t⁺ ≤ D."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models_v2.gl3v.common.proc_r_loss import GRID, ell, fit, s_final, stats_of  # noqa: F401  (имена используют тесты)

MIN_W = 2


@dataclass
class Cfg:
    mode: str = "R"
    rule: str = "blocks"
    val: int = 126
    nb: int = 3
    min_pool: int = 630
    min_w: int = MIN_W
    lams: tuple = GRID
    std: str = "pool"
    s_op: bool = False
    own: bool = False
    pen: object = None


class Panel:
    def __init__(self, X, lnf0, y, d, tp, tk=None):
        self.X, self.lnf0, self.y = np.asarray(X, float), np.asarray(lnf0, float), np.asarray(y, float)
        self.d, self.tp = np.asarray(d, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
        n = len(self.y)
        self.tk = np.zeros(n, int) if tk is None else np.asarray(tk)
        if self.X.ndim != 2 or not all(len(a) == n for a in (self.X, self.lnf0, self.d, self.tp, self.tk)):
            raise ValueError("Panel: длины не совпадают")
        if not (np.isfinite(self.X).all() and np.isfinite(self.lnf0).all() and np.isfinite(self.y).all() and (self.y > 0).all()):
            raise ValueError("Panel: X, ln F⁰, y должны быть конечны, y > 0")
        if not (self.tp > self.d).all():
            raise ValueError("Panel: t⁺ должно быть позже d")
        self.x0 = self.y * np.exp(-self.lnf0)


def closed_pool(tp, D) -> np.ndarray:
    p = np.flatnonzero(np.asarray(tp) <= np.datetime64(D, "ns"))
    return p[np.argsort(np.asarray(tp)[p], kind="stable")]


def blocks(tp, P, nb: int = 3, val: int = 126) -> list:
    tpP = np.asarray(tp)[P]
    dates = np.unique(tpP)
    if len(dates) < val * nb + 1:
        raise ValueError("blocks: дат t⁺ меньше val·nb + 1")
    out = []
    for b in range(nb):
        g = dates[len(dates) - val * (nb - b): len(dates) - val * (nb - b - 1)]
        out.append((P[tpP < g[0]], P[(tpP >= g[0]) & (tpP <= g[-1])]))
    return out


def decide(G: dict, rule: str, min_w: int = MIN_W, lams: tuple = GRID) -> tuple:
    """G: λ → [G по блокам]. -> (λ*, w); λ* = 0.0 — θ = 0."""
    if rule == "blocks":
        w = {lam: sum(g < 0 for g in G[lam]) for lam in lams}
        ok = [lam for lam in lams if w[lam] >= min_w]
        return (max(l for l in ok if w[l] == max(w[k] for k in ok)) if ok else 0.0), w
    cand = [(0.0, 0.0)] + [(lam, G[lam][0]) for lam in lams]
    best = min(cand, key=lambda t: (t[1], 0 if t[0] == 0 else 1, -t[0]))
    return best[0], {lam: int(G[lam][0] < 0) for lam in lams}


def _stat(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0)
    const = sd < 1e-12                      # константный столбец (свободный член) не трогаем
    return np.where(const, 0.0, mu), np.where(const, 1.0, sd)


def make_std(X, T, tk, mode: str):
    """Стандартизация по обучающему пулу T. -> функция rows -> X[rows] в единицах T."""
    if mode == "none":
        return lambda rows: X[rows]
    mu0, sd0 = _stat(X, T)
    if mode == "pool":
        return lambda rows: (X[rows] - mu0) / sd0
    per = {u: _stat(X, T[tk[T] == u]) for u in np.unique(tk[T]) if (tk[T] == u).sum() > 1}

    def f(rows):
        mu, sd = np.tile(mu0, (len(rows), 1)), np.tile(sd0, (len(rows), 1))
        for u, (a, s) in per.items():
            k = tk[rows] == u
            mu[k], sd[k] = a, s
        return (X[rows] - mu) / sd
    return f


def g_of(th, XT, XR, s_op: bool) -> np.ndarray:
    return s_final(XT @ th, XR @ th) if s_op else XR @ th


def _fit(pn: Panel, T, cfg: Cfg, lam: float):
    st = make_std(pn.X, T, pn.tk, cfg.std)
    c, m = stats_of(pn.x0, T, cfg.mode)
    XT = st(T)
    return st, XT, fit(XT, pn.lnf0[T], pn.y[T], lam, c, m, cfg.mode, cfg.pen), c, m


def choose(pn: Panel, P, cfg: Cfg) -> tuple:
    bl = blocks(pn.tp, P, cfg.nb, cfg.val)
    bl = bl if cfg.rule == "blocks" else bl[-1:]
    G = {lam: [] for lam in cfg.lams}
    for T, Vb in bl:
        base = float(ell(pn.y[Vb], pn.lnf0[Vb]).mean())
        for lam in cfg.lams:
            st, XT, th, _, _ = _fit(pn, T, cfg, lam)
            g = g_of(th, XT, st(Vb), cfg.s_op)
            G[lam].append(float(ell(pn.y[Vb], pn.lnf0[Vb] + g).mean()) - base)
    lam, w = decide(G, cfg.rule, cfg.min_w, cfg.lams)
    return lam, w, G


def fit_month(pn: Panel, P, days, cfg: Cfg) -> dict:
    """Одна переоценка: пул P (закрытые пары), прогноз поправки на строках days."""
    nan, k = float("nan"), pn.X.shape[1]
    out = dict(active=False, lam=nan, w=(nan,) * len(cfg.lams), G=np.full((len(cfg.lams), cfg.nb), nan), c=nan, m=nan, n_train=len(P),
               theta=np.zeros(k), g=np.zeros(len(days)), g_pool=np.zeros(len(P)))
    if len(P) < cfg.min_pool or len(np.unique(pn.tp[P])) < cfg.val * cfg.nb + 1:
        return out
    lam, w, G = choose(pn, P, cfg)
    out.update(active=True, lam=lam, w=tuple(w[x] for x in cfg.lams))
    for i, x in enumerate(cfg.lams):
        out["G"][i, cfg.nb - len(G[x]):] = G[x]
    out["c"], out["m"] = stats_of(pn.x0, P, cfg.mode)
    if lam > 0.0:
        st, XP, th, _, _ = _fit(pn, P, cfg, lam)
        out.update(theta=th, g=g_of(th, XP, st(days), cfg.s_op), g_pool=g_of(th, XP, XP, cfg.s_op))
    return out


def walk(pn: Panel, refit, cfg: Cfg) -> tuple:
    """Помесячный проход. refit — возрастающие даты переоценки D. -> (g на всех строках, [результат месяца]).
    Строки с d < refit[0] — g = 0 (θ = 0). Пул месяца — закрытые пары t⁺ ≤ D."""
    refit = np.asarray(refit, "datetime64[ns]")
    g, months = np.zeros(len(pn.y)), []
    ends = list(refit[1:]) + [np.datetime64("2262-01-01", "ns")]
    groups = [None] if not cfg.own else list(np.unique(pn.tk))
    for D, E in zip(refit, ends):
        P_all = closed_pool(pn.tp, D)
        days_all = np.flatnonzero((pn.d >= D) & (pn.d < E))
        for u in groups:
            P, days = (P_all, days_all) if u is None else (P_all[pn.tk[P_all] == u], days_all[pn.tk[days_all] == u])
            res = fit_month(pn, P, days, cfg)
            g[days] = res["g"]
            months.append(dict(res, D=D, tk=u))
    return g, months
