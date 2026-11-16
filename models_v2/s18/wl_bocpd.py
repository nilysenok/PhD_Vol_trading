"""W3 команда L (`docs/otchety/harj_struct/W3/L/CARD.md` разд. 3–4): байесовское онлайн-обнаружение разладки (Adams–MacKay) на сессионных рядах x_s = ln X_s, X ∈ {c, p},
и память режима μ̂_s для члена шока C-K. Только прямой фильтр: состояние сессии s — функция x_{≤s} и гиперпараметров, оценённых по сессиям < CUT (2018-01-03).
Модель режима: x ~ N(μ, σ²), априор NIG(μ0_s, κ0, α0, β0) в начале режима; предсказательное — Стьюдента; постоянная интенсивность разладки H; длина режима r ≥ 1 (сессий до s включительно);
начало сегмента и первая покрытая сессия — r = 1 с вероятностью 1; нефинитный x_s — состояние переносится. Отсечка R_MAX: гипотеза r = R_MAX + 1 сливается в r = R_MAX (её статистики сохраняются).
API:
- константы `KAPPA0`, `ALPHA0`, `HGRID`, `R_MAX`, `PRIOR_WIN`, `CUT`, `SHIFT`, `MODES` (post / const / map / shift);
- `prior_means(x) -> μ0` (среднее конечных x по ≤ PRIOR_WIN прошлым сессиям; нет прошлых — x_s);
- `v0_of(x, dates)` = ½·Var(Δx) (ddof 1) по сессиям < CUT; `filt(x, seg, H, v0) -> dict` (P, MU (n × R_MAX), nr, ev, mu_post, mu_map, rmap, k, er, ent);
- `choose_h(x, seg, dates, v0) -> (H, {H: свидетельство})` — максимум Σ ev по сессиям < CUT с ≥ PRIOR_WIN прошлыми конечными, ничья — меньшее H;
- `pbar(f, dates)` — среднее апостериора по сессиям < CUT; `weights(f, mode, dates, pb=None, post=None) -> W (n × R_MAX)`; `level(f, W) -> μ̂`; `gain(f, W) -> k`;
- `shift_rows(P, nr, lag, first, pb)` — веса сессии s − lag без переноса (до первой сессии ряда — P̄);
- `series(x, seg, dates) -> dict` — всё для ряда: H, v0, ev по сетке, f, P̄, μ̂ / k / E[r] по режимам.
Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

KAPPA0, ALPHA0 = 1.0, 3.0
HGRID = (1 / 3, 1 / 5, 1 / 10, 1 / 22, 1 / 63, 1 / 126, 1 / 252)     # расширена вниз 16.11 до регистрации: на {1/22…1/252} максимум на границе (CARD разд. 3)
R_MAX, PRIOR_WIN, SHIFT = 750, 250, 252
CUT = pd.Timestamp("2018-01-03")
MODES = ("post", "const", "map", "shift")


def prior_means(x) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    hist: list = []
    for s, v in enumerate(x):
        out[s] = float(np.mean(hist[-PRIOR_WIN:])) if hist else v
        if np.isfinite(v):
            hist.append(v)
    return out


def v0_of(x, dates) -> float:
    x = np.asarray(x, float)
    pre = x[(pd.DatetimeIndex(dates) < CUT) & np.isfinite(x)]
    return 0.5 * float(np.var(np.diff(pre), ddof=1))


def _t_logpdf(v, mu, kap, alp, bet):
    nu = 2.0 * alp
    s2 = bet * (kap + 1.0) / (alp * kap)
    return gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi * s2) - (nu + 1.0) / 2.0 * np.log1p((v - mu) ** 2 / (nu * s2))


def _upd(v, mu, kap, alp, bet):
    return (kap * mu + v) / (kap + 1.0), kap + 1.0, alp + 0.5, bet + kap * (v - mu) ** 2 / (2.0 * (kap + 1.0))


def filt(x, seg, H: float, v0: float, mu0=None) -> dict:
    x, seg = np.asarray(x, float), np.asarray(seg)
    n = len(x)
    mu0 = prior_means(x) if mu0 is None else np.asarray(mu0, float)
    b0 = (ALPHA0 - 1.0) * v0
    P, MU = np.zeros((n, R_MAX)), np.full((n, R_MAX), np.nan)
    nr, ev = np.zeros(n, int), np.zeros(n)
    lp = mu = kap = alp = bet = None
    lH, l1H = np.log(H), np.log1p(-H)
    for s in range(n):
        v = x[s]
        reset = lp is None or seg[s] != seg[s - 1]
        if not np.isfinite(v):
            if lp is not None and not reset:
                P[s, :len(lp)], MU[s, :len(lp)], nr[s] = np.exp(lp), mu, len(lp)
            elif lp is not None:
                lp = None          # нефинитный x в первой сессии сегмента — сброс при первой конечной
            continue
        p0 = _t_logpdf(v, mu0[s], KAPPA0, ALPHA0, b0)
        m1, k1, a1, be1 = _upd(v, mu0[s], KAPPA0, ALPHA0, b0)
        if reset:
            lp, mu, kap, alp, bet = np.zeros(1), np.array([m1]), np.array([k1]), np.array([a1]), np.array([be1])
            ev[s] = p0
        else:
            grow = lp + l1H + _t_logpdf(v, mu, kap, alp, bet)
            new = np.concatenate([[lH + p0], grow])
            ev[s] = float(logsumexp(new))
            lp = new - ev[s]
            mu, kap, alp, bet = _upd(v, mu, kap, alp, bet)
            mu, kap, alp, bet = (np.concatenate([[m1], mu]), np.concatenate([[k1], kap]), np.concatenate([[a1], alp]), np.concatenate([[be1], bet]))
            if len(lp) > R_MAX:
                lp[R_MAX - 1] = np.logaddexp(lp[R_MAX - 1], lp[R_MAX])
                lp, mu, kap, alp, bet = lp[:R_MAX], mu[:R_MAX], kap[:R_MAX], alp[:R_MAX], bet[:R_MAX]
        m = len(lp)
        P[s, :m], MU[s, :m], nr[s] = np.exp(lp), mu, m
    ok = nr > 0
    rr = np.arange(1, R_MAX + 1, dtype=float)
    Pz = np.where(np.isfinite(MU), P, 0.0)
    imap = np.argmax(P, axis=1)
    out = dict(P=P, MU=MU, nr=nr, ev=ev, rmap=np.where(ok, imap + 1, 0))
    out["mu_post"] = np.where(ok, np.nansum(Pz * np.nan_to_num(MU), axis=1), np.nan)
    out["mu_map"] = np.where(ok, MU[np.arange(n), imap], np.nan)
    out["er"] = np.where(ok, P @ rr, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ent"] = np.where(ok, -np.nansum(np.where(P > 0, P * np.log(P), 0.0), axis=1), np.nan)
    return out


def _evid_rows(x, dates) -> np.ndarray:
    fin = np.isfinite(np.asarray(x, float))
    return (np.cumsum(fin) - fin >= PRIOR_WIN) & fin & (pd.DatetimeIndex(dates) < CUT)


def choose_h(x, seg, dates, v0) -> tuple:
    rows = _evid_rows(x, dates)
    evs = {H: float(filt(x, seg, H, v0)["ev"][rows].sum()) for H in HGRID}
    best = max(evs.values())
    return min(H for H, e in evs.items() if e == best), evs


def pbar(f: dict, dates) -> np.ndarray:
    rows = (pd.DatetimeIndex(dates) < CUT) & (f["nr"] > 0)
    return f["P"][rows].mean(axis=0)


def _norm_rows(W, nr) -> np.ndarray:
    W = W.copy()
    W[np.arange(R_MAX)[None, :] >= nr[:, None]] = 0.0
    s = W.sum(axis=1)
    empty = (s <= 0) & (nr > 0)
    W[empty, nr[empty] - 1] = 1.0          # вся масса за пределами доступных длин — режим длиной n_s
    s = W.sum(axis=1)
    return np.where(s[:, None] > 0, W / np.where(s > 0, s, 1.0)[:, None], 0.0)


def shift_rows(P, nr, lag: int, first: int, pb) -> np.ndarray:
    """Веса сессии s — апостериор сессии s − lag (без переноса конца в начало); s − lag < first — P̄."""
    n = len(nr)
    W = np.tile(np.asarray(pb, float), (n, 1))
    src = np.arange(n) - lag
    ok = src >= first
    W[ok] = P[src[ok]]
    return _norm_rows(W, nr)


def weights(f: dict, mode: str, dates, pb=None, post=None) -> np.ndarray:
    """mode: post — апостериор (или `post` — подмена апостериора для вложения); const — P̄ на всех s; map — вся масса в argmax; shift — апостериор s − SHIFT."""
    pb = pbar(f, dates) if pb is None else pb
    P, nr = (f["P"] if post is None else post), f["nr"]
    if mode == "post":
        return _norm_rows(P, nr)
    if mode == "const":
        return _norm_rows(np.tile(pb, (len(nr), 1)), nr)
    if mode == "map":
        W = np.zeros_like(P)
        W[np.arange(len(nr)), np.argmax(P, axis=1)] = 1.0
        return _norm_rows(W, nr)
    if mode == "shift":
        first = int(np.flatnonzero(nr > 0)[0])
        return shift_rows(P, nr, SHIFT, first, pb)
    raise ValueError(mode)


def level(f: dict, W) -> np.ndarray:
    ok = f["nr"] > 0
    return np.where(ok, np.sum(W * np.nan_to_num(f["MU"]), axis=1), np.nan)


def gain(f: dict, W) -> np.ndarray:
    kap = KAPPA0 + np.arange(1, R_MAX + 1, dtype=float)
    return np.where(f["nr"] > 0, W @ (1.0 / kap), np.nan)


def series(x, seg, dates) -> dict:
    v0 = v0_of(x, dates)
    H, evs = choose_h(x, seg, dates, v0)
    f = filt(x, seg, H, v0)
    pb = pbar(f, dates)
    rr = np.arange(1, R_MAX + 1, dtype=float)
    out = dict(H=H, v0=v0, evs=evs, f=f, pb=pb)
    for m in MODES:
        W = weights(f, m, dates, pb)
        out["mu_" + m], out["k_" + m], out["er_" + m] = level(f, W), gain(f, W), np.where(f["nr"] > 0, W @ rr, np.nan)
    return out
