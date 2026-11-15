"""W1-A (Ж-274, карточка `docs/otchety/harj_struct/W1/A/CARD.md`, разд. «Формула»): робастный score-фильтр масштаба по барам M10 (Beta-t-EGARCH) и его статический аналог.
Статус: DEVELOPMENT / HISTORICAL. Ядро — numba (`cache` не используется); ничего не читает и не пишет.
Обозначения: a_k = r²_k / m_k (r в %, m — профиль слота, Σ m = K дня); θ = (ω, φ, κ, ν, φ_N).
- x_k = a_k·e^{−λ_k}; b_k = x_k/(ν − 2 + x_k); u_k = (ν + 1)·b_k − 1; λ_{k+1} = ω + φ(λ_k − ω) + κ·u_k внутри сессии;
- начало сессии: reset — λ = ω, иначе λ = ω + φ_N(λ_{s−1,K+1} − ω); состояние закрытия L_s = λ_{s,K_s+1} (только фильтр, данные ≤ закрытия s);
- лог-правдоподобие бара (t с единичной дисперсией): lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − ½(λ_k + ln m_k) − ((ν+1)/2)·ln(1 + x_k/(ν−2)).
Публичное API:
- `BOUNDS`, `STARTS_PHI` — границы и три фиксированных старта (φ, κ, ν, φ_N); `WARM` = 250 — первые сессии склада в правдоподобие не входят (фильтр по ним идёт).
- `filt(th, a, lm, start, reset) -> (ll, L)`: ll — сумма по барам сессий ≥ `ll_from` (аргумент `ll_from`), L (S,) — состояние закрытия.
- `fit(a, lm, start, reset, s_end, ll_from=WARM) -> (θ, info)`: ML по сессиям [0, s_end) (правдоподобие — [ll_from, s_end)), L-BFGS-B, три старта, минимум −ll (ничья — первый старт).
- `static_root(a, start, nu) -> L^stat (S,)`: корень Σ_k u_k(λ) = 0 по каждой сессии (бисекция 200 шагов); нет корня (n₊·ν ≤ n₀) — NaN.
Запуск проверок — `python3 -W ignore -m models_v2.s18.wa_chk --all`."""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

WARM = 250
BOUNDS = [(-20.0, 10.0), (0.0, 0.999), (0.0, 1.0), (2.5, 60.0), (0.0, 1.0)]
STARTS_PHI = ((0.97, 0.05, 8.0, 0.9), (0.90, 0.10, 5.0, 0.5), (0.99, 0.02, 12.0, 0.95))


@njit
def _filt(om, ph, ka, nu, phn, a, lm, start, reset, ll_from):
    S = len(start) - 1
    L = np.empty(S)
    c = nu - 2.0
    cst = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(math.pi * c)
    ll, lam = 0.0, om
    for s in range(S):
        if reset[s]:
            lam = om
        else:
            lam = om + phn * (lam - om)
        for k in range(start[s], start[s + 1]):
            x = a[k] * math.exp(-lam)
            if s >= ll_from:
                ll += cst - 0.5 * (lam + lm[k]) - 0.5 * (nu + 1.0) * math.log1p(x / c)
            u = (nu + 1.0) * x / (c + x) - 1.0
            lam = om + ph * (lam - om) + ka * u
        L[s] = lam
    return ll, L


def filt(th, a, lm, start, reset, ll_from: int = 0) -> tuple:
    om, ph, ka, nu, phn = (float(v) for v in th)
    return _filt(om, ph, ka, nu, phn, np.asarray(a, float), np.asarray(lm, float), np.asarray(start, np.int64), np.asarray(reset, np.bool_), int(ll_from))


def _cut(a, lm, start, reset, s_end: int) -> tuple:
    e = int(start[s_end])
    return a[:e], lm[:e], start[: s_end + 1], reset[:s_end]


def fit(a, lm, start, reset, s_end: int, ll_from: int = WARM) -> tuple:
    """θ^Y по сессиям [0, s_end): бары сессий ≥ s_end не читаются."""
    a, lm, st, rs = _cut(np.asarray(a, float), np.asarray(lm, float), np.asarray(start, np.int64), np.asarray(reset, np.bool_), s_end)
    if s_end <= ll_from + 250:
        raise ValueError("fit: мало сессий для правдоподобия (%d)" % s_end)
    nb = float(st[-1] - st[ll_from])
    om0 = float(np.log(np.mean(a[st[ll_from]:])))

    def nll(v):
        ll, _ = _filt(v[0], v[1], v[2], v[3], v[4], a, lm, st, rs, ll_from)
        return -ll / nb if np.isfinite(ll) else 1e10
    runs = [minimize(nll, np.array([om0, *p]), method="L-BFGS-B", bounds=BOUNDS, options=dict(maxiter=500, ftol=1e-13, gtol=1e-9)) for p in STARTS_PHI]
    j = int(np.argmin([r.fun for r in runs]))
    return runs[j].x.copy(), dict(nll=[float(r.fun) for r in runs], best=j, nit=[int(r.nit) for r in runs], ok=[bool(r.success) for r in runs], n_bars=int(nb))


@njit
def _static(a, start, nu):
    S = len(start) - 1
    out = np.empty(S)
    c = nu - 2.0
    for s in range(S):
        lo_a, hi_a, npos, nzero = 1e300, 0.0, 0, 0
        for k in range(start[s], start[s + 1]):
            if a[k] > 0.0:
                npos += 1
                lo_a = min(lo_a, a[k])
                hi_a = max(hi_a, a[k])
            else:
                nzero += 1
        if npos == 0 or npos * nu <= nzero:
            out[s] = np.nan
            continue
        lo, hi = math.log(lo_a) - 40.0, math.log(hi_a) + 40.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            g = 0.0
            for k in range(start[s], start[s + 1]):
                x = a[k] * math.exp(-mid)
                g += (nu + 1.0) * x / (c + x) - 1.0
            if g > 0.0:
                lo = mid
            else:
                hi = mid
        out[s] = 0.5 * (lo + hi)
    return out


def static_root(a, start, nu: float) -> np.ndarray:
    return _static(np.asarray(a, float), np.asarray(start, np.int64), float(nu))
