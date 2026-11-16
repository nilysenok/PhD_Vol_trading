"""W4-O (Ж-279 пп. 4–6; карточка `docs/otchety/harj_struct/W4/O/CARD.md`): оператор перехода от A к K, потери, штраф и компактная модель веса α.
Статус: DEVELOPMENT / HISTORICAL. RV сюда приходит только аргументом (r = Y/F_A пула); ничего не читает и не пишет.
- `forecast(fa, fk, a)`: F = F_A·exp(α·h), h = ln(F_K/F_A); ветки α = 0 → F_A, α = 1 → F_K (побитно). Оператор — тот же, что у W3-M и V4 B2/C (новое — пара).
- `qlike(y, f)` = y/f − ln(y/f) − 1 (= `metrics.qlike`); `delta(r, h, a)` = αh + r·(e^{−αh} − 1), r = Y/F_A (п. 4: QLIKE(Y, F) − QLIKE(Y, F_A));
  `pen(g)` = g + e^{−g} − 1 (п. 6; = QLIKE(F_A, F) при g = ln F/F_A); `geo_gap(y, fa, fk)` = Y/2·(1/√F_A − 1/√F_K)² (п. 5).
- `obj(w, X, h, r, lam)`: mean[QLIKE(Y, F_A e^{αh})] + lam·mean[D(αh)] + RIDGE·‖w₁:‖², α = expit(Xw); аналитический градиент. Обучение — по величине конечной потери (не по метке «победитель дня»).
- `fit(X, h, r, lam)`: L-BFGS-B, ящик ±BOUND, старты w₀ ∈ STARTS (наклоны 0), минимум; детерминировано. lam = inf ⇒ None (α ≡ 0, возврат к A).
- `alpha(w, X)`; `choose_lam(Z, h, r, tp, d, std)`: λ ∈ LAMS по прошлым блокам — последние NB·LB пар пула (по t⁺) делятся на NB блоков по LB; блок b обучается на парах пула с t⁺ ≤ d первой пары блока
  (стандартизация — по этому обучению), оценка — обычная средняя QLIKE блока; λ* = argmin Σ_b; равенство — больший λ (ближе к A). -> (λ*, scores).
Константы: LAMS = (0; 0,1; 1; 10; inf), RIDGE = 1e-3, BOUND = 20, STARTS = (−3; 0; 3), N_TR = 252, NB = 3, LB = 126, MIN_T = N_TR + NB·LB = 630."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

LAMS = (0.0, 0.1, 1.0, 10.0, np.inf)
RHOS = (1e-4, 1e-3, 1e-2, np.inf)
RIDGE, BOUND, STARTS = 1e-3, 20.0, (-3.0, 0.0, 3.0)
N_TR, NB, LB = 252, 3, 126
MIN_T = N_TR + NB * LB
OPT = dict(maxiter=2000, ftol=1e-13, gtol=1e-10)


def forecast(fa, fk, a) -> np.ndarray:
    fa, fk = np.asarray(fa, float), np.asarray(fk, float)
    a = np.broadcast_to(np.asarray(a, float), fa.shape)
    F = fa * np.exp(a * (np.log(fk) - np.log(fa)))
    return np.where(a == 0.0, fa, np.where(a == 1.0, fk, F))


def qlike(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def delta(r, h, a) -> np.ndarray:
    g = np.asarray(a, float) * np.asarray(h, float)
    return g + np.asarray(r, float) * (np.exp(-g) - 1.0)


def pen(g) -> np.ndarray:
    g = np.asarray(g, float)
    return g + np.exp(-g) - 1.0


def geo_gap(y, fa, fk) -> np.ndarray:
    return 0.5 * np.asarray(y, float) * (1.0 / np.sqrt(fa) - 1.0 / np.sqrt(fk)) ** 2


def alpha(w, X) -> np.ndarray:
    return expit(np.asarray(X, float) @ np.asarray(w, float))


def obj(w, X, h, r, lam, rho=RIDGE):
    """-> (значение, градиент); ℓ = r·e^{−g} + g − ln r − 1 (константа −ln r − 1 входит, чтобы значение = средней QLIKE); rho — гребень наклонов w₁:."""
    a = alpha(w, X)
    g = a * h
    eg = np.exp(-g)
    L = np.mean(r * eg + g - np.log(r) - 1.0)
    dg = (1.0 - r * eg)
    if lam:
        L += lam * np.mean(g + eg - 1.0)
        dg = dg + lam * (1.0 - eg)
    sl = np.asarray(w, float).copy()
    sl[0] = 0.0
    grad = X.T @ (dg * h * a * (1.0 - a)) / len(h) + 2.0 * rho * sl
    return float(L + rho * sl @ sl), grad


def fit(X, h, r, lam, rho=RIDGE):
    """-> w длины X.shape[1] или None (lam = inf). rho = inf ⇒ наклоны 0, подгонка только w₀ (постоянный вес вложен в модель состояния)."""
    if not np.isfinite(lam):
        return None
    X, h, r = np.asarray(X, float), np.asarray(h, float), np.asarray(r, float)
    if not np.isfinite(rho):
        w = np.zeros(X.shape[1])
        w[0] = fit(X[:, :1], h, r, lam, 0.0)[0]
        return w
    best = None
    for s in STARTS:
        w0 = np.zeros(X.shape[1])
        w0[0] = s
        res = minimize(obj, w0, args=(X, h, r, lam, rho), jac=True, method="L-BFGS-B", bounds=[(-BOUND, BOUND)] * X.shape[1], options=OPT)
        if not (np.all(np.isfinite(res.x)) and np.isfinite(res.fun)):
            raise SystemExit("wo_model.fit: не конечные параметры — отказ")
        g = obj(res.x, X, h, r, lam, rho)[1]
        free = (np.abs(res.x) < BOUND - 1e-9)
        if not res.success and np.max(np.abs(g[free]), initial=0.0) > 1e-6:
            raise SystemExit("wo_model.fit: оптимизатор не сошёлся (%s) — отказ" % res.message)
        if best is None or res.fun < best[0]:
            best = (res.fun, res.x)
    return best[1]


def blocks(tp_T, d_T) -> list:
    """[(tr, va)] — позиции внутри пула (по возрастанию t⁺): va — NB последовательных блоков по LB в конце пула; tr — пары с t⁺ ≤ d первой пары блока."""
    n, out = len(tp_T), []
    for b in range(NB):
        s = n - (NB - b) * LB
        va = np.arange(s, s + LB)
        tr = np.flatnonzero(tp_T <= d_T[s])
        if np.intersect1d(tr, va).size:
            raise SystemExit("блок валидации в обучении — отказ")
        out.append((tr, va))
    return out


def grid(state: bool) -> list:
    """Сетка (λ, ρ) в порядке предпочтения при равенстве: больший λ (ближе к A), затем больший ρ (проще). Без состояния — только ρ = inf."""
    rhos = RHOS if state else (np.inf,)
    return sorted(((lam, rho) for lam in LAMS for rho in rhos), key=lambda t: (-t[0], -t[1]))


def choose(Z, h, r, tp, d, std, blk=blocks) -> tuple:
    """Z — сырые входы пула (n, p) или None (постоянный вес); h, r, tp, d — по парам пула в порядке t⁺; std(ZT, ZR) -> (XT, XR).
    -> (λ*, ρ*, {(λ, ρ): Σ_b QLIKE блока}); argmin, при равенстве — первый по `grid` (λ = inf оценивается один раз: α ≡ 0)."""
    sc, folds = {}, []
    for tr, va in blk(tp, d):
        if np.intersect1d(tr, va).size or (len(tr) and tp[tr].max() > d[va[0]]):
            raise SystemExit("choose: блок валидации в обучении или незакрытая пара обучения — отказ")
        XT, XV = (np.ones((len(tr), 1)), np.ones((len(va), 1))) if Z is None else std(Z[tr], Z[va])
        folds.append((tr, va, XT, XV))
    for lam, rho in grid(Z is not None):
        if not np.isfinite(lam) and any(not np.isfinite(k[0]) for k in sc):
            continue
        tot = 0.0
        for tr, va, XT, XV in folds:
            w = fit(XT, h[tr], r[tr], lam, rho)
            a = np.zeros(len(va)) if w is None else alpha(w, XV)
            tot += float(np.mean(qlike(r[va], np.exp(a * h[va]))))     # QLIKE(Y, F) = QLIKE(r, F/F_A)
        sc[(lam, rho)] = tot
    best = min(sc.values())
    lam, rho = next(k for k in grid(Z is not None) if k in sc and sc[k] == best)
    return lam, rho, sc
