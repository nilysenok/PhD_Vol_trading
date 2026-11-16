"""W8-S, закрепление уровня внутренней поправки за S-RCK (карточка `docs/otchety/harj_struct/W8/S/CARD.md`, разд. 2–4; отличие — `W8/S/DIFF.md`).
Статус: DEVELOPMENT / HISTORICAL.
Ограничение (одно, выбрано до расчёта, `DIFF.md` разд. 1): **средний множитель поправки по пулу T месяца равен 1** — mean_T A = 1, A = e^{ln A}.
- `lme(h)` — ln mean e^h (устойчиво, через максимум).
- `final(hT, hR)` — конечная функция: ln A_R = clip(h_R; min_T h, max_T h) − m_T, m_T = ln mean_T e^{h_T}. Границы обрезки — по самим h_T, поэтому на T обрезка тождественна
  и mean_T e^{ln A_T} = 1 выполняется на конечном прогнозе после обрезки (разд. 2 карточки). -> (ln A_R, m_T, число строк R с обрезкой).
- `prop(hT)` — проверка свойства той же конечной функцией: (mean_T e^{final(hT, hT)} − 1, число обрезанных строк T). Свободный член формы сокращается.
- `obj_c`, `fit_c(X1, U, lam1, starts)` — форма, переобученная под ограничением (ряд W8-S1c): наклоны β (свободного члена нет — он не определён при ограничении)
  argmin mean_T[U·e^{−l} + l] + Σ λ_j β_j², l = X1β − ln mean_T e^{X1β}; те же столбцы и штрафы, что W6-Q1 (λ_L на z̃, λ_Q на z̃²/sd_T, единицы сжатия).
  Цель невыпукла по β: старты фиксированы (наклоны W6-Q1 того же месяца, затем 0), метод `trust-exact` с аналитическими градиентом и гессианом, затем Ньютон до max |∇| ≤ 1e-12
  (`_polish`); итог — минимум цели по T (равенство в пределах 1e-12 — первый старт). Не сошлось (max |∇| > 1e-10) или не конечно — SystemExit."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

TOL_G, TOL_TIE, MAXIT = 1e-10, 1e-12, 50
OPT = dict(gtol=1e-11, maxiter=500)


def lme(h: np.ndarray) -> float:
    h = np.asarray(h, float)
    c = float(h.max())
    return c + float(np.log(np.mean(np.exp(h - c))))


def final(hT: np.ndarray, hR: np.ndarray) -> tuple:
    m = lme(hT)
    hc = np.clip(hR, float(hT.min()), float(hT.max()))
    return hc - m, m, int(np.sum(hc != hR))


def prop(hT: np.ndarray) -> tuple:
    lT, _, nc = final(hT, hT)
    return float(np.mean(np.exp(lT)) - 1.0), nc


def _parts(b, X1, U):
    h = X1 @ b
    m = lme(h)
    w = np.exp(h - m) / len(h)          # веса softmax, Σ w = 1
    c = X1.T @ w
    q = U * np.exp(-(h - m))
    return h, m, w, c, q


def obj_c(b: np.ndarray, X1: np.ndarray, U: np.ndarray, lam1: np.ndarray) -> tuple:
    """-> (цель, градиент, гессиан)."""
    h, m, w, c, q = _parts(b, X1, U)
    n, Xc = len(U), X1 - c
    f = float(np.mean(q) + np.mean(h - m) + lam1 @ (b * b))
    g = Xc.T @ (1.0 - q) / n + 2.0 * lam1 * b
    S = (X1 * w[:, None]).T @ X1 - np.outer(c, c)
    H = (Xc * q[:, None]).T @ Xc / n - float(np.mean(1.0 - q)) * S + np.diag(2.0 * lam1)
    return f, g, H


def _polish(b: np.ndarray, fo) -> tuple:
    """Ньютон до max |∇| ≤ 1e-12 (trust-exact останавливается на точности цели ~1e-16 при |∇| ~1e-8): шаг принят, если цель не выросла или уменьшилась норма градиента."""
    f, g, H = fo(b)
    for _ in range(MAXIT):
        gn = float(np.max(np.abs(g)))
        if gn <= 1e-12:
            break
        st, t = np.linalg.solve(H, g), 1.0
        while t > 1e-12:
            f2, g2, H2 = fo(b - t * st)
            if f2 <= f or np.max(np.abs(g2)) < gn:
                break
            t *= 0.5
        else:
            break
        b, f, g, H = b - t * st, f2, g2, H2
    return b, f, float(np.max(np.abs(g)))


def fit_c(X1: np.ndarray, U: np.ndarray, lam1: np.ndarray, starts) -> tuple:
    """-> (β, сведения: номер выбранного старта, цели по стартам, max |Δβ| между стартами, max |∇|)."""
    U = np.asarray(U, float)
    fo = lambda b: obj_c(b, X1, U, lam1)  # noqa: E731
    sols = []
    for b0 in starts:
        r = minimize(lambda b: fo(b)[0], np.asarray(b0, float), jac=lambda b: fo(b)[1], hess=lambda b: fo(b)[2], method="trust-exact", options=OPT)
        b, f, gn = _polish(r.x, fo)
        if not (np.all(np.isfinite(b)) and np.isfinite(f)) or gn > TOL_G:
            raise SystemExit("ws_model fit_c: старт %d не сошёлся (max |∇| %.1e > %.0e) или не конечен — отказ" % (len(sols), gn, TOL_G))
        sols.append((f, b, gn))
    best = 0
    for i, s in enumerate(sols):
        if s[0] < sols[best][0] - TOL_TIE:
            best = i
    spread = max(float(np.max(np.abs(s[1] - sols[0][1]))) for s in sols)
    return sols[best][1], dict(start=best, f=[s[0] for s in sols], spread=spread, grad=sols[best][2])
