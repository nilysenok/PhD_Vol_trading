"""W15-HW, модель частей (карточка `docs/otchety/harj_struct/W15/HW/CARD.md` разд. 2, 6, 11; `DIFF.md` разд. 2–4).
Статус: DEVELOPMENT. Дословная копия функций подгонки `models_v2/s18/wsv_model.py` (sha256 f577275fe187…fd6 на 19.11 18:14): импорт `wsv_*` запрещён сканом
`w1_guard.team_scan` (модуль другой команды той же волны, `w1_guard.py:120`); совпадение побитно — `W15/HW/GATES.md` G17.
- `fit(X, y, base, lam)` — положительная поправка части k: b = argmin mean[y·e^{−Xb}/base + Xb] + lam·Σ_{j≥1} b_j² (потеря y/f + ln f, f = base·e^{Xb}; строго выпукла,
  свободный член не штрафуется). Ньютон с точным гессианом от точки «только свободный член» (b₀ = ln mean(y/base), наклоны 0), шаг делением пополам по цели,
  до max |∇| ≤ `TOL_G`; не сошлось или не конечно — SystemExit. `slopes=False` — только свободный член (нейтральная точка).
- `combine(X, parts)` — L = ln Σ_k s_k e^{X b_k} (logaddexp; одна часть с s = 1 — L = X b побитно).
- `final(LT, LR)` — `ws_model.final` импортом: ln A_R = clip(L_R; min_T L, max_T L) − ln mean_T e^{L_T}.
- `split(W, s, hR, lnA, LR)` — части выпуска F_k = s_k·W·e^{h_k + ln A − L}, Σ_k F_k = W·e^{ln A}."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import ws_model as SM

LAM, TOL_G, MAXIT = 0.25, 1e-11, 100


def obj(b: np.ndarray, X: np.ndarray, y: np.ndarray, base: np.ndarray, lam: float) -> tuple:
    """-> (цель, градиент, гессиан)."""
    h = X @ b
    w = y * np.exp(-h) / base
    n = len(y)
    pen = np.full(len(b), 2.0 * lam)
    pen[0] = 0.0
    f = float(np.mean(w) + np.mean(h) + 0.5 * pen @ (b * b))
    g = X.T @ (1.0 - w) / n + pen * b
    H = (X * w[:, None]).T @ X / n + np.diag(pen)
    return f, g, H


def fit(X: np.ndarray, y: np.ndarray, base: np.ndarray, lam: float = LAM, slopes: bool = True) -> tuple:
    """-> (b, сведения: итерации, max |∇|)."""
    X, y, base = np.asarray(X, float), np.asarray(y, float), np.asarray(base, float)
    if not (np.isfinite(y).all() and (y >= 0).all() and np.isfinite(base).all() and (base > 0).all()):
        raise SystemExit("whw_model.fit: цель не конечна / < 0 или база ≤ 0 — отказ (цели не заданы?)")
    m0 = float(np.mean(y / base))
    if not m0 > 0:
        raise SystemExit("whw_model.fit: mean(y/base) ≤ 0 — свободный член не определён, отказ")
    b = np.zeros(X.shape[1])
    b[0] = np.log(m0)
    if not slopes:
        return b, dict(it=0, grad=0.0)
    f, g, H = obj(b, X, y, base, lam)
    it = 0
    for it in range(1, MAXIT + 1):
        gn = float(np.max(np.abs(g)))
        if gn <= TOL_G:
            break
        st, t = np.linalg.solve(H, g), 1.0
        while t > 1e-12:
            f2, g2, H2 = obj(b - t * st, X, y, base, lam)
            if f2 <= f or np.max(np.abs(g2)) < gn:
                break
            t *= 0.5
        else:
            break
        b, f, g, H = b - t * st, f2, g2, H2
    gn = float(np.max(np.abs(g)))
    if not (np.isfinite(b).all() and np.isfinite(f)) or gn > TOL_G:
        raise SystemExit("whw_model.fit: Ньютон не сошёлся (max |∇| %.1e > %.0e) или не конечен — отказ" % (gn, TOL_G))
    return b, dict(it=it, grad=gn)


def combine(X: np.ndarray, parts: list) -> tuple:
    """parts = [(s_k, b_k)]. -> (L, [h_k])."""
    hs = [X @ np.asarray(b, float) for _, b in parts]
    if len(parts) == 1 and parts[0][0] == 1.0:
        return hs[0], hs
    return np.logaddexp.reduce(np.vstack([np.log(s) + h for (s, _), h in zip(parts, hs)]), axis=0), hs


def final(LT: np.ndarray, LR: np.ndarray) -> tuple:
    return SM.final(LT, LR)


def split(W: np.ndarray, shares: list, hR: list, lnA: np.ndarray, LR: np.ndarray) -> list:
    return [s * W * np.exp(h + lnA - LR) for s, h in zip(shares, hR)]
