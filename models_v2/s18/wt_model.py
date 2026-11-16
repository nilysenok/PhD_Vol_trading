"""W8-T, подгонка внутренней поправки с квадратичной формой ранга 1 (карточка `docs/otchety/harj_struct/W8/T/CARD.md`, разд. 2–4; отличие от W6-Q2 — `W8/T/DIFF.md`).
Статус: DEVELOPMENT / HISTORICAL.
Общая запись: h(x) = a + b'z̃ + w'M̃w, w_j = z̃_j/√s_j, s_j = sd_T(z̃_j²) (ddof 1; sd = 0 → 1; как `wp_walk.design(·, "scale")`), так что w_j² = z̃_j²/s_j — столбцы W6-Q2.
- W6-Q2: M̃ = diag(b₄, b₅, b₆) (замкнутая форма `wq_model.fit_ln`); T: M̃ = c·vv', ‖v‖ = 1 — h = a + b'z̃ + c(v'w)².
- Цель обеих (конвенция распределительной процедуры W6-Q2, гребень МНК ε = ln U): J = ½·mean_T(ε − h)² + λ_L‖b‖² + λ_Q‖M̃‖_F²; a не штрафуется; λ_L = 0,25, λ_Q = 0,5 (`wq_model`).
  При диагональной M̃ ‖M̃‖_F² = Σ b_{Q,j}² — ровно штраф Q2; у T ‖c·vv'‖_F² = c².
- `fit_r1(XT, e, lam)` — профиль по v: при фиксированной v задача по θ = (a, b, c) — гребень МНК с замкнутой формой (`inner`); J*(v) минимизируется L-BFGS-B по u ∈ R³, v = u/‖u‖,
  из 13 фиксированных стартов `STARTS` (все направления {−1, 0, 1}³ с точностью до знака: 3 оси, 6 диагоналей граней, 4 диагонали куба); выбор — минимум J* по T;
  значения J в пределах `TIE` = 1e-12 от минимума — один оптимум (разные старты сходятся к нему с разницей J ~ 1e-17), берётся первый старт списка.
  Остановка старта: проекция градиента на касательную ≤ `TOL_G` = 1e-8 (при недостижении — один перезапуск из достигнутой точки); иначе SystemExit. Знак v канонический (наибольшая по модулю компонента > 0). При c ≈ 0 направление v не интерпретируется.
- `h_r1`, `h_offdiag0` — форма T и форма при фиксированных параметрах с выключенными перекрёстными членами (M̃ → diag(M̃) = c·diag(v_j²); ряд W8-T1d).
- `obj_M(A, W, e, beta, Mt, lam)` — общая цель J для любой M̃ (проверка совпадения целей T и Q2); `fit_diag_lbfgs` — та же цель на диагональном классе тем же оптимизатором из тех же стартов (только проверка: контроль (i) = W6-Q2).
Детерминировано (seeds нет). Не конечно или не сошлось — SystemExit."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import wq_model as QM

LAM_L, LAM_Q = QM.LAM_L, QM.LAM_Q
TOL_G, TIE = 1e-8, 1e-12
OPT = dict(maxiter=1000, ftol=1e-15, gtol=1e-12, maxls=50)
_S = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
STARTS = np.array([np.array(s, float) / np.linalg.norm(s) for s in _S])


def lam_vec(lL: float, lQ: float) -> np.ndarray:
    """[0, λ_L×3, λ_Q] — штраф θ = (a, b₁, b₂, b₃, c)."""
    return np.r_[0.0, np.full(3, lL), lQ]


def wcoords(XT: np.ndarray, XR: np.ndarray) -> tuple:
    """(WT, WR, s): w = z̃/√s, s = sd_T(z̃²) (ddof 1; sd = 0 → 1) — тот же масштаб, что у столбцов z̃²/s W6-Q2 (`wp_walk.design`, quad = scale)."""
    s = (XT[:, 1:] ** 2).std(axis=0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    r = np.sqrt(s)
    return XT[:, 1:] / r, XR[:, 1:] / r, s


def canon(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float) / np.linalg.norm(v)
    return v if v[np.argmax(np.abs(v))] > 0 else -v


def inner(A: np.ndarray, q: np.ndarray, e: np.ndarray, lam: np.ndarray) -> tuple:
    """Гребень МНК при фиксированной v: X = [A, q], θ = (X'X/n + 2Λ)⁻¹ X'e/n (как `wq_model.fit_ln`); -> (θ, J, r)."""
    n = len(e)
    X = np.column_stack([A, q])
    th = np.linalg.solve(X.T @ X / n + np.diag(2.0 * lam), X.T @ e / n)
    r = e - X @ th
    return th, float(0.5 * np.mean(r * r) + lam @ (th * th)), r


def profile(u: np.ndarray, A: np.ndarray, W: np.ndarray, e: np.ndarray, lam: np.ndarray) -> tuple:
    """J*(u/‖u‖) и градиент по u (теорема об огибающей: ∂J*/∂v = −2c·W'(r ⊙ Wv)/n; проекция на касательную, деление на ‖u‖)."""
    nu = float(np.linalg.norm(u))
    v = u / nu
    p = W @ v
    th, J, r = inner(A, p * p, e, lam)
    gv = -2.0 * th[4] * (W.T @ (r * p)) / len(e)
    return J, (gv - v * (v @ gv)) / nu


def tangent_grad(v: np.ndarray, A: np.ndarray, W: np.ndarray, e: np.ndarray, lam: np.ndarray) -> float:
    return float(np.max(np.abs(profile(v, A, W, e, lam)[1])))


def fit_r1(A: np.ndarray, W: np.ndarray, e: np.ndarray, lam: np.ndarray, starts: np.ndarray = STARTS) -> dict:
    """-> dict(theta = (a, b₁..₃, c), v, J, start, Js): минимум J* по стартам; при равенстве — первый старт."""
    e = np.asarray(e, float)
    sols = []
    for i, u0 in enumerate(starts):
        u = u0
        for _ in range(2):      # не дошёл до TOL_G — один перезапуск L-BFGS-B из достигнутой точки
            r = minimize(profile, u, args=(A, W, e, lam), jac=True, method="L-BFGS-B", options=OPT)
            u = canon(r.x)
            g = tangent_grad(u, A, W, e, lam)
            if g <= TOL_G:
                break
        th, J, _ = inner(A, (W @ u) ** 2, e, lam)
        if not (np.all(np.isfinite(th)) and np.isfinite(J)):
            raise SystemExit("wt_model r1: не конечные параметры (старт %d) — отказ" % i)
        if g > TOL_G:
            raise SystemExit("wt_model r1: старт %d не сошёлся (|∇_v| %.1e > %.0e; %s) — отказ" % (i, g, TOL_G, r.message))
        sols.append((J, th, u, g))
    Js = np.array([s[0] for s in sols])
    i = int(np.flatnonzero(Js <= Js.min() + TIE)[0])      # минимум J; равные с точностью округления (≤ TIE) — первый старт списка
    return dict(theta=sols[i][1], v=sols[i][2], J=sols[i][0], start=i, Js=Js, g=max(s[3] for s in sols))


def h_r1(A: np.ndarray, W: np.ndarray, th: np.ndarray, v: np.ndarray) -> np.ndarray:
    p = W @ v
    return A @ th[:4] + th[4] * (p * p)


def h_offdiag0(A: np.ndarray, W: np.ndarray, th: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Те же параметры, M̃ → diag(M̃) = c·diag(v_j²): h = a + b'z̃ + c·Σ_j v_j² w_j² (перекрёстные члены 2c·v_i v_j w_i w_j выключены)."""
    return A @ th[:4] + th[4] * ((W * W) @ (v * v))


def obj_M(A: np.ndarray, W: np.ndarray, e: np.ndarray, beta: np.ndarray, Mt: np.ndarray, lam: np.ndarray) -> float:
    """Общая цель J = ½·mean(e − A·β − w'M̃w)² + λ_L‖β₁:‖² + λ_Q‖M̃‖_F² (lam = [0, λ_L×3, λ_Q])."""
    h = A @ beta + np.einsum("ni,ij,nj->n", W, Mt, W)
    r = e - h
    return float(0.5 * np.mean(r * r) + lam[1:4] @ (beta[1:] ** 2) + lam[4] * np.sum(Mt * Mt))


def fit_diag_lbfgs(A: np.ndarray, W: np.ndarray, e: np.ndarray, lam: np.ndarray, starts: np.ndarray = STARTS) -> np.ndarray:
    """Контроль (i), только проверка: J на диагональном классе (M̃ = diag(d)), L-BFGS-B из тех же 13 стартов (d₀ = v²·0,05, β₀ = (mean e, 0, 0, 0)); минимум J. -> (a, b₁..₃, d₁..₃)."""
    e = np.asarray(e, float)
    X = np.column_stack([A, W * W])
    n = len(e)
    L = np.r_[lam[:4], np.full(3, lam[4])]

    def f(t):
        r = e - X @ t
        return float(0.5 * np.mean(r * r) + L @ (t * t)), -X.T @ r / n + 2.0 * L * t

    best = None
    for u0 in starts:
        t0 = np.r_[np.mean(e), 0.0, 0.0, 0.0, 0.05 * u0 * u0]
        r = minimize(f, t0, jac=True, method="L-BFGS-B", options=OPT)
        if best is None or r.fun < best.fun:
            best = r
    return best.x
