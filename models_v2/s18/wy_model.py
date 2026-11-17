"""W10-Y, форма поправки: натуральный кубический сплайн по каждому признаку состояния (карточка `docs/otchety/harj_struct/W10/Y/CARD.md`, разд. 2–4; отличие — `W10/Y/DIFF.md`; Ж-289 п. 4).
Статус: DEVELOPMENT / HISTORICAL.
- `knots(x)` — узлы (ξ1, ξ2, ξ3) = квантили 0,10; 0,50; 0,90 (`np.quantile`, linear) — правило Харрелла для 3 узлов; один внутренний узел (медиана), две границы.
- `ncs(x, xi)` — натуральный кубический сплайн (ESL ф. 5.4–5.5, K = 3): N = d1 − d2, d_k = [(x − ξ_k)₊³ − (x − ξ3)₊³]/(ξ3 − ξ_k); 0 при x ≤ ξ1, линейно при x ≥ ξ3, C² в узлах.
  {1, x, N} — все натуральные сплайны с узлами ξ (2 ст. св. без константы).
- `degenerate(xi)` — совпадение узлов: min(ξ2 − ξ1, ξ3 − ξ2) < EPS_KNOT (в т. ч. константный признак: z̃ ≡ 0).
- `basis(XT, XR, KZ=None)` — столбцы N⊥_j = (N_j − α_j − β_j z̃_j)/s_j для T и R: узлы по KZ (z̃ строк для узлов; по умолчанию — T), (α_j, β_j) — МНК N_j на [1, z̃_j] по T, s_j = sd_T остатка (ddof 1);
  вырожденные узлы или s_j < EPS_SD → столбец 0 (T и R). -> (NT, NR, info: xi (3×3, NaN у вырожденных), s (3), deg (3 bool)).
- `design(XT, XR, form, KZ=None)` — матрица формы для T и R одним построителем: ncs — [1, z̃, N⊥]; lin — [1, z̃]; quad — `wp_walk.design(·, "scale")` (матрица U1 / W9-U1n). -> (QT, QR, info | None).
- `lam(form, lam_n)` — вектор штрафа: lin [0, λ_L×3]; quad [0, λ_L×3, λ_Q×3]; ncs [0, λ_L×3, λ_N×3] (`wq_model.lam_vec`), λ_L = 0,25, λ_Q = 0,5.
- `edf(Q, lam)` — эффективное число степеней свободы гребня: tr[(QᵀQ/n + 2Λ)⁻¹ QᵀQ/n] (свободный член — 1).
- `lam_n(QY, QU)` — λ_N, при котором edf(QY, Λ_Y(λ_N)) = edf(QU, Λ_U) (U1 на том же T): `brentq` по ln λ_N на [LAM_LO; LAM_HI]; корня нет — граница и флаг. -> (λ_N, edf_Y, edf_U, flag).
Только X_T: цель (RV) в узлы, масштаб и λ_N не входит. Гребень — `wq_model.fit_ln` (импорт без правки)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from models_v2.s18 import wp_walk as W
from models_v2.s18 import wq_model as QM

QK = (0.10, 0.50, 0.90)
EPS_KNOT, EPS_SD = 1e-6, 1e-8
LAM_LO, LAM_HI, TOL_EDF = 1e-4, 1e4, 1e-10
FORMS = ("ncs", "lin", "quad")


def knots(x: np.ndarray) -> np.ndarray:
    return np.quantile(np.asarray(x, float), QK)


def degenerate(xi: np.ndarray) -> bool:
    return not (xi[1] - xi[0] >= EPS_KNOT and xi[2] - xi[1] >= EPS_KNOT)


def ncs(x: np.ndarray, xi: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    a, b, c = (float(v) for v in xi)
    p = lambda k: np.maximum(x - k, 0.0) ** 3  # noqa: E731
    return (p(a) - p(c)) / (c - a) - (p(b) - p(c)) / (c - b)


def basis(XT: np.ndarray, XR: np.ndarray, KZ: np.ndarray | None = None) -> tuple:
    KZ = XT[:, 1:] if KZ is None else np.atleast_2d(KZ)
    k = XT.shape[1] - 1
    NT, NR = np.zeros((len(XT), k)), np.zeros((len(XR), k))
    xi, s, deg = np.full((k, 3), np.nan), np.full(k, np.nan), np.zeros(k, bool)
    for j in range(k):
        kj = knots(KZ[:, j])
        if degenerate(kj):
            deg[j] = True
            continue
        nT, nR = ncs(XT[:, 1 + j], kj), ncs(XR[:, 1 + j], kj)
        AT, AR = np.column_stack([np.ones(len(XT)), XT[:, 1 + j]]), np.column_stack([np.ones(len(XR)), XR[:, 1 + j]])
        co = np.linalg.lstsq(AT, nT, rcond=None)[0]
        rT = nT - AT @ co
        sj = float(rT.std(ddof=1)) if len(rT) > 1 else 0.0
        if not sj >= EPS_SD:
            deg[j] = True
            continue
        NT[:, j], NR[:, j] = rT / sj, (nR - AR @ co) / sj
        xi[j], s[j] = kj, sj
    return NT, NR, dict(xi=xi, s=s, deg=deg)


def design(XT: np.ndarray, XR: np.ndarray, form: str, KZ: np.ndarray | None = None) -> tuple:
    if form == "lin":
        return XT, XR, None
    if form == "quad":
        QT, QR = W.design(XT, XR, "scale")
        return QT, QR, None
    if form == "ncs":
        NT, NR, info = basis(XT, XR, KZ)
        return np.hstack([XT, NT]), np.hstack([XR, NR]), info
    raise SystemExit("wy_model: форма %r ∉ %s" % (form, FORMS))


def lam(form: str, lam_n: float | None = None) -> np.ndarray:
    if form == "lin":
        return QM.lam_vec(QM.LAM_L, np.inf, 4)
    if form == "quad":
        return QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7)
    if form == "ncs" and lam_n is not None and lam_n > 0:
        return QM.lam_vec(QM.LAM_L, float(lam_n), 7)
    raise SystemExit("wy_model: штраф формы %r при λ_N = %r не определён" % (form, lam_n))


def edf(Q: np.ndarray, lv: np.ndarray) -> float:
    G = Q.T @ Q / len(Q)
    return float(np.trace(np.linalg.solve(G + np.diag(2.0 * np.asarray(lv, float)), G)))


def lam_n(QY: np.ndarray, QU: np.ndarray) -> tuple:
    """-> (λ_N, edf_Y(λ_N), edf_U, flag): flag 0 — корень с |Δ edf| ≤ TOL_EDF; 1 — корня в [LAM_LO; LAM_HI] нет (граница) или точность не достигнута."""
    tgt = edf(QU, lam("quad"))
    f = lambda t: edf(QY, lam("ncs", float(np.exp(t)))) - tgt  # noqa: E731
    lo, hi = np.log(LAM_LO), np.log(LAM_HI)
    flo, fhi = f(lo), f(hi)
    if flo <= 0.0:
        return LAM_LO, flo + tgt, tgt, 1
    if fhi >= 0.0:
        return LAM_HI, fhi + tgt, tgt, 1
    t = brentq(f, lo, hi, xtol=1e-14, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    ln = float(np.exp(t))
    ey = edf(QY, lam("ncs", ln))
    return ln, ey, tgt, int(not abs(ey - tgt) <= TOL_EDF)
