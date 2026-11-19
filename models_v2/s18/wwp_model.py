"""W15-WP, обучающая цель с учётом убыточных периодов (карточка `docs/otchety/harj_struct/W15/WP/CARD.md`, разд. 4; Ж-300 п. 10; отличие — `W15/WP/DIFF.md`).
Статус: DEVELOPMENT.
J(θ) = (1 − γ)·mean_T d + γ·max_b G_b + λθ₁², d_t = U_t e^{−h_t} + h_t − U_t = L(Y, W9·e^{h}) − L(Y, W9) (QLIKE уровня до нормировки), h = Xθ, X = [1, z̃], U = RV/W9,
G_b = mean_{T_b} d; γ = 0,5, λ = 0,25 (свободный член не штрафуется). Блоки T_b — по 126 пар от конца T (по возрастанию t⁺), неполный старший остаток — к следующему блоку.
- `blocks(n)` — метки блоков позиций 0…n−1; `parts(th, X, U, lab)` — (G_b, ∇G_b, ∇²G_b, n_b); `objective(th, X, U, gamma, lab, lam)`.
- `fit(X, U, gamma, lab, lam)` — γ = 0: `wq_model.fit_point(X, U, [0, λ])` (тот же вызов, что `wdr_walk.fit` — тождество с W15-DRr); γ > 0: эпиграф, прямо-двойственная
  внутренняя точка (Boyd–Vandenberghe 11.7), затем полировка Ньютоном на системе ККТ активного набора и сертификат; полировка не дала сертификата — точка внутренней точки
  при стационарности ≤ 1e-9 (путь «ip»); иначе SystemExit. Цель выпукла, минимум единственный — стартов нет (№ 197); останов по невязке ККТ, не по ftol (№ 201). -> (θ, info).
- `selftest()` — тождества и мутанты на синтетических пулах (seed `SEED_SELF`, разработка).
Запуск: python3 -W ignore -m models_v2.s18.wwp_model --selftest"""
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import linprog, minimize

from models_v2.s18 import wq_model as QM

GAMMA, LAM_L, BLOCK, SEED_SELF = 0.5, 0.25, 126, 85004
TOL_DUAL, TOL_GAP, TOL_POL, TOL_CERT, TOL_IP, MAXIT = 1e-11, 1e-12, 1e-13, 1e-12, 1e-9, 200
SIG, STEP, ALPHA, BETA = 0.1, 0.99, 0.01, 0.5


def blocks(n: int, size: int = BLOCK) -> np.ndarray:
    K = n // size
    if K < 1:
        raise SystemExit("wwp_model: пар %d < %d — блоков нет" % (n, size))
    lab, rest = np.zeros(n, int), n - K * size
    for k in range(1, K):
        lab[rest + k * size: rest + (k + 1) * size] = k
    return lab


def _starts(lab: np.ndarray) -> np.ndarray:
    if len(lab) == 0 or lab[0] != 0 or np.any(np.diff(lab) < 0) or np.any(np.diff(lab) > 1):
        raise SystemExit("wwp_model: метки блоков не 0…K−1 подряд — отказ")
    return np.searchsorted(lab, np.arange(int(lab[-1]) + 1))


def parts(th: np.ndarray, X: np.ndarray, U: np.ndarray, lab: np.ndarray) -> tuple:
    st = _starts(lab)
    nb = np.diff(np.r_[st, len(lab)])
    h = X @ th
    q = U * np.exp(-h)
    G = np.add.reduceat(q + h - U, st) / nb
    gG = np.add.reduceat(X * (1.0 - q)[:, None], st, axis=0) / nb[:, None]
    HG = np.add.reduceat(X[:, :, None] * X[:, None, :] * q[:, None, None], st, axis=0) / nb[:, None, None]
    return G, gG, HG, nb


def objective(th, X, U, gamma: float, lab, lam: float = LAM_L) -> float:
    G, _, _, nb = parts(np.asarray(th, float), X, U, lab)
    return float((1.0 - gamma) * (nb @ G) / nb.sum() + gamma * G.max() + lam * float(np.sum(np.asarray(th)[1:] ** 2)))


def _lamv(p: int, lam: float) -> np.ndarray:
    return np.r_[0.0, np.full(p - 1, lam)]


def _resid(th, s, y, X, U, gamma, lab, lv, mu):
    G, gG, HG, nb = parts(th, X, U, lab)
    w = nb / nb.sum()
    c = G - s
    rd = np.r_[(1.0 - gamma) * (w @ gG) + 2.0 * lv * th + gG.T @ y, gamma - y.sum()]
    return rd, -y * c - mu, c, gG, HG, w


def _ip(X, U, gamma, lab, lv) -> tuple:
    p = X.shape[1]
    th = np.zeros(p)
    th[0] = np.log(np.mean(U))
    G = parts(th, X, U, lab)[0]
    K = len(G)
    s, y = float(G.max()) + 1.0, np.full(K, gamma / K)
    for it in range(MAXIT):
        G = parts(th, X, U, lab)[0]
        eta = float(-(G - s) @ y)
        mu = SIG * eta / K
        rd, rc, c, gG, HG, w = _resid(th, s, y, X, U, gamma, lab, lv, mu)
        if np.max(np.abs(rd)) <= TOL_DUAL and eta <= TOL_GAP:
            return th, s, y, it
        H = np.zeros((p + 1, p + 1))
        H[:p, :p] = np.tensordot((1.0 - gamma) * w + y, HG, 1) + np.diag(2.0 * lv)
        Dc = np.hstack([gG, -np.ones((K, 1))])
        dz = np.linalg.solve(H - Dc.T @ (Dc * (y / c)[:, None]), -rd - Dc.T @ (rc / c))
        dy = (rc - y * (Dc @ dz)) / c
        neg = dy < 0
        t = STEP * min(1.0, float(np.min(-y[neg] / dy[neg]))) if neg.any() else STEP
        r0 = float(np.linalg.norm(np.r_[rd, rc]))
        while True:
            thn, sn, yn = th + t * dz[:p], s + t * dz[p], y + t * dy
            Gn = parts(thn, X, U, lab)[0]
            if np.all(Gn - sn < 0):
                rdn, rcn = _resid(thn, sn, yn, X, U, gamma, lab, lv, mu)[:2]
                if np.linalg.norm(np.r_[rdn, rcn]) <= (1.0 - ALPHA * t) * r0:
                    break
            t *= BETA
            if t < 1e-14:
                return th, s, y, -it
        th, s, y = thn, sn, yn
    return th, s, y, -MAXIT


def _polish(th, s, y, X, U, gamma, lab, lv):
    p = X.shape[1]
    G = parts(th, X, U, lab)[0]
    A = np.flatnonzero(y >= -(G - s))
    if len(A) == 0:
        A = np.array([int(np.argmax(G))])
    yA, m = y[A].copy(), len(A)
    for _ in range(50):
        G, gG, HG, nb = parts(th, X, U, lab)
        w = nb / nb.sum()
        R = np.r_[(1.0 - gamma) * (w @ gG) + 2.0 * lv * th + gG[A].T @ yA, gamma - yA.sum(), G[A] - s]
        if np.max(np.abs(R)) <= TOL_POL:
            break
        J = np.zeros((p + 1 + m, p + 1 + m))
        J[:p, :p] = np.tensordot((1.0 - gamma) * w, HG, 1) + np.tensordot(yA, HG[A], 1) + np.diag(2.0 * lv)
        J[:p, p + 1:], J[p, p + 1:], J[p + 1:, :p], J[p + 1:, p] = gG[A].T, -1.0, gG[A], -1.0
        try:
            stp = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            return None
        th, s, yA = th + stp[:p], s + stp[p], yA + stp[p + 1:]
    G, gG, _, nb = parts(th, X, U, lab)
    st = np.max(np.abs((1.0 - gamma) * ((nb / nb.sum()) @ gG) + 2.0 * lv * th + gG[A].T @ yA))
    out = np.delete(G, A)
    ok = (np.all(np.isfinite(th)) and st <= TOL_CERT and abs(gamma - yA.sum()) <= TOL_CERT and np.all(yA >= -TOL_CERT)
          and np.max(np.abs(G[A] - s)) <= TOL_CERT and (len(out) == 0 or np.max(out) <= s + TOL_CERT))
    return (th, s, A, yA, float(st)) if ok else None


def _origin(X, U, gamma, lab, lv):
    """θ = 0 (все d_t = 0, все G_b = 0 — излом, где сходятся все блоки): оптимум ⟺ ∃ y ≥ 0, Σ y = γ: (1 − γ)∇F₀(0) + Σ y_b ∇G_b(0) = 0 (штраф в нуле без градиента).
    Допустимость — `linprog` (HiGHS, детерминирован); принимается при невязке ≤ TOL_IP. -> (y, невязка) или None."""
    G, gG, _, nb = parts(np.zeros(X.shape[1]), X, U, lab)
    K, w = len(G), nb / nb.sum()
    r = linprog(np.zeros(K), A_eq=np.vstack([gG.T, np.ones(K)]), b_eq=np.r_[-(1.0 - gamma) * (w @ gG), gamma], bounds=[(0.0, None)] * K, method="highs")
    if r.status != 0:
        return None
    y = np.maximum(r.x, 0.0)
    st = max(float(np.max(np.abs((1.0 - gamma) * (w @ gG) + gG.T @ y))), abs(float(y.sum()) - gamma))
    return (y, st) if st <= TOL_IP else None


def fit(X: np.ndarray, U: np.ndarray, gamma: float = GAMMA, lab=None, lam: float = LAM_L) -> tuple:
    U = np.asarray(U, float)
    lv = _lamv(X.shape[1], lam)
    if gamma == 0.0:
        return QM.fit_point(X, U, lv), dict(path="fit_point", K=0, amax=-1, nact=0, it=0, stat=np.nan)
    lab = blocks(len(U)) if lab is None else np.asarray(lab, int)
    o = _origin(X, U, gamma, lab, lv)
    if o is not None:
        return np.zeros(X.shape[1]), dict(path="origin", K=int(lab[-1]) + 1, amax=-1, nact=int(np.sum(o[0] > 0)), it=0, stat=o[1], maxG=0.0)
    th, s, y, it = _ip(X, U, gamma, lab, lv)
    pol = _polish(th, s, y, X, U, gamma, lab, lv)
    if pol is not None:
        th, s, A, yA, st = pol
        path = "polish"
    else:
        rd = _resid(th, s, y, X, U, gamma, lab, lv, 0.0)[0]
        st = float(np.max(np.abs(rd)))
        if not (np.all(np.isfinite(th)) and st <= TOL_IP):
            raise SystemExit("wwp_model: сертификат ККТ не получен (стационарность %.1e, итераций %d) — отказ" % (st, it))
        A, path = np.flatnonzero(y >= -(parts(th, X, U, lab)[0] - s)), "ip"
    G = parts(th, X, U, lab)[0]
    return th, dict(path=path, K=len(G), amax=int(np.argmax(G)), nact=len(A), it=int(it), stat=float(st), maxG=float(G.max()))


def _world(rng, n: int, beta, sign_of) -> tuple:
    z = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), np.clip((z - z.mean()) / z.std(ddof=1), -4, 4)])
    g = np.array([beta * sign_of(i) for i in range(n)]) * X[:, 1]
    U = np.exp(g - 0.125 + 0.5 * rng.standard_normal(n))
    return X, U


def selftest() -> list:
    rng, bad = np.random.default_rng(SEED_SELF), []
    for n in (630, 700, 755, 2190):
        lab = blocks(n)
        nb = np.bincount(lab)
        ok = nb.sum() == n and (nb[1:] == BLOCK).all() and BLOCK <= nb[0] < 2 * BLOCK and (lab[-BLOCK:] == lab[-1]).all() and lab[-BLOCK - 1] == lab[-1] - 1
        print("selftest: блоки n = %d: K = %d, размеры %s…%s, последний — 126 последних пар: %s" % (n, len(nb), nb[:2].tolist(), nb[-1], ok))
        bad += [] if ok else ["блоки n = %d" % n]
    X, U = _world(rng, 900, 0.10, lambda i: 1)
    th0 = QM.fit_point(X, U, _lamv(2, LAM_L))
    th1, inf1 = fit(X, U, GAMMA, np.zeros(900, int))
    d1 = float(np.max(np.abs(th1 - th0)))
    print("selftest: один блок, γ = 0,5 против fit_point (γ = 0): max |Δθ| = %.1e (допуск 1e-10), путь %s" % (d1, inf1["path"]))
    bad += [] if d1 <= 1e-10 else ["один блок ≠ γ = 0"]
    thg = fit(X, U, 0.0)[0]
    bad += [] if thg.tobytes() == th0.tobytes() else ["γ = 0 ≠ fit_point побитно"]
    print("selftest: fit(γ = 0) = wq_model.fit_point побитно: %s" % (thg.tobytes() == th0.tobytes()))
    ths = fit(X, U, 1e-7)[0]
    print("selftest: непрерывность γ → 0: |θ(γ = 1e-7) − θ(0)| = %.1e (допуск 1e-5)" % float(np.max(np.abs(ths - th0))))
    bad += [] if np.max(np.abs(ths - th0)) <= 1e-5 else ["разрыв при γ → 0"]
    n = 1300      # не кратно 126: старший блок 1300 − 9·126 = 166 пар, «блоки от начала» отличаются
    cases = [("стационарный", lambda i: 1), ("обращённый каждый 3-й блок", lambda i: -1 if (i // BLOCK) % 3 == 2 else 1), ("обращён последний блок", lambda i: -1 if i >= n - BLOCK else 1),
             ("ослаблен последний блок", lambda i: 0.2 if i >= n - BLOCK else 1)]
    paths = {}
    for name, sg in cases:
        X, U = _world(rng, n, 0.15, sg)
        lab = blocks(len(U))
        th, inf = fit(X, U, GAMMA, lab)
        paths[inf["path"]] = paths.get(inf["path"], 0) + 1
        J0 = objective(th, X, U, GAMMA, lab)
        nm = minimize(lambda t: objective(t, X, U, GAMMA, lab), th + np.array([0.05, -0.05]), method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15, maxiter=4000))
        dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        loc = min(objective(th + 1e-5 * v, X, U, GAMMA, lab) for v in dirs) - J0
        thr = QM.fit_point(X, U, _lamv(2, LAM_L))
        m1 = _mut_fit(X, U, lab, "no_ubar")
        m2 = _mut_fit(X, U, blocks_from_start(len(U)), "")
        m3 = _mut_fit(X, U, lab, "soft")
        dm = [float(np.max(np.abs(m - th))) for m in (m1, m2, m3)]
        ok = J0 <= nm.fun + 1e-12 and loc >= -1e-14 and (inf["path"] == "origin" or min(dm) > 1e-6)
        print("selftest [%s]: θ̂₁ WP %.5f, DRr %.5f; K %d, |A| %d, путь %s, итераций %d, стационарность %.1e; J(θ̂) − J(Nelder–Mead) = %.1e; min J по 16 направлениям 1e-5 − J(θ̂) = %.1e; "
              "мутанты (max без Ū_b, блоки от начала, мягкий max η = 20): |Δθ| = %s" % (name, th[1], thr[1], inf["K"], inf["nact"], inf["path"], inf["it"], inf["stat"], J0 - nm.fun, loc,
                                                                                  ", ".join("%.1e" % x for x in dm)))
        bad += [] if ok else ["оптимум или различимость мутантов [%s]" % name]
    print("selftest: пути решателя %s" % paths)
    return bad


def blocks_from_start(n: int, size: int = BLOCK) -> np.ndarray:
    """Только мутант (неверные границы): блоки по 126 от начала, остаток — к последнему блоку."""
    K = n // size
    return np.minimum(np.arange(n) // size, K - 1)


def _mut_fit(X, U, lab, kind: str) -> np.ndarray:
    """Мутанты цели для selftest и тестировщика: no_ubar — max по блокам от mean ℓ = U e^{−h} + h (без −Ū_b); soft — (1/η) ln Σ exp(η G_b), η = 20; '' — верная цель на чужих метках."""
    def J(t):
        h = X @ t
        q = U * np.exp(-h)
        dd = q + h - (0.0 if kind == "no_ubar" else U)
        G = np.array([dd[lab == k].mean() for k in range(int(lab.max()) + 1)])
        mx = (np.log(np.sum(np.exp(20.0 * (G - G.max())))) / 20.0 + G.max()) if kind == "soft" else G.max()
        return (1.0 - GAMMA) * float(np.mean(q + h - U)) + GAMMA * mx + LAM_L * t[1] ** 2
    r = minimize(J, QM.fit_point(X, U, _lamv(2, LAM_L)), method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15, maxiter=4000))
    return r.x


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        b = selftest()
        print("selftest: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    print(__doc__)
    sys.exit(2)
