"""W14-IT, ядро (карточка `docs/otchety/harj_struct/IT/CARD.md` разд. 1–4, 8). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, не независимое подтверждение.
Неявный (проксимальный, KL) шаг доверия: p* = argmin_p [L_i(p) + KL(Ber(p)‖Ber(q))/η], L_i(p) — QLIKE смеси F(p) = B^(1−p)·C^p·e^κ по закрытой паре i; затем прежнее подмешивание α.
Единственное отличие от GT (`wgt_core.pass_`) — строка шага `lg[k] -= e*g[j]` заменена на `lg[k] = u*`; всё остальное — копия цикла GT (гейт P6: step="gt" = `wgt_core.pass_` побитно).
Публичное API:
- `ln_f`, `ratio`, `L`, `dL`, `d2L`, `KL`, `dKL`, `d2KL`, `J`, `dJ`, `d2J`, `h_of_u` — формулы разд. 2.1 (векторные; r = Y/F(p) через логарифмы, без деления).
- `prox_step(u_q, lnY, lnB, lnC, kappa, eta) -> (u*, it, u_GT)`: безопасный Ньютон по логиту со скобкой [u_q; u_GT] (разд. 3); `ITSolverError(msg, d, j)` без подстановки.
- `pass_(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, step="it"|"gt"|"dl") -> dict`: колонки GT плюс по парам j: `u_q`, `u_star`, `u_gt`, `p_star`, `pi_next`, `n_it` (−1 — пара не обработана), `q_eq_pi`, `eta_u` (η дня обработки).
  Шаг "it" на `wgt_core.RealRV` — отказ до `allow_real_it()` (свой флаг); "gt" на RealRV — отказ, как в GT."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from models_v2.s11.v4_ntp_state import qlike
from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import wgt_core as K

MAXIT, TOL = 200, 1e-12
ALLOW_REAL_IT = [False]


class ITSolverError(RuntimeError):
    def __init__(self, msg, d=None, j=None):
        super().__init__(msg)
        self.d, self.j = d, j


def allow_real_it() -> None:
    ALLOW_REAL_IT[0] = True


def ln_f(p, lnB, lnC, kappa):
    return (1.0 - p) * lnB + p * lnC + kappa


def ratio(p, lnY, lnB, lnC, kappa):
    with np.errstate(over="ignore"):
        return np.exp(lnY - ln_f(p, lnB, lnC, kappa))


def L(p, lnY, lnB, lnC, kappa):
    r = ratio(p, lnY, lnB, lnC, kappa)
    return r - (lnY - ln_f(p, lnB, lnC, kappa)) - 1.0


def dL(p, lnY, lnB, lnC, kappa):
    return (lnC - lnB) * (1.0 - ratio(p, lnY, lnB, lnC, kappa))


def d2L(p, lnY, lnB, lnC, kappa):
    return (lnC - lnB) ** 2 * ratio(p, lnY, lnB, lnC, kappa)


def KL(p, q):
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def dKL(p, q):
    return logit(p) - logit(q)


def d2KL(p):
    return 1.0 / (p * (1.0 - p))


def J(p, q, eta, lnY, lnB, lnC, kappa):
    return L(p, lnY, lnB, lnC, kappa) + KL(p, q) / eta


def dJ(p, q, eta, lnY, lnB, lnC, kappa):
    return dL(p, lnY, lnB, lnC, kappa) + dKL(p, q) / eta


def d2J(p, q, eta, lnY, lnB, lnC, kappa):
    return d2L(p, lnY, lnB, lnC, kappa) + d2KL(p) / eta


def h_of_u(u, u_q, lnY, lnB, lnC, kappa, eta):
    """h(u) = J'(expit u) в координате u = logit p (условие первого порядка h = 0)."""
    return (lnC - lnB) * (1.0 - ratio(expit(u), lnY, lnB, lnC, kappa)) + (u - u_q) / eta


def prox_step(u_q, lnY, lnB, lnC, kappa, eta) -> tuple:
    c = lnC - lnB
    if not (np.isfinite(eta) and eta > 0) or c == 0.0:
        return float(u_q), 0, float(u_q)
    g_q = c * (1.0 - float(ratio(float(expit(u_q)), lnY, lnB, lnC, kappa)))
    if not np.isfinite(g_q):
        raise ITSolverError("g(q) неконечен: ln Y − ln F(q) > 709 или вход неконечен")
    u_gt = u_q - eta * g_q
    if g_q == 0.0:
        return float(u_q), 0, float(u_gt)
    lo, hi, u = min(u_q, u_gt), max(u_q, u_gt), float(u_q)
    w_prev, s_prev = hi - lo, np.inf
    for it in range(1, MAXIT + 1):
        p = float(expit(u))
        r = float(ratio(p, lnY, lnB, lnC, kappa))
        h = c * (1.0 - r) + (u - u_q) / eta
        if not np.isfinite(h):
            raise ITSolverError("h(u) неконечен на итерации %d" % it)
        sc = TOL * max(1.0, abs(u))
        if it > 1 and (eta * abs(h) <= sc or hi - lo <= sc):    # ↺ остановка не на первой проверке (при |Δu_GT| ≤ 1e-12 иначе u = u_q; CARD разд. 10, «Отступления реализации»)
            return u, it, float(u_gt)
        if h > 0:
            hi = u
        else:
            lo = u
        un = u - h / (c * c * r * p * (1.0 - p) + 1.0 / eta)
        slow = it > 1 and (hi - lo) > 0.5 * w_prev and abs(un - u) > 0.5 * s_prev    # ↺ 4: скобка сжалась меньше чем вдвое и шаг Ньютона не убывает вдвое — бисекция (как rtsafe)
        w_prev, s_prev = hi - lo, abs(un - u)
        u = un if lo <= un <= hi and un != u and not slow else 0.5 * (lo + hi)    # ↺ концы скобки включены (шаг Ньютона, округлившийся до u_GT, принимается; CARD разд. 10, «Отступления реализации»)
    raise ITSolverError("решатель не сошёлся за %d итераций" % MAXIT)


def pass_(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, step: str = "it") -> dict:
    if step not in ("it", "gt", "dl"):
        raise SystemExit("step ∈ {it, gt, dl}")
    if isinstance(Y, K.RealRV) and ((step == "it" and not ALLOW_REAL_IT[0]) or (step == "gt" and not K.ALLOW_REAL_G[0])):
        raise SystemExit("шаг %s на реальной RV отказан: нужен allow_real_it() после w1_reg.require (только wit_run)" % step)
    Y, B, C, kappa, eta, a0, a1 = (np.asarray(a, float) for a in (Y, B, C, kappa, eta, a0, a1))
    s, on, d = np.asarray(s).astype(int), np.asarray(on, bool), np.asarray(d)
    K._need_finite(d, Y=Y, B=B, C=C, kappa=kappa, a0=a0, a1=a1)
    n = len(Y)
    qc, qm = qlike(Y, C), qlike(Y, B)
    lnY, lnB, lnC = np.log(Y), np.log(B), np.log(C)
    avail = np.asarray(E1.closed_date(np.asarray(tp), d))
    order, lg, ptr = np.argsort(avail, kind="stable"), [0.0, 0.0], 0
    pis, pi, Fi, g, step_u, nnew, nbig = np.empty((n, 2)), np.empty(n), np.empty(n), np.full(n, np.nan), np.zeros(n), np.zeros(n, int), np.zeros(n, int)
    pj = {k: np.full(n, np.nan) for k in ("u_q", "u_star", "u_gt", "p_star", "pi_next", "eta_u")}
    n_it, qpi = np.full(n, -1, int), np.zeros(n, bool)
    for i in range(n):
        new = []
        while ptr < n and avail[order[ptr]] <= d[i]:
            new.append(order[ptr])
            ptr += 1
        a = (a0[i], a1[i])
        for j in new:
            if j >= i:
                raise SystemExit("пара j = %d закрыта в день i = %d (t⁺ ≤ d_i при j ≥ i) — отказ" % (j, i))
            k = int(s[j])
            e = eta[i] if np.isfinite(eta[i]) else 0.0
            g[j] = qc[j] - qm[j] if step == "dl" else K.signal_g(Y[j], Fi[j], B[j], C[j])
            uq = lg[k]
            qpi[j] = float(expit(uq)) == float(pi[j])
            if step == "it":
                try:
                    us, nit, ugt = prox_step(uq, lnY[j], lnB[j], lnC[j], kappa[j] if on[j] else 0.0, e)
                except ITSolverError as ex:
                    raise ITSolverError("%s (дата %s, пара j = %d)" % (ex, str(d[i])[:10], j), d[i], j) from ex
                step_u[i] += us - uq
                nbig[i] += abs(us - uq) > 5.0
                lg[k] = us
                n_it[j] = nit
                pj["u_q"][j], pj["u_star"][j], pj["u_gt"][j], pj["p_star"][j], pj["eta_u"][j] = uq, us, ugt, float(expit(us)), e
            else:
                step_u[i] -= e * g[j]
                nbig[i] += abs(e * g[j]) > 5.0
                lg[k] -= e * g[j]
            lg[k] = float(logit((1.0 - a[k]) * expit(lg[k]) + a[k] / 2.0))
            if step == "it":
                pj["pi_next"][j] = float(expit(lg[k]))
        nnew[i] = len(new)
        pis[i] = expit(lg)
        pi[i] = pis[i, s[i]]
        Fi[i] = K.issue(B[i:i + 1], C[i:i + 1], pi[i:i + 1], kappa[i:i + 1], on[i:i + 1])[1][0]
    X, F = K.issue(B, C, pi, kappa, on)
    return dict(pi=pi, pi0=pis[:, 0], pi1=pis[:, 1], X=X, F=F, F_issued=Fi, g=g, step=step_u, n_new=nnew, nbig=nbig, eta=eta, a0=a0, a1=a1, n_it=n_it, q_eq_pi=qpi, **pj)
