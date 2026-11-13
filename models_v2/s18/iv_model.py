"""S-IV, лист IV-MODEL (S_IV_SPEC разд. 2, 3, 5, 11): потери, Ньютон, u > 0, PIT-стандартизация.

Только числа: реальных рядов модуль не читает и ничего не пишет.
Обозначения: y = RV/F0 (> 0 или = 0), X — n x K стандартизованные признаки (без константы),
w = [a, theta_1..theta_K] (связь "inv", F = F0/u, u = 1 + a + X theta)
или [b, beta_1..beta_K] (связь "log", F = F0 exp(b + X beta)).
Потеря: inv  mean[-ln u + y u] + lam |theta|^2;  log  mean[y e^-eta + eta] + lam |beta|^2; w[0] не штрафуется.
"""
from __future__ import annotations

import sys

import numpy as np

U_MIN = 0.25  # выпуск: u < 0.25 -> 0.25 и отметка guard (разд. 3)
GTOL = 1e-11
MAX_IT = 100
ARMIJO = 1e-4
MAX_HALVE = 60
Q_WIN = (0.005, 0.995)


def _pen(k: int, lam: float) -> np.ndarray:
    """Коэффициенты штрафа при w_i^2; a (w[0]) не штрафуется."""
    p = np.full(k + 1, float(lam))
    p[0] = 0.0
    return p


def _feasible(u: np.ndarray) -> bool:
    """Барьер связи inv: u_j > 0 на всех обучающих парах."""
    return bool(np.all(u > 0.0))


def _finite_eta(eta: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(eta)) and np.all(np.abs(eta) < 700.0))


def _u(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 + w[0] + X @ w[1:]


def _admissible(w: np.ndarray, X: np.ndarray, link: str) -> bool:
    if link == "inv":
        return _feasible(_u(w, X))
    return _finite_eta(w[0] + X @ w[1:])


def loss(w, y, X, lam, link: str = "inv") -> float:
    w = np.asarray(w, float)
    pen = float(np.sum(_pen(X.shape[1], lam) * w * w))
    if link == "inv":
        u = _u(w, X)
        if not _feasible(u):
            return float("inf")
        return float(np.mean(-np.log(u) + y * u)) + pen
    if link != "log":
        raise SystemExit(f"iv_model: неизвестная связь {link!r}")
    eta = w[0] + X @ w[1:]
    if not _finite_eta(eta):
        return float("inf")
    return float(np.mean(y * np.exp(-eta) + eta)) + pen


def grad_hess(w, y, X, lam, link: str = "inv"):
    """Аналитические градиент и гессиан потери по всему w (с штрафом)."""
    w = np.asarray(w, float)
    n, k = X.shape
    Z = np.column_stack([np.ones(n), X])
    if link == "inv":
        u = _u(w, X)
        g = Z.T @ (y - 1.0 / u) / n
        H = (Z.T / u**2) @ Z / n
    else:
        e = y * np.exp(-(w[0] + X @ w[1:]))
        g = Z.T @ (1.0 - e) / n
        H = (Z.T * e) @ Z / n
    p = _pen(k, lam)
    return g + 2.0 * p * w, H + 2.0 * np.diag(p)


def _check_inputs(y, X) -> None:
    if y.ndim != 1 or X.ndim != 2 or len(y) != len(X) or len(y) == 0:
        raise SystemExit("iv_model.fit: ожидаются y (n,) и X (n, K), n > 0")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise SystemExit("iv_model.fit: нефинитные y или X (без подстановок)")
    if np.any(y < 0.0) or not np.mean(y) > 0.0:
        raise SystemExit("iv_model.fit: y должен быть >= 0 со средним > 0")


def fit_c(y, k: int, link: str = "inv") -> np.ndarray:
    """IV-C / IV-L при beta = 0 в закрытой форме: 1/(1+a) = mean y, b = ln mean y."""
    y = np.asarray(y, float)
    _check_inputs(y, np.zeros((len(y), k)))
    w = np.zeros(k + 1)
    m = float(np.mean(y))
    w[0] = 1.0 / m - 1.0 if link == "inv" else float(np.log(m))
    return w


def _step(w, d, act, f, gd, y, X, lam, link):
    """Шаг назад: u > 0 (или конечный eta) и условие Армихо; иначе отказ."""
    t = 1.0
    for _ in range(MAX_HALVE):
        wn = w.copy()
        wn[act] += t * d
        if _admissible(wn, X, link):
            fn = loss(wn, y, X, lam, link)
            if not fn > f + ARMIJO * t * gd + 1e-13 * (1.0 + abs(f)):
                return wn, fn
        t *= 0.5
    raise SystemExit("iv_model.fit: поиск шага назад не нашёл допустимого шага")


def fit(y, X, lam, link: str = "inv", free_a: bool = True, trace=None) -> np.ndarray:
    """Демпфированный Ньютон. trace — список для min u на каждом принятом шаге (связь inv)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    _check_inputs(y, X)
    if link not in ("inv", "log"):
        raise SystemExit(f"iv_model: неизвестная связь {link!r}")
    k = X.shape[1]
    if k == 0 and free_a:  # одна константа: закрытая форма, без Ньютона
        return fit_c(y, 0, link)
    w = np.zeros(k + 1)
    if link == "log" and free_a:
        w[0] = float(np.log(np.mean(y)))
    act = np.arange(0 if free_a else 1, k + 1)
    if len(act) == 0:
        return w
    f = loss(w, y, X, lam, link)
    for _ in range(MAX_IT):
        g, H = grad_hess(w, y, X, lam, link)
        ga = g[act]
        if np.max(np.abs(ga)) < GTOL:
            return w
        try:
            d = -np.linalg.solve(H[np.ix_(act, act)], ga)
        except np.linalg.LinAlgError:
            raise SystemExit("iv_model.fit: гессиан вырожден (коллинеарные признаки при lam = 0)")
        w, f = _step(w, d, act, f, float(ga @ d), y, X, lam, link)
        if trace is not None and link == "inv":
            trace.append(float(np.min(_u(w, X))))
    raise SystemExit(f"iv_model.fit: не сошёлся за {MAX_IT} итераций")


def predict_lnf(w, X, link: str = "inv"):
    """(ln F/F0, guard): guard — булев вектор дней с u < 0.25 (inv); u подменяется на 0.25."""
    w = np.asarray(w, float)
    X = np.asarray(X, float)
    if not np.all(np.isfinite(X)):
        raise SystemExit("iv_model.predict_lnf: нефинитный признак (без подстановок)")
    if link == "log":
        return w[0] + X @ w[1:], np.zeros(len(X), bool)
    u = _u(w, X)
    guard = ~(u >= U_MIN)
    u = np.where(guard, U_MIN, u)
    return 0.0 - np.log(u), guard


def prep(Phi, T):
    """f(S): стандартизация (среднее, ddof=1) и винзоризация (0.005/0.995 стандартизованного T) по строкам T
    (индексы в Phi); те же параметры — к строкам S (индексы в Phi: V_b, дни выпуска). По всей выборке — запрещено (IV-M10)."""
    Phi = np.asarray(Phi, float)
    T = np.asarray(T)
    P = Phi[T]
    if len(P) < 2 or not np.all(np.isfinite(P)):
        raise SystemExit("iv_model.prep: обучающее множество пусто или с нефинитными признаками")
    mu, sd = P.mean(axis=0), P.std(axis=0, ddof=1)
    if np.any(~(sd > 0.0)):
        raise SystemExit("iv_model.prep: признак-константа на обучающем множестве")
    lo, hi = np.quantile((P - mu) / sd, Q_WIN, axis=0)

    def f(S):
        Q = Phi[np.asarray(S)]
        if not np.all(np.isfinite(Q)):
            raise SystemExit("iv_model.prep: нефинитный признак выпуска (без подстановок)")
        return np.clip((Q - mu) / sd, lo, hi)

    return f


def main(argv=None) -> int:
    from models_v2.s18 import iv_model_chk as chk

    cmds = {"--check-nest": chk.check_nest, "--check-feas": chk.check_feas, "--check-grad": chk.check_grad}
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 1 or a[0] not in cmds:
        print("usage: python3 -m models_v2.s18.iv_model " + "|".join(cmds))
        return 2
    return cmds[a[0]]()


if __name__ == "__main__":
    raise SystemExit(main())
