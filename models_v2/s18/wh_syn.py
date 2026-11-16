"""W2-H: синтетика из той же модели и лёгкое окружение прохода (для проверок `wh_chk`: известный ответ, градиент, PIT прохода R, замер времени). Реальные цели не читаются.
Генератор: S сессий (рабочие дни с 2016-06-01), профиль U-формы, ~1 % слотов без бара; уровень HAR-J ref_s — AR(1) в логарифме; внутри дня q_0 = φ_N^true·Q_{s−1} (перенос — только в генераторе),
y = v·e^q·ε², ε — t_ν с единичной дисперсией; q ← φ_j q + κ_j u(ε²). Пары (d = s, t⁺ = s + 1), RV t⁺ = Σ y; cfg8_d := ref_{t⁺}; π = 1, ln B = 0, β·g = 0 ⇒ F^fr = C.
API: `TRUE` (θ генератора), `sim(th, S, seed, carry=True) -> st` (формат склада `wh_data`); `fake_env(st, first=300) -> E` (атрибуты Env: st, ctx, pos_d, okp, s0, tp; ctx: view, x0, rv, lnf0, x)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import numpy as np
import pandas as pd

from models_v2.s18 import wh_model as WM

S53 = WM.S
TRUE = np.array([np.log(0.95 / WM.PHI_MAX / (1 - 0.95 / WM.PHI_MAX)), 1.0, 0.06, -0.5, 6.0, 0.6, 0.0, 0.0])


def sim(th, S: int = 1100, seed: int = 0, carry: bool = True) -> dict:
    a0, a1, k0, b1, nu, phN = (float(v) for v in th[:6])
    rng = np.random.default_rng(seed)
    tau = np.arange(S53) / 52.0 - 0.5
    phi = WM.PHI_MAX / (1 + np.exp(-(a0 + a1 * tau)))
    kap = k0 * np.exp(b1 * tau)
    p = 1.0 + 3.0 * (2 * tau) ** 2
    pr = rng.random((S, S53)) > 0.01
    K = pr.sum(1)
    m = np.where(pr, K[:, None] * p[None] / (pr * p[None]).sum(1)[:, None], 0.0)
    lr = np.zeros(S)
    for s in range(1, S):
        lr[s] = 0.97 * lr[s - 1] + 0.15 * rng.normal()
    ref = 2.0 * np.exp(lr)
    y, Q = np.zeros((S, S53)), 0.0
    for s in range(S):
        q = phN * Q if carry else 0.0
        e = rng.standard_t(nu, S53) * np.sqrt((nu - 2) / nu)
        for j in range(S53):
            if pr[s, j]:
                v = m[s, j] * ref[s] / K[s]
                y[s, j] = v * np.exp(q) * e[j] ** 2
                x = e[j] ** 2
                q = phi[j] * q + kap[j] * ((nu + 1) * x / (nu - 2 + x) - 1)
            else:
                q = phi[j] * q
        Q = q
    dates = pd.bdate_range("2016-06-01", periods=S)
    perm = np.tile(np.arange(S53), (S, 1))
    for s in range(S):
        P = np.flatnonzero(pr[s])
        perm[s, P] = P[np.random.default_rng([0, dates[s].toordinal()]).permutation(K[s])]
    rv = y.sum(1)
    return dict(dates=dates, y=y, pr=pr, m=m, K=K, rv=rv, seg=np.zeros(S, int), k1=ref, rvp=np.r_[np.nan, rv[:-1]], perm=perm, s_ya=np.zeros(S), n_flat=np.zeros(S, int))


class _V:
    def __init__(self, rv, c8, sel):
        t = lambda a: torch.as_tensor(np.asarray(a, float)[sel], dtype=torch.float64)
        self.rv, self.c8 = t(rv), t(c8)
        n = len(np.asarray(sel))
        self.l_pi, self.l_lnb, self.l_bg = torch.ones(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)


class _Ctx:
    def __init__(self, d, tp, rv, c8):
        self.rv_all, self.c8 = np.asarray(rv, float), np.asarray(c8, float)
        self.rv, self.x0, self.lnf0 = self.rv_all, self.rv_all / self.c8, np.log(self.c8)
        self.x = pd.DataFrame(dict(d=d, t_plus=tp, rv=self.rv_all, C=self.c8))
        self.dp = np.arange(len(d))

    def view(self, sel):
        return _V(self.rv_all, self.c8, np.asarray(sel))


class _Env:
    pass


def fake_env(st: dict, first: int = 300) -> _Env:
    S = len(st["K"])
    i = np.arange(first, S - 1)
    E = _Env()
    E.st, E.pos_d = st, i
    E.ctx = _Ctx(st["dates"][i], st["dates"][i + 1], st["rv"][i + 1], st["k1"][i + 1])
    E.okp = np.isfinite(st["k1"][i])
    E.s0 = int(np.searchsorted(st["dates"], pd.Timestamp("2017-01-03")))
    E.tp = pd.DatetimeIndex(st["dates"][i + 1])
    return E
