"""W15 (Ж-300; `W15_STAT_PLAN.md` разд. 5): добавка к бустингам и одновременная нижняя граница — чистые функции по массивам дневных потерь; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение. Потеря l = RV/F − ln(RV/F) − 1; Q — среднее l.
Определения (разд. 5.1): G_b(j) = 100·(Q_b − Q_j)/Q_b; A_b(j) = G_b(j) − G_b(W9) = 100·(Q_W9 − Q_j)/Q_b; b ∈ {K2, K3}; публикуется min(A_K2, A_K3) и обе составляющие.
Публичное API:
- `LEVEL = 0.90`, `ALPHA_N = 0.10`, `C_LIST = (3, 4, 5)`: уровень и порог не параметры API (перевыбор исключён).
- `thr(ls) -> {3, 4, 5: порог}`: Q_W9 − (c/100)·max(Q_K2, Q_K3); отказ, если |порог − числа разд. 5.1| > 1e-9.
- `adds(ls, j) -> dict`: q_j, G_K2_j, G_K3_j, G_K2_w9, G_K3_w9, A_K2, A_K3, A_min, binding, d_w9_pct.
- `boot_adds(ls, j, idx) -> (B, 2)`: A*_b по ОДНОМУ индексу дат idx для всех четырёх рядов (разд. 5.3 п. 1).
- `lower(ls, j, idx, N) -> dict`: ŝ (ddof 1), ρ, c*, одновременные L_b, L_min; индивидуальные L^ind; c_N = Φ⁻¹(1 − 0,10/(2N)), L^N; статусы c = 3/4/5 (точка / одновременная / с учётом поиска); flag_nest."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

W9, BENCH = "W9-U1n", ("K2", "K3")
LEVEL, ALPHA_N, C_LIST = 0.90, 0.10, (3, 4, 5)
THR_REF = {3: 0.204812411540, 4: 0.202617215622, 5: 0.200422019704}      # OSNOVA.md разд. 2, полная точность
G_W9_REF = {"K2": 3.388410, "K3": 3.699712}                             # разд. 5.1 (6 знаков)
TOL_THR = 1e-9


def _q(ls: dict, k: str) -> float:
    return float(np.mean(np.asarray(ls[k], float)))


def thr(ls: dict) -> dict:
    """Пороги Q_j для c п.п. к ОБОИМ бустингам (связывает больший Q бенчмарка); сверка с OSNOVA."""
    qw, qb = _q(ls, W9), max(_q(ls, b) for b in BENCH)
    out = {c: qw - c / 100.0 * qb for c in C_LIST}
    bad = {c: v for c, v in out.items() if abs(v - THR_REF[c]) > TOL_THR}
    if bad:
        raise ValueError("пороги %s расходятся с разд. 5.1 более чем на %g" % (bad, TOL_THR))
    return out


def adds(ls: dict, j: str) -> dict:
    qw, qj = _q(ls, W9), _q(ls, j)
    qb = {b: _q(ls, b) for b in BENCH}
    g_w9 = {b: 100.0 * (qb[b] - qw) / qb[b] for b in BENCH}
    g_j = {b: 100.0 * (qb[b] - qj) / qb[b] for b in BENCH}
    a = {b: g_j[b] - g_w9[b] for b in BENCH}
    amin = min(a.values())
    return dict(q_j=qj, G_K2_j=g_j["K2"], G_K3_j=g_j["K3"], G_K2_w9=g_w9["K2"], G_K3_w9=g_w9["K3"], A_K2=a["K2"], A_K3=a["K3"], A_min=amin,
                binding=min(BENCH, key=lambda b: (a[b], b)), d_w9_pct=100.0 * (qj / qw - 1.0))


def _means(ls: dict, k: str, idx: np.ndarray) -> np.ndarray:
    return np.asarray(ls[k], float)[idx].mean(axis=1)


def boot_adds(ls: dict, j: str, idx: np.ndarray) -> np.ndarray:
    """(B, 2) — A*_K2, A*_K3: Q*_x = средняя потеря x на повторе; ОДИН idx для W9, j, K2, K3."""
    mw, mj = _means(ls, W9, idx), _means(ls, j, idx)
    return np.column_stack([100.0 * (mw - mj) / _means(ls, b, idx) for b in BENCH])


def lower(ls: dict, j: str, idx: np.ndarray, N: int) -> dict:
    """Разд. 5.3–5.4. Одновременная: c* = 0,90-квантиль max_b T*_b, L_b = Â_b − c*·ŝ_b. С поиском: c_N нормальный, N — из ключа своей регистрации."""
    a = adds(ls, j)
    hat = np.array([a["A_K2"], a["A_K3"]])
    ab = boot_adds(ls, j, idx)
    s = ab.std(axis=0, ddof=1)
    flat = bool(np.any(s == 0.0))
    safe = np.where(s > 0, s, 1.0)
    t = (ab - hat) / safe
    t = np.where(s > 0, t, 0.0)
    cstar = float(np.quantile(t.max(axis=1), LEVEL))
    qind = np.quantile(t, LEVEL, axis=0)
    cn = NormalDist().inv_cdf(1.0 - ALPHA_N / (2.0 * N))
    lsim, lind, lsrc = hat - cstar * s, hat - qind * s, hat - cn * s
    rho = float("nan") if flat else float(np.corrcoef(ab[:, 0], ab[:, 1])[0, 1])
    o = dict(N=int(N), A_K2=hat[0], A_K3=hat[1], A_min=float(hat.min()), binding=a["binding"], s_K2=float(s[0]), s_K3=float(s[1]), rho=rho, c_star=cstar,
             L_K2=float(lsim[0]), L_K3=float(lsim[1]), L_min=float(lsim.min()), Lind_K2=float(lind[0]), Lind_K3=float(lind[1]), c_N=cn,
             LN_K2=float(lsrc[0]), LN_K3=float(lsrc[1]), LN_min=float(lsrc.min()), flag_nest=flat)
    for c in C_LIST:
        o["st_point_%d" % c], o["st_sim_%d" % c], o["st_search_%d" % c] = bool(o["A_min"] >= c), bool(o["L_min"] >= c), bool(o["LN_min"] >= c)
    return o
