"""W15-HW, модель частей (`whw_model`): подгонка Ньютоном = независимый оптимизатор, сокращение штрафа на свободном члене, отказы, смесь, нормировка, части выпуска,
побитное совпадение копии с `wsv_model` (G17; только чтение оригинала). Идентификаторы HW-M*; мутанты — копии в tmp. Seeds 85410…. Реальные данные не читаются."""
from __future__ import annotations

import numpy as np
import pytest
import s18_whw_helpers as H
from scipy.optimize import minimize


def data(seed=85410, n=300, zeros=True):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    base = np.exp(rng.normal(0, 0.4, n)) * 3.0
    y = base * np.exp(0.4 * X[:, 1] - 0.2 * X[:, 2]) * rng.gamma(4.0, 0.25, n)
    if zeros:
        y[::17] = 0.0                                           # потеря определена при y = 0
    return X, y, base


def ref_obj(b, X, y, base, lam):
    h = X @ b
    return float(np.mean(y * np.exp(-h) / base + h) + lam * (b[1] ** 2 + b[2] ** 2))


def ref_grad(b, X, y, base, lam):
    h = X @ b
    g = X.T @ (1.0 - y * np.exp(-h) / base) / len(y)
    g[1:] += 2.0 * lam * b[1:]
    return g


def a_fit_known(M):
    X, y, base = data()
    b, info = M.fit(X, y, base)
    assert np.max(np.abs(ref_grad(b, X, y, base, 0.25))) <= 1e-10          # стационарность по независимому градиенту (λ = 0,25 по умолчанию)
    r = minimize(ref_obj, np.zeros(3), args=(X, y, base, 0.25), jac=ref_grad, method="BFGS", options=dict(gtol=1e-12, maxiter=500))
    assert np.allclose(b, r.x, atol=1e-7)                                   # строго выпуклая цель: единственный минимум
    assert info["grad"] <= 1e-11


def a_fit_intercept_free(M):
    """Свободный член не штрафуется: y = c·base, X = [1] ⇒ b₀ = ln c; slopes=False ⇒ b₀ = ln mean(y/base), наклоны 0."""
    X, y, base = data()
    b, _ = M.fit(np.ones((len(y), 1)), 2.5 * base, base)
    assert abs(float(b[0]) - np.log(2.5)) <= 1e-9
    b0, info = M.fit(X, y, base, slopes=False)
    assert float(b0[0]) == float(np.log(np.mean(y / base))) and not b0[1:].any() and info["it"] == 0
    X2 = X.copy()
    X2[:, 1:] = 0.0                                                         # нулевые признаки: наклоны не влияют, b₀ без штрафа
    b2, _ = M.fit(X2, y, base)
    assert abs(float(b2[0]) - np.log(np.mean(y / base))) <= 1e-9


def a_fit_refuses(M):
    X, y, base = data()
    for f in (lambda: M.fit(X, np.where(np.arange(len(y)) == 5, -1.0, y), base),
              lambda: M.fit(X, np.where(np.arange(len(y)) == 5, np.nan, y), base),
              lambda: M.fit(X, y, np.where(np.arange(len(y)) == 5, 0.0, base)),
              lambda: M.fit(X, np.zeros(len(y)), base)):
        assert H.caught(f), "цели не заданы / база ≤ 0 / нулевая цель — не отказано"


def a_combine(M):
    X, _, _ = data()
    b1, b2 = np.array([0.1, 0.5, -0.2]), np.array([-0.3, -0.4, 0.6])
    L, hs = M.combine(X, [(1.0, b1)])
    assert L.tobytes() == (X @ b1).tobytes()                                # одна часть с s = 1 — побитно
    L2, _ = M.combine(X, [(0.3, b1), (0.7, b2)])
    ref = np.log(0.3 * np.exp(X @ b1) + 0.7 * np.exp(X @ b2))
    assert np.allclose(L2, ref, rtol=0, atol=1e-12)


def a_final(M):
    hT, hR = np.array([0.0, 1.0]), np.array([-5.0, 0.5, 9.0])
    lnA, m, nc = M.final(hT, hR)
    mm = np.log(np.mean(np.exp(hT)))
    assert np.allclose(lnA, np.array([0.0, 0.5, 1.0]) - mm, atol=1e-14) and abs(m - mm) <= 1e-14 and nc == 2
    assert abs(float(np.mean(np.exp(hT - m))) - 1.0) <= 1e-14               # mean_T A = 1


def a_split(M):
    W, hR = np.array([1.0, 2.0, 3.0]), [np.array([0.1, 0.2, 0.3]), np.array([-0.1, 0.0, 0.4])]
    LR = np.log(0.3 * np.exp(hR[0]) + 0.7 * np.exp(hR[1]))
    lnA = np.array([0.05, -0.02, 0.1]) + 0 * LR
    F = M.split(W, [0.3, 0.7], hR, lnA, LR)
    assert np.allclose(F[0] + F[1], W * np.exp(lnA), rtol=1e-13)            # Fl + Fs = F
    assert np.allclose(F[0], 0.3 * W * np.exp(hR[0] + lnA - LR), rtol=1e-13)


CHECKS = (a_fit_known, a_fit_intercept_free, a_fit_refuses, a_combine, a_final, a_split)
MUTS = {
    "HW-M1_shtraf_na_svobodnom_chlene": ([("    pen[0] = 0.0\n", "    pen[0] = 2.0 * lam\n")], (a_fit_known, a_fit_intercept_free)),
    "HW-M2_bez_shtrafa": ([("    pen = np.full(len(b), 2.0 * lam)\n", "    pen = np.zeros(len(b))\n")], (a_fit_known,)),
    "HW-M3_znak_poteri": ([("    w = y * np.exp(-h) / base\n", "    w = y * np.exp(h) / base\n")], (a_fit_known, a_fit_intercept_free)),
    "HW-M4_bez_bazy": ([("    w = y * np.exp(-h) / base\n", "    w = y * np.exp(-h)\n")], (a_fit_known, a_fit_intercept_free)),
    "HW-M5_otkaz_cheloveka_snyat": ([("    if not (np.isfinite(y).all() and (y >= 0).all() and np.isfinite(base).all() and (base > 0).all()):", "    if False:")], (a_fit_refuses,)),
    "HW-M6_dopusk_gradienta_1e4": ([("LAM, TOL_G, MAXIT = 0.25, 1e-11, 100", "LAM, TOL_G, MAXIT = 0.25, 1e-4, 100")], (a_fit_known,)),
    "HW-M7_lambda_poloviny": ([("LAM, TOL_G, MAXIT = 0.25, 1e-11, 100", "LAM, TOL_G, MAXIT = 0.5, 1e-11, 100")], (a_fit_known,)),
    "HW-M8_smes_arifmeticheskaya_po_h": ([("np.logaddexp.reduce(np.vstack([np.log(s) + h for (s, _), h in zip(parts, hs)]), axis=0)", "sum(s * h for (s, _), h in zip(parts, hs))")], (a_combine,)),
    "HW-M9_smes_bez_log_s": ([("np.log(s) + h for", "h for")], (a_combine,)),
    "HW-M10_chasti_bez_doli": ([("    return [s * W * np.exp(h + lnA - LR) for s, h in zip(shares, hR)]", "    return [W * np.exp(h + lnA - LR) for s, h in zip(shares, hR)]")], (a_split,)),
    "HW-M11_normirovka_po_R_bez_obrezki": ([("    return SM.final(LT, LR)", "    return LR - SM.lme(LR), SM.lme(LR), 0")], (a_final,)),
    "HW-M12_normirovka_srednim_h": ([("    return SM.final(LT, LR)", "    m = float(np.mean(LT))\n    hc = np.clip(LR, float(LT.min()), float(LT.max()))\n    return hc - m, m, int(np.sum(hc != LR))")], (a_final,)),
    "HW-M13_obrezka_vyklyuchena": ([("    return SM.final(LT, LR)", "    m = SM.lme(LT)\n    return LR - m, m, 0")], (a_final,)),
}


def test_control_copy_is_clean(tmp_path):
    M = H.load_copy(tmp_path, "whw_model", [("LAM, TOL_G", "LAM, TOL_G")], "ctl")
    for c in CHECKS:
        c(M)


def test_real_module_passes():
    for c in CHECKS:
        c(H.HM)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    M = H.load_copy(tmp_path, "whw_model", pairs, "m")
    assert any(H.caught(c, M) for c in checks), mid


def test_mutant_hessian_without_penalty_diag_is_caught(tmp_path):
    """Гессиан без штрафа: Ньютон теряет квадратичную сходимость — больше итераций, чем у честного."""
    M = H.load_copy(tmp_path, "whw_model", [("    H = (X * w[:, None]).T @ X / n + np.diag(pen)", "    H = (X * w[:, None]).T @ X / n")], "h")

    def chk(M):
        X, y, base = data()
        _, i0 = H.HM.fit(X, y, base)
        _, i1 = M.fit(X, y, base)
        assert i1["it"] <= i0["it"], "гессиан без штрафа — больше итераций"
    assert H.caught(chk, M)


def test_copy_equals_wsv_model_bitwise():
    """G17: подгонка HW — побитная копия `wsv_model` (оригинал только читается, не меняется)."""
    from models_v2.s18 import wsv_model as SVM
    for seed, n, zeros in ((85411, 300, True), (85412, 700, False), (85413, 150, True)):
        X, y, base = data(seed, n, zeros)
        for kw in (dict(), dict(slopes=False), dict(lam=0.1)):
            b1, i1 = H.HM.fit(X, y, base, **kw)
            b2, i2 = SVM.fit(X, y, base, **kw)
            assert b1.tobytes() == b2.tobytes() and i1 == i2, (seed, kw)
        parts = [(0.3, np.array([0.1, 0.5, -0.2])), (0.7, np.array([-0.3, -0.4, 0.6]))]
        assert H.HM.combine(X, parts)[0].tobytes() == SVM.combine(X, parts)[0].tobytes()
        L, _ = H.HM.combine(X, parts)
        a1, m1, c1 = H.HM.final(L[:200], L[200:] if len(L) > 200 else L)
        a2, m2, c2 = SVM.final(L[:200], L[200:] if len(L) > 200 else L)
        assert a1.tobytes() == a2.tobytes() and m1 == m2 and c1 == c2


def test_mutant_copy_diverging_from_wsv_model_is_caught(tmp_path):
    """Тест побитности ловит копию, расходящуюся с оригиналом (штраф 0,25 → 0,2501)."""
    M = H.load_copy(tmp_path, "whw_model", [("LAM, TOL_G, MAXIT = 0.25, 1e-11, 100", "LAM, TOL_G, MAXIT = 0.2501, 1e-11, 100")], "g17")
    from models_v2.s18 import wsv_model as SVM
    X, y, base = data(85411)
    assert M.fit(X, y, base)[0].tobytes() != SVM.fit(X, y, base)[0].tobytes()
