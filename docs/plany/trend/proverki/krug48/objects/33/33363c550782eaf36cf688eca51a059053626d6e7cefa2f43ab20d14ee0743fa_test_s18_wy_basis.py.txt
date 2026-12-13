"""W10-Y, базис: `a_*(ym)` берут модуль `ym` (честный `wy_model` или мутантная копия) — натуральный кубический сплайн против независимой формулы (scipy `CubicSpline`, bc natural,
свой код усечённых степеней и пространства сплайнов), линейность вне границ, C², 2 ст. св. без константы, ортогонализация, вырожденные входы. Синтетика, seeds 71720 (случайные входы)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from models_v2.s18 import wy_model as YM
from test_s18_wy_ver import CAUGHT, my_ncs  # noqa: F401

XIS = (np.array([-1.2816, 0.0, 1.2816]), np.array([-0.7, 0.1, 2.3]), np.array([0.0, 1.0, 2.0]), np.array([-3.1, -2.95, 0.4]))


def a_known(ym):
    """Известный ответ вручную: ξ = (0, 1, 2): N(1) = 0,5; N(2) = 3; N(3) = 6; N(x ≤ 0) = 0; справа — (ξ2 − ξ1)(3x − Σξ) = 3x − 3."""
    xi = np.array([0.0, 1.0, 2.0])
    n = ym.ncs(np.array([-5.0, 0.0, 1.0, 2.0, 3.0, 10.0]), xi)
    assert np.allclose(n, [0.0, 0.0, 0.5, 3.0, 6.0, 27.0], atol=1e-12), "N на ξ = (0, 1, 2): %s" % n


def a_span(ym):
    """Любой натуральный кубический сплайн с узлами ξ (интерполянт `CubicSpline` bc natural, линейно вне) лежит в span{1, x, N} (остаток ≤ 1e-10): 2 ст. св. без константы."""
    rng = np.random.default_rng(71720)
    for xi in XIS:
        x = np.r_[np.linspace(xi[0] - 3.0, xi[2] + 3.0, 801), xi]
        for _ in range(3):
            v = rng.standard_normal(3)
            cs = CubicSpline(xi, v, bc_type="natural")
            f = cs(np.clip(x, xi[0], xi[2]))
            f[x < xi[0]] = v[0] + cs(xi[0], 1) * (x[x < xi[0]] - xi[0])
            f[x > xi[2]] = v[2] + cs(xi[2], 1) * (x[x > xi[2]] - xi[2])
            B = np.column_stack([np.ones_like(x), x, ym.ncs(x, xi)])
            res = f - B @ np.linalg.lstsq(B, f, rcond=None)[0]
            assert np.abs(res).max() <= 1e-10, "натуральный сплайн не лежит в span{1, x, N} (остаток %.1e)" % np.abs(res).max()


def a_formula(ym):
    """N = своей формуле усечённых степеней ≤ 1e-12 (отн.); N = 0 слева; линейно справа с наклоном 3(ξ2 − ξ1); вторая производная (разность) на границах 0; C² в узлах."""
    for xi in XIS:
        x = np.r_[np.linspace(xi[0] - 3.0, xi[2] + 3.0, 2001), xi]
        n, r = ym.ncs(x, xi), my_ncs(x, xi)
        assert np.max(np.abs(n - r) / np.maximum(1.0, np.abs(r))) <= 1e-12
        assert np.abs(ym.ncs(x[x <= xi[0]], xi)).max() == 0.0, "слева от ξ1 не ноль"
        xr = np.linspace(xi[2], xi[2] + 4.0, 9)
        assert np.allclose(np.diff(ym.ncs(xr, xi), 1) / np.diff(xr), 3.0 * (xi[1] - xi[0]), atol=1e-9), "справа не линейно с наклоном 3(ξ2 − ξ1)"
        h = 1e-3
        d2 = lambda t: (ym.ncs(np.array([t + h]), xi)[0] - 2 * ym.ncs(np.array([t]), xi)[0] + ym.ncs(np.array([t - h]), xi)[0]) / h ** 2  # noqa: E731
        lip = 6.0 * (1.0 / (xi[2] - xi[0]) + 1.0 / (xi[2] - xi[1]))      # N''' ограничена: вторая производная липшицева
        for k in xi:
            assert abs(d2(k + 5 * h) - d2(k - 5 * h)) <= lip * 10 * h + 1e-4, "вторая производная разрывна в узле %.3f (C² нарушена)" % k
        assert abs(d2(xi[0] + 2 * h)) <= lip * 3 * h + 1e-4 and abs(d2(xi[2] - 2 * h) - d2(xi[2] + 2 * h)) <= lip * 4 * h + 1e-4, "N'' ≠ 0 на границах"
        assert abs(d2(xi[2] + 3 * h)) <= 1e-3 * max(1.0, lip), "справа от ξ3 вторая производная ≠ 0"


def a_orth(ym):
    """N⊥_j: среднее 0, ортогонален z̃_j, sd 1 (ddof 1) на T; R — теми же α, β, s (вторая строка независимо)."""
    rng = np.random.default_rng(71720)
    ZT, ZR = rng.standard_normal((800, 3)), rng.standard_normal((30, 3)) * 1.5
    XT, XR = np.hstack([np.ones((800, 1)), ZT]), np.hstack([np.ones((30, 1)), ZR])
    NT, NR, info = ym.basis(XT, XR)
    for j in range(3):
        c = NT[:, j]
        assert abs(c.mean()) <= 1e-12 and abs(c @ (ZT[:, j] - ZT[:, j].mean())) / 800 <= 1e-12 and abs(c.std(ddof=1) - 1.0) <= 1e-12, "N⊥_%d не ортогонален / не единичной sd" % j
        k = info["xi"][j]
        n_t, n_r = my_ncs(ZT[:, j], k), my_ncs(ZR[:, j], k)
        co = np.linalg.lstsq(np.c_[np.ones(800), ZT[:, j]], n_t, rcond=None)[0]
        s = (n_t - np.c_[np.ones(800), ZT[:, j]] @ co).std(ddof=1)
        assert np.allclose(NR[:, j], (n_r - co[0] - co[1] * ZR[:, j]) / s, atol=1e-10), "R: другие α, β, s"
        assert np.allclose(k, np.quantile(ZT[:, j], [0.1, 0.5, 0.9]), atol=1e-14), "узлы ≠ квантилям 10/50/90 % по T"


def a_degenerate(ym):
    """Константный признак (sd = 0) и совпадение узлов (60 % нулей) → столбец 0 на T и R, deg True, узлы NaN; нормальный признак — не вырожден."""
    rng = np.random.default_rng(71720)
    ZT, ZR = rng.standard_normal((700, 3)), rng.standard_normal((20, 3))
    ZT[:, 1], ZR[:, 1] = 2.5, 2.5
    ZT[:, 2] = rng.permutation(np.r_[np.linspace(-3, -1, 60), np.linspace(0.0, 8e-7, 300), np.linspace(1, 3, 340)])    # квантили 10 и 50 % различаются на 8e-7 < 1e-6 (остаток N не мал)
    XT, XR = np.hstack([np.ones((700, 1)), ZT]), np.hstack([np.ones((20, 1)), ZR])
    NT, NR, info = ym.basis(XT, XR)
    assert info["deg"].tolist() == [False, True, True], "deg = %s" % info["deg"].tolist()
    assert not NT[:, 1:].any() and not NR[:, 1:].any() and np.isfinite(NT).all() and np.isfinite(NR).all(), "вырожденные столбцы не нулевые / не конечные"
    assert np.isnan(info["xi"][1:]).all() and np.isfinite(info["xi"][0]).all()
    assert ym.degenerate(np.array([0.0, 0.0, 1.0])) and ym.degenerate(np.array([0.0, 5e-7, 1.0])) and not ym.degenerate(np.array([0.0, 1e-5, 1.0]))


def a_knots(ym):
    """Узлы = выборочные квантили 0,10; 0,50; 0,90 (np.quantile, linear)."""
    x = np.random.default_rng(71721).standard_normal(500)
    assert np.allclose(ym.knots(x), np.quantile(x, [0.1, 0.5, 0.9]), atol=1e-15)


CHECKS = (a_known, a_span, a_formula, a_orth, a_degenerate, a_knots)


def test_basis_honest():
    for c in CHECKS:
        c(YM)


def test_basis_known_answer_hand():
    a_known(YM)


def test_basis_span_of_natural_splines():
    a_span(YM)
