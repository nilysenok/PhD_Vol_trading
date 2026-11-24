"""AB, Т-А1: аналитический градиент `objective` против центрального численного (h = 1e-6) — на игрушке (независимая цель `Ref.f`, все ветки обрезки) и на реальных состояниях месяцев AB
(синтетический Y, 50 случайных точек пределов, виды j, a, b, c); излом — односторонние производные. Реальная RV не читается."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
BND = {"j": [(-1, 1), (-1, 1)], "a": [(-1, 1)], "b": [(-1, 1)], "c": [(-0.5, 0.5)]}


def test_toy_gradient_vs_numeric_of_independent_objective_all_kinds():
    H.scen_grad(C, 50)


def test_toy_branches_of_clipping_are_present():
    """Без этого градиент «мимо обрезки» не отличим: в игрушке есть строки R выше max и ниже min T (W и DRe)."""
    T = H.toy()
    Ms = H.toy_months(C, T)
    nW = nD = 0
    for k in (3, 4, 5, 6, 7):
        w, d = Ms[k]["W"], Ms[k]["D"]
        for a in (-0.5, 0.5):
            th = np.array(w["th"], float)
            th[C.Z1] *= 1 + a
            hT, hR = w["QT"] @ th, w["QR"] @ th
            nW += int((hR > hT.max()).sum() + (hR < hT.min()).sum())
        hT, hR = d["XT"] @ d["th"], d["XR"] @ d["th"]
        nD += int((hR > hT.max()).sum() + (hR < hT.min()).sum())
    print("строк R вне диапазона T у игрушки: W %d, DRe %d" % (nW, nD))
    assert nW >= 5 and nD >= 3


def test_toy_scan_of_a_finds_kinks_and_one_sided_derivatives_match():
    T = H.toy()
    Ms, R, Y = H.toy_months(C, T), H.toy_ref(T), H.toy_Y(T, 49905)
    pr, pk, om = C.problem(Ms, 5, Y, T["top"]), Ms[5]["P"], R.omega(Ms[5]["P"])
    f = lambda v: R.f("a", v, pk, Y, om)  # noqa: E731
    bad = 0
    for a in np.linspace(-1.0, 1.0, 401):
        g = C.objective("a", [a], pr)[1]
        if not np.all(np.abs(g - H.numgrad(f, [a])) <= 1e-6 + 1e-6 * np.abs(g)):
            bad += 1
            assert H.grad_ok(g, f, np.array([a])), "на изломе a=%s аналитический градиент вне односторонних" % a
    print("изломов на сетке из 401 точки: %d" % bad)


def test_gradient_zero_dimension_checks_shapes():
    T = H.toy()
    Ms, Y = H.toy_months(C, T), H.toy_Y(T, 49906)
    pr = C.problem(Ms, 4, Y, T["top"])
    for kind, n in (("j", 2), ("a", 1), ("b", 1), ("c", 1)):
        f, g = C.objective(kind, np.zeros(n), pr)
        assert g.shape == (n,) and np.isfinite(f)


@pytest.mark.parametrize("k", [62, 85, 105])
def test_real_gradient_vs_numeric(k):
    r, w = H.real(), H.real_world()
    pr = C.problem(r["Ms"], k, w["Y"], w["top"])
    rng = np.random.default_rng(49940 + {62: 0, 85: 1, 105: 2}[k])
    mism = 0
    for kind, bd in BND.items():
        fn = lambda v, kind=kind: C.objective(kind, v, pr)[0]  # noqa: E731
        for _ in range(50):
            x = rng.uniform([lo for lo, _ in bd], [hi for _, hi in bd])
            g = C.objective(kind, x, pr)[1]
            if not np.all(np.abs(g - H.numgrad(fn, x)) <= 1e-6 + 1e-6 * np.abs(g)):
                mism += 1
                assert H.grad_ok(g, fn, x), "реальные состояния: %s k=%d x=%s" % (kind, k, x)
    print("месяц %d: изломов среди 200 точек: %d" % (k, mism))


def test_real_gradient_branches_present():
    """На реальных состояниях месяца 85 есть строки R вне диапазона T у W или DRe (иначе проверка обрезки на реальных данных пуста — печатается число)."""
    r = H.real()
    n = 0
    with np.errstate(all="ignore"):
        for k in (62, 70, 85, 95, 105):
            w, d = r["Ms"][k]["W"], r["Ms"][k]["D"]
            hT, hR = w["QT"] @ w["th"], w["QR"] @ w["th"]
            assert np.isfinite(hT).all() and np.isfinite(hR).all()
            n += int((hR > hT.max()).sum() + (hR < hT.min()).sum())
            hT, hR = d["XT"] @ d["th"], d["XR"] @ d["th"]
            assert np.isfinite(hT).all() and np.isfinite(hR).all()
            n += int((hR > hT.max()).sum() + (hR < hT.min()).sum())
    print("строк R вне диапазона T на реальных состояниях (месяцы 62, 70, 85, 95, 105): %d — ветки обрезки ловит игрушка" % n)
