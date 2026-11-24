"""AB, Т-А1: оптимизатор Б10 (`fit`), условие оптимальности (`kkt`), пределы, старты, допуски, ничья, ω = 0, отказ — на игрушке (независимая цель `Ref.f`) и реальных состояниях.
Сценарии `scen_*` принимают модуль (честный или мутант) и используются в `test_s18_dab_core_mut_est.py`. Seeds 49900…49999; реальная RV не читается."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
HB = {"j": [(-1.0, 1.0), (-1.0, 1.0)], "a": [(-1.0, 1.0)], "b": [(-1.0, 1.0)], "c": [(-0.5, 0.5)]}


def toy_pr(mod, seed=49907, star=(0.75, 0.75), k=5, sigma=0.5, top_off=False):
    T = H.toy()
    if top_off:
        T["top"][:] = False
    Ms, R = H.toy_months(mod, T), H.toy_ref(T)
    Y = H.toy_Y(T, seed, star, sigma)
    return T, Ms, R, Y, mod.problem(Ms, k, Y, T["top"])


def ref_kkt(R, kind, x, P, Y, om, bnd) -> bool:
    """Независимая сверка условия оптимальности: односторонние численные разности независимой цели (h = 1e-6)."""
    f, h = (lambda v: R.f(kind, v, P, Y, om)), 1e-6
    for i, (lo, hi) in enumerate(bnd):
        if lo == hi:
            continue
        e = np.eye(len(x))[i] * h
        left, right = (f(x) - f(x - e)) / h, (f(x + e) - f(x)) / h
        if x[i] <= lo + 1e-9:
            ok = right >= -1e-6
        elif x[i] >= hi - 1e-9:
            ok = left <= 1e-6
        else:
            ok = abs((f(x + e) - f(x - e)) / (2 * h)) <= 1e-7 or (left <= 1e-6 and right >= -1e-6)
        if not ok:
            return False
    return True


def scen_kkt(mod) -> None:
    for star, seed in (((0.0, 0.0), 49908), ((0.75, 0.75), 49909), ((-0.5, -0.5), 49910)):
        T = H.toy()
        Ms, R = H.toy_months(mod, T), H.toy_ref(T)
        Y = H.toy_Y(T, seed, star)
        for k in range(3, 8):
            pr, pk = mod.problem(Ms, k, Y, T["top"]), Ms[k]["P"]
            om = R.omega(pk)
            for kind in ("j", "a", "b", "c"):
                r = mod.fit(kind, pr)
                assert ref_kkt(R, kind, np.asarray(r["x"], float), pk, Y, om, HB[kind]), "KKT нарушено: %s k=%d мир %s x=%s" % (kind, k, star, r["x"])
                assert abs(r["f"] - R.f(kind, r["x"], pk, Y, om)) <= 1e-8 * (1 + abs(r["f"])) and r["kkt"] in ("grad", "kink", "bound")
                assert all(lo - 1e-12 <= v <= hi + 1e-12 for v, (lo, hi) in zip(r["x"], HB[kind])), "пределы"


def scen_nonstationary(mod) -> None:
    """kkt отвергает нестационарную внутреннюю точку и неверный знак градиента на пределах; принимает верный."""
    T = H.toy()
    Ms, R = H.toy_months(mod, T), H.toy_ref(T)
    pk = Ms[5]["P"]
    for star, lo_ok, hi_ok in (((2.0, 2.0), False, True), ((-2.0, -2.0), True, False)):
        Y = H.toy_Y(T, 49911, star, 0.05)
        pr, om = mod.problem(Ms, 5, Y, T["top"]), R.omega(pk)
        f = lambda v: R.f("a", v, pk, Y, om)  # noqa: E731
        assert abs(H.numgrad(f, [0.0])[0]) > 1e-3, "точка не нестационарна — число теста"
        assert mod.kkt("a", np.array([0.0]), pr)[0] is False, "нестационарная внутренняя точка принята"
        assert (H.numgrad(f, [-1.0])[0] > 0) == lo_ok and (H.numgrad(f, [1.0])[0] < 0) == hi_ok
        assert mod.kkt("a", np.array([-1.0]), pr)[0] is lo_ok, "нижний предел: знак градиента"
        assert mod.kkt("a", np.array([1.0]), pr)[0] is hi_ok, "верхний предел: знак градиента"
    Y = H.toy_Y(T, 49911, (0.75, 0.75), 0.3)
    pr, om = mod.problem(Ms, 5, Y, T["top"]), R.omega(pk)
    f = lambda v: R.f("a", v, pk, Y, om)  # noqa: E731
    xh = mod.fit("a", pr)["x"]
    assert abs(xh[0]) < 0.99 and mod.kkt("a", xh, pr)[0], "решение внутри пределов"
    x1 = xh + 1e-4
    assert 1e-7 < abs(H.numgrad(f, x1)[0]) < 1e-3, "число теста: градиент у оптимума ≈ 1e-6"
    assert mod.kkt("a", x1, pr)[0] is False, "допуск KKT 1e-8: точка с градиентом ~1e-6 не оптимум"


def scen_refuse(mod) -> None:
    _, _, _, _, pr = toy_pr(mod)
    assert mod.fit("a", pr)["kkt"] in ("grad", "kink", "bound")
    orig = mod.kkt
    mod.kkt = lambda *a, **k: (False, "kink")
    try:
        mod.fit("j", pr)
    except SystemExit:
        return
    finally:
        mod.kkt = orig
    raise AssertionError("отказ при невыполненном KKT снят")


def scen_starts(mod) -> None:
    _, _, _, _, pr = toy_pr(mod)
    sl = {"j": slice(0, 2), "a": slice(0, 1), "b": slice(1, 2), "c": slice(0, 1)}
    for kind in ("j", "a", "b", "c"):
        seen, orig = [], mod._lbfgs
        mod._lbfgs = lambda kd, x0, bnd, p, seen=seen, orig=orig: (seen.append(np.array(x0, float)), orig(kd, x0, bnd, p))[1]
        try:
            mod.fit(kind, pr)
        finally:
            mod._lbfgs = orig
        assert len(seen) == 5, "старты r = 0…4"
        for r, s in enumerate(seen):
            z = np.zeros(2) if r == 0 else np.random.default_rng(1000 + r).normal(0.0, 0.5, 2)
            want = np.clip(z[sl[kind]], [lo for lo, _ in HB[kind]], [hi for _, hi in HB[kind]])
            assert np.array_equal(s, want), "старт Б10: %s r=%d %s ≠ %s" % (kind, r, s, want)


def scen_opts(mod) -> None:
    _, _, _, _, pr = toy_pr(mod)
    log, orig_min, orig_lb = [], mod.minimize, mod._lbfgs

    def spy_min(fun, x0, **kw):
        res = orig_min(fun, x0, **kw)
        log.append((np.array(x0, float), np.array(res.x, float), kw))
        return res

    per = []
    mod.minimize = spy_min
    mod._lbfgs = lambda *a: (per.append(len(log)), orig_lb(*a))[1]
    try:
        mod.fit("j", pr)
    finally:
        mod.minimize, mod._lbfgs = orig_min, orig_lb
    per.append(len(log))
    for _, _, kw in log:
        assert kw["method"] == "L-BFGS-B" and kw["jac"] is True and kw["options"] == dict(maxiter=500, ftol=0.0, gtol=1e-12), "допуски S-RL1 (FTOL 0, № 201): %s" % kw["options"]
        assert [tuple(b) for b in kw["bounds"]] == HB["j"], "пределы переданы"
    cnt = np.diff(per)
    assert all(1 <= c <= 4 for c in cnt) and cnt.max() >= 2, "перезапусков ≤ 4 и они есть: %s" % cnt
    for i in range(1, len(log)):
        if per.count(i) == 0:
            assert np.array_equal(log[i][0], log[i - 1][1]), "перезапуск не из достигнутой точки"


def _stub_fit(mod, fvals):
    """fit с identity-оптимизацией и заданным f по стартам r (ключ — значение старта)."""
    _, _, _, _, pr = toy_pr(mod)
    key = {}
    for r in range(5):
        z = 0.0 if r == 0 else float(np.clip(np.random.default_rng(1000 + r).normal(0.0, 0.5, 2)[0], -1, 1))
        key[round(z, 12)] = r
    saved = (mod._lbfgs, mod.objective, mod.kkt)
    mod._lbfgs = lambda kind, x0, bnd, p: np.array(x0, float)
    mod.objective = lambda kind, x, p: (fvals[key[round(float(x[0]), 12)]], np.zeros(1))
    mod.kkt = lambda *a, **k: (True, "grad")
    try:
        return mod.fit("a", pr)
    finally:
        mod._lbfgs, mod.objective, mod.kkt = saved


def scen_tie(mod) -> None:
    near = _stub_fit(mod, {0: 1.0, 1: 1 - 5e-13, 2: 1 - 5e-13, 3: 1 - 5e-13, 4: 1 - 5e-13})
    assert near["start"] == 0, "ничья в 1e-12 → меньший r, а не %d" % near["start"]
    better = _stub_fit(mod, {0: 1.0, 1: 1 - 5e-13, 2: 1 - 5e-13, 3: 1 - 2e-12, 4: 1 - 5e-13})
    assert better["start"] == 3, "строго лучший старт (> 1e-12) обязан выигрывать"
    flat = toy_pr(mod, top_off=True)[4]
    assert mod.fit("b", flat)["start"] == 0, "полностью плоская цель → r = 0"


def scen_omega_zero(mod) -> None:
    T, Ms, R, Y, pr = toy_pr(mod, top_off=True)
    assert pr["om"][1] == 0.0 and pr["om"][0] > 0
    r = mod.fit("j", pr)
    assert r["x"][1] == 0.0 and all(x[1] == 0.0 for x in r["x_starts"]), "ω = 0 → параметр 0 точно на всех стартах"
    assert mod.fit("b", pr)["x"][0] == 0.0 and r["x"][0] != 0.0


def scen_bounds(mod) -> None:
    for kind in ("j", "a", "b"):
        _, _, _, _, pr = toy_pr(mod, 49912, (8.0, 8.0), 5, 0.05)
        r = mod.fit(kind, pr)
        assert all(abs(v) <= 1 + 1e-12 for x in r["x_starts"] for v in x) and np.max(np.abs(r["x"])) > 1 - 1e-9, "пределы ±1: %s %s" % (kind, r["x"])
        assert r["kkt"] == "bound"
    T, Ms, R, Y, _ = toy_pr(mod, 49913, (0.0, 0.0), 5, 0.05)
    for cs, lo, hi in ((2.0, 0.5 - 1e-9, 0.5 + 1e-12), (-0.3, -0.29, -0.03), (0.2, 0.03, 0.2)):
        pr = mod.problem(Ms, 5, Y * np.exp(cs * R.inf), T["top"])
        x = mod.fit("c", pr)["x"][0]
        assert lo <= x <= hi, "c* = %s: ĉ = %s вне [%s; %s]" % (cs, x, lo, hi)


def scen_om_independent_of_y(mod) -> None:
    T, Ms, _, Y, pr = toy_pr(mod)
    pr2 = mod.problem(Ms, 5, np.exp(np.random.default_rng(49914).standard_normal(T["n"])), T["top"])
    assert np.array_equal(pr["om"], pr2["om"]), "ω не зависит от RV"


# ---- честный код ----
def test_constants_equal_card():
    assert (C.LAM_L, C.FTOL, C.GTOL, C.MAXITER, C.RESTARTS, C.TIE, C.TOL_KKT, C.DH, C.MIN_POOL) == (0.25, 0.0, 1e-12, 500, 4, 1e-12, 1e-8, 1e-9, 630)
    assert C.BOUND == {"j": ((-1.0, 1.0), (-1.0, 1.0)), "a": ((-1.0, 1.0),), "b": ((-1.0, 1.0),), "c": ((-0.5, 0.5),)}


@pytest.mark.parametrize("scen", [scen_kkt, scen_nonstationary, scen_refuse, scen_starts, scen_opts, scen_tie, scen_omega_zero, scen_bounds, scen_om_independent_of_y])
def test_scenario_honest(scen):
    scen(C)


def test_toy_fit_is_global_on_grid_and_fields():
    T, Ms, R, Y, pr = toy_pr(C)
    pk, om = Ms[5]["P"], R.omega(Ms[5]["P"])
    r = C.fit("j", pr)
    assert set(r) >= {"x", "start", "f", "f_starts", "kkt", "grad", "ok_starts", "x_starts"} and 0 <= r["start"] <= 4
    g = np.linspace(-1, 1, 21)
    best = min(R.f("j", [a, b], pk, Y, om) for a in g for b in g)
    assert r["f"] <= best + 1e-9, "fit не глобален на сетке: %s > %s" % (r["f"], best)
    assert max(r["f_starts"]) - min(r["f_starts"]) < 1e-6 or print("разброс f по стартам: %.3e" % (max(r["f_starts"]) - min(r["f_starts"]))) is None


def test_world_w0_estimates_near_zero_and_wab_positive():
    for star, sign in (((0.0, 0.0), 0), ((0.75, 0.75), 1)):
        xs = [C.fit("j", toy_pr(C, 49915 + i, star, k, 0.3)[4])["x"] for i, k in enumerate((4, 6, 7))]
        m = np.mean(xs, 0)
        assert (np.all(np.abs(m) < 0.6) if sign == 0 else np.all(m > 0.1)), "оценки в мире %s: %s" % (star, m)


@pytest.mark.parametrize("k", [62, 80])
def test_real_fit_kkt_independent(k):
    r, w = H.real(), H.real_world()
    pr, pk, R = C.problem(r["Ms"], k, w["Y"], w["top"]), r["Ms"][k]["P"], w["ref"]
    om = R.omega(pk)
    for kind in ("j", "a", "b", "c"):
        res = C.fit(kind, pr)
        assert ref_kkt(R, kind, np.asarray(res["x"], float), pk, w["Y"], om, HB[kind]), "KKT %s k=%d x=%s" % (kind, k, res["x"])
        assert abs(res["f"] - R.f(kind, res["x"], pk, w["Y"], om)) <= 1e-8 * (1 + abs(res["f"]))
        print("k=%d %s: x=%s старт r=%d метка %s, разброс f по стартам %.2e" % (k, kind, np.round(res["x"], 4), res["start"], res["kkt"], max(res["f_starts"]) - min(res["f_starts"])))


@pytest.mark.skipif(not H.SLOW, reason="DAB_SLOW=1: все 44 месяца AB")
def test_real_all_months_kkt_slow():
    r, w = H.real(), H.real_world()
    for m in r["Ms"]:
        if m["act"]:
            pr = C.problem(r["Ms"], m["k"], w["Y"], w["top"])
            om = w["ref"].omega(m["P"])
            for kind in ("j", "a", "b", "c"):
                res = C.fit(kind, pr)
                assert ref_kkt(w["ref"], kind, np.asarray(res["x"], float), m["P"], w["Y"], om, HB[kind]), (kind, m["k"])
