"""AB, Т-А1: PIT (point-in-time) ядра `dab_core`: пул месяца — только t⁺ ≤ D (сторож отказывает при t⁺ > D); порча будущего (Y пар вне пула, F_A, состояния и коэффициенты месяцев после k,
метки строк после D) не меняет состояния месяцев ≤ k, F строк < b0(k), цель, ω и решение месяца k побитно. Мутанты: T по всей выборке (W и DRe), «закрыто + 1» без сторожа. Seeds 49900…49999."""
from __future__ import annotations

import sys

import numpy as np
import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
AB = (0.3, -0.2)


def _src(kind: str):
    if kind == "toy":
        T = H.toy()
        return T["Dw"], T["Dd"], T["cf"], T["top"], H.toy_Y(T, 49930), 5
    r, w = H.real(), H.real_world()
    return r["Dw"], r["Dd"], r["cf"], w["top"], w["Y"], 70


def _months(mod, kind, Dw, Dd, cf):
    if kind == "toy":
        with H.min_pool(mod, 20):
            return mod.months(Dw, Dd, cf)
    return mod.months(Dw, Dd, cf)


def corrupt(Dw, Dd, cf, top, Y, k, seed):
    rng = np.random.default_rng(seed)
    a0, b0 = cf["bounds"][k]
    n = len(Dw["d"])
    Zm, Ze = np.array(Dw["Z"]["main"], float), np.array(Dd["Z"]["er"], float)
    Zm[b0:], Ze[b0:] = 7.0 * rng.standard_normal((n - b0, 3)), 7.0 * rng.standard_normal((n - b0, 1))
    mw, md, F0 = np.array(Dw["masks"]["main"]), np.array(Dd["mask"]), np.array(Dw["F0"], float)
    mw[b0:], md[b0:], F0[b0:] = rng.random(n - b0) < 0.3, rng.random(n - b0) < 0.3, np.exp(rng.standard_normal(n - b0))
    Dw2, Dd2 = dict(Dw, Z={"main": Zm}, masks={"main": mw}, F0=F0), dict(Dd, Z={"er": Ze}, mask=md)
    cf2 = dict(cf, w=[w if m <= k or w is None else rng.standard_normal(7) for m, w in enumerate(cf["w"])],
               d=[d if m <= k or d is None else rng.standard_normal(2) for m, d in enumerate(cf["d"])])
    top2, Y2 = np.array(top, bool), np.array(Y, float)
    top2[a0:], Y2[a0:] = rng.random(n - a0) < 0.5, np.exp(rng.standard_normal(n - a0))
    return Dw2, Dd2, cf2, top2, Y2


def scen_pit(mod, kind: str = "toy") -> None:
    Dw, Dd, cf, top, Y, k = _src(kind)
    Ms = _months(mod, kind, Dw, Dd, cf)
    a0, b0 = cf["bounds"][k]
    Dw2, Dd2, cf2, top2, Y2 = corrupt(Dw, Dd, cf, top, Y, k, 49931)
    Ms2 = _months(mod, kind, Dw2, Dd2, cf2)
    for m in range(k + 1):
        for key in ("P", "act", "n_inf"):
            assert np.array_equal(Ms[m][key], Ms2[m][key]), "месяц %d: %s зависит от будущего" % (m, key)
        for part, names in (("W", ("okR", "QT", "QR", "th", "gT", "gR")), ("D", ("okR", "XT", "XR", "th", "kT", "kR"))):
            if Ms[m][part] is not None:
                for nm in names:
                    assert Ms[m][part][nm].tobytes() == Ms2[m][part][nm].tobytes(), "месяц %d: %s.%s зависит от будущего" % (m, part, nm)
    ab = {m: AB for m in range(k + 1) if Ms[m]["act"]}
    P1, P2 = mod.path(Ms, top, ab), mod.path(Ms2, top, ab)
    for key in ("W", "DRe", "F"):
        assert P1[key][:b0].tobytes() == P2[key][:b0].tobytes(), "F строк до конца месяца %d зависит от будущего (%s)" % (k, key)
    p1, p2 = mod.problem(Ms, k, Y, top), mod.problem(Ms2, k, Y2, top2)
    assert np.array_equal(p1["om"], p2["om"]) and p1["lnrv"].tobytes() == p2["lnrv"].tobytes()
    for kd in ("j", "a", "b", "c"):
        r1, r2 = mod.fit(kd, p1), mod.fit(kd, p2)
        assert r1["x"].tobytes() == r2["x"].tobytes() and r1["f"] == r2["f"] and r1["start"] == r2["start"], "решение %s зависит от будущего" % kd
    rs = a0 + 3                                  # состояние одного более позднего дня того же месяца: нормировка (T) его не видит, меняется только F этой строки
    Zm, Ze = np.array(Dw["Z"]["main"], float), np.array(Dd["Z"]["er"], float)
    Zm[rs], Ze[rs] = Zm[rs] + 5.0, Ze[rs] + 5.0
    Ms3 = _months(mod, kind, dict(Dw, Z={"main": Zm}), dict(Dd, Z={"er": Ze}), cf)
    for fn, arg in ((mod.ln_w, 0.4), (mod.ln_m, -0.3)):
        v1, v3, own = fn(Ms[k], arg)[0], fn(Ms3[k], arg)[0], np.arange(b0 - a0) == rs - a0
        assert v1[~own].tobytes() == v3[~own].tobytes(), "нормировка месяца %d видит состояния его собственных будущих дней" % k
        assert v1[own].tobytes() != v3[own].tobytes(), "число теста: строка с изменённым состоянием обязана измениться"
    assert mod.fit("j", mod.problem(Ms3, k, Y, top))["x"].tobytes() == mod.fit("j", p1)["x"].tobytes()


def scen_guard(mod) -> None:
    """Пул «закрыто + 1» (пара с t⁺ > D) — отказ SystemExit; пул без неё проходит."""
    T = H.toy()
    Ms, Y = H.toy_months(mod, T), H.toy_Y(T, 49932)
    mod.problem(Ms, 5, Y, T["top"])
    a0 = Ms[5]["a0"]
    assert T["Dw"]["tp"][a0] > T["Dw"]["d"][a0], "число теста: пара a0 закрывается позже D"
    bad = dict(Ms[5], P=np.append(Ms[5]["P"], a0))
    bad_y = np.array(Y)
    bad_y[Ms[5]["P"][3]] = np.nan
    for args, what in (((Ms[:5] + [bad] + Ms[6:], 5, Y, T["top"]), "пара с t⁺ > D в пуле"), ((Ms, 5, bad_y, T["top"]), "NaN в цели пула")):
        try:
            mod.problem(*args)
        except SystemExit:
            continue
        raise AssertionError("сторож не отказал: %s" % what)


def scen_pool_exact(mod) -> None:
    T = H.toy()
    Ms, R = H.toy_months(mod, T), H.toy_ref(T)
    for k in range(8):
        assert np.array_equal(Ms[k]["P"], R.pool(k)) and (T["Dw"]["tp"][Ms[k]["P"]] <= T["Dw"]["d"][Ms[k]["a0"]]).all(), "пул t⁺ ≤ D, месяц %d" % k


@pytest.mark.parametrize("scen", [scen_guard, scen_pool_exact])
def test_honest_guard_and_pool(scen):
    scen(C)


@pytest.mark.parametrize("kind", ["toy", "real"])
def test_honest_future_corruption_changes_nothing(kind):
    scen_pit(C, kind)


def test_real_pool_is_closed_by_tplus_not_d():
    r = H.real()
    for k in (62, 63, 100):
        mo = r["Ms"][k]
        assert (r["Dw"]["tp"][mo["P"]] <= r["Dw"]["d"][mo["a0"]]).all() and len(mo["P"]) == int((r["Dw"]["tp"] <= r["Dw"]["d"][mo["a0"]]).sum())


T_W, T_D = "okR, T = ~mw[R], P[~mw[P]]", "okD, TD = ~md[R], P[~md[P]]"
POOL1, GUARD = 'RL.pool_of("CK", None, Dw["x"], a)', 'if len(P) and c["tp"][P].max() > c["d"][mo["a0"]]:'
MUT = {
    "T_all_rows_w": ([(T_W, "okR, T = ~mw[R], np.flatnonzero(~mw)")], scen_pit),
    "T_all_rows_d": ([(T_D, "okD, TD = ~md[R], np.flatnonzero(~md)")], scen_pit),
    "T_includes_rows_of_own_month_w": ([(T_W, "okR, T = ~mw[R], np.union1d(P[~mw[P]], R[~mw[R]])")], scen_pit),
    "T_includes_rows_of_own_month_d": ([(T_D, "okD, TD = ~md[R], np.union1d(P[~md[P]], R[~md[R]])")], scen_pit),
    "pool_closed_plus_one_guard_catches": ([(POOL1, 'RL.pool_of("CK", None, Dw["x"], a + 1)')], scen_pit),
    "pool_closed_plus_one_no_guard": ([(POOL1, 'RL.pool_of("CK", None, Dw["x"], a + 1)'), (GUARD, "if False:")], scen_pit),
    "guard_removed": ([(GUARD, "if False:")], scen_guard),
    "pool_closed_plus_one_exact": ([(POOL1, 'RL.pool_of("CK", None, Dw["x"], a + 1)')], scen_pool_exact),
}


@pytest.mark.parametrize("tag", sorted(MUT))
def test_mutant_caught(tag):
    pairs, scen = MUT[tag]
    H.check_caught(scen, pairs, tag)


def test_real_mutant_pool_plus_one_without_guard_caught_on_real_states():
    H.check_caught(lambda m: scen_pit(m, "real"), [(POOL1, 'RL.pool_of("CK", None, Dw["x"], a + 1)'), (GUARD, "if False:")], "real_pool_plus1")
    assert not [x for x in sys.modules if x.startswith("ta1_")]
