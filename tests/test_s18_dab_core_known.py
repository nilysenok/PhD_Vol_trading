"""AB, Т-А1: известный ответ — вручную (3 строки T, 4 строки R, три ветки обрезки), на коротком ряду (игрушка 172 строки, 8 месяцев, маски W и DR внутри активных месяцев) и на реальных
состояниях (месяцы 62, 80, 105; синтетический Y) против независимой реализации `Ref` (tests/s18_dab_helpers.py). Реальная RV не читается."""
from __future__ import annotations

import numpy as np
import pytest
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C

guard = H.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def test_hand_known_answer_branches_and_limits():
    H.scen_hand(C)


@pytest.mark.parametrize("seed", [49901, 49950, 49951, 49952])
def test_toy_known_answer_all_layers(seed):
    H.scen_known(C, seed)


def test_toy_pair_forecast_uses_own_month_not_current():
    """Класс № 146: пара пула прогнозируется по состояниям, коэффициентам и T своего месяца. Подмена коэффициентов месяцев (все новые) меняет ln F пар только через свои месяцы."""
    T = H.toy()
    Ms, R = H.toy_months(C, T), H.toy_ref(T)
    k, pk = 7, Ms[7]["P"]
    lnF = C.pair_terms(Ms, pk, 0.5, 0.5, T["top"])[0]
    assert H.close(lnF, R.lnF(pk, 0.5, 0.5), 1e-11)
    own = np.unique(Ms[0]["ctx"]["mon"][pk[Ms[0]["ctx"]["inf"][pk]]])
    assert len(own) >= 4 and k not in own, "в пуле месяца 7 — пары нескольких предыдущих месяцев"
    cf2 = dict(T["cf"], w=[None if w is None else w * 1.7 for w in T["cf"]["w"]])
    R2 = H.Ref(T["Dw"], T["Dd"], cf2, T["top"])
    assert not H.close(lnF, R2.lnF(pk, 0.5, 0.5), 1e-6), "ln F пар зависит от коэффициентов их месяцев"


def test_toy_lnw_independent_of_b_and_lnm_independent_of_a():
    """θ̂ DRe — архивный: ln M не зависит от a; ln W не зависит от b (в path, на строках месяца)."""
    T = H.toy()
    Ms = H.toy_months(C, T)
    for k in (3, 6):
        base = C.path(Ms, T["top"], {k: (0.0, 0.4)})
        for a in (-0.7, 0.8):
            P = C.path(Ms, T["top"], {k: (a, 0.4)})
            assert P["lnM"].tobytes() == base["lnM"].tobytes(), "ln M зависит от a"
        for b in (-0.6, 0.9):
            P = C.path(Ms, T["top"], {k: (0.3, b)})
            assert P["lnW"].tobytes() == C.path(Ms, T["top"], {k: (0.3, 0.0)})["lnW"].tobytes(), "ln W зависит от b"


def test_toy_no_common_normalisation_after_switch():
    """Общей нормировки после переключения нет: средний множитель F/RG на информативных строках I = 1 ≠ 1 при (a, b) ≠ 0, F/RG ≡ 1 при (0, 0)."""
    T = H.toy()
    Ms = H.toy_months(C, T)
    R = H.toy_ref(T)
    ab = {k: (0.6, 0.6) for k in range(3, 8)}
    P0, P1 = C.path(Ms, T["top"]), C.path(Ms, T["top"], ab)
    S = R.inf & T["top"] & np.isin(R.mon, list(ab))
    assert np.array_equal(P0["F"], R.F()["F"]) and S.sum() > 20
    assert abs(float(np.mean(P1["F"][S] / P0["F"][S])) - 1.0) > 1e-3, "средний множитель на I = 1 обязан отличаться от 1"


REAL_AB = {k: (0.3 - 0.01 * (k - 62), -0.4 + 0.01 * (k - 62)) for k in range(62, 106)}


@pytest.mark.parametrize("k", [62, 80, 105])
def test_real_month_known_answer(k):
    r, w = H.real(), H.real_world()
    Ms, R, Y, top = r["Ms"], w["ref"], w["Y"], w["top"]
    mo, pk = Ms[k], Ms[k]["P"]
    assert np.array_equal(pk, R.pool(k)) and mo["act"]
    for a in (-1.0, -0.5, 0.0, 0.8):
        assert H.close(C.ln_w(mo, a)[0], R.lnw(k, a)), "ln_w a=%s" % a
    for b in (-1.0, -0.5, 0.0, 0.8):
        assert H.close(C.ln_m(mo, b)[0], R.lnm(k, b)), "ln_m b=%s" % b
    assert H.close(C.pair_terms(Ms, pk, 0.3, -0.4, top)[0], R.lnF(pk, 0.3, -0.4), 1e-11), "ln F пар по своим месяцам"
    om = R.omega(pk)
    assert H.close(C.omega(Ms, pk, top), om, 1e-6, 0.0)
    pr = C.problem(Ms, k, Y, top)
    for kind, x in (("j", [0.3, -0.4]), ("a", [-0.2]), ("b", [0.5]), ("c", [-0.1])):
        f = C.objective(kind, x, pr)[0]
        assert abs(f - R.f(kind, x, pk, Y, om)) <= 1e-8 * (1 + abs(f)), "objective %s" % kind


def test_real_path_with_ab_known_answer():
    r, w = H.real(), H.real_world()
    P, Rf = C.path(r["Ms"], w["top"], REAL_AB), w["ref"].F(REAL_AB)
    for key in ("W", "DRe", "F"):
        assert H.close(P[key], Rf[key]), "path %s" % key


@pytest.mark.skipif(not H.SLOW, reason="DAB_SLOW=1: все 44 месяца")
def test_real_all_ab_months_pair_terms_slow():
    r, w = H.real(), H.real_world()
    for m in r["Ms"]:
        if m["act"]:
            assert H.close(C.pair_terms(r["Ms"], m["P"], 0.3, -0.4, w["top"])[0], w["ref"].lnF(m["P"], 0.3, -0.4), 1e-11), m["k"]
