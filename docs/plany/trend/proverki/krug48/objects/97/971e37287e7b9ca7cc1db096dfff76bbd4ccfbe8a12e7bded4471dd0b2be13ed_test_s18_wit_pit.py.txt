"""W14-IT, тестировщик: рабочий путь `wit_core.pass_` — PIT (P5, класс № 194: d* = D), вложения GT / X1 / η → 0 (P6), q против π_i и порядок событий (P8), независимая цепочка IT (нет множителя, подмешивание после шага).
Seeds — 94400–94499. Реальная RV не читается; мутанты — копии `wit_core.py` через `WIT_MUT_DIR`; мутант «закрыто + 1» подкладывается ещё и в самом тесте (monkeypatch `E1.closed_date`)."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import s18_wit_helpers as H

T, K, GS = H.T, H.K, H.GS
KEYS = ("pi", "pi0", "pi1", "X", "F", "F_issued", "step", "n_new", "nbig")
PAIR = ("g", "u_q", "u_star", "u_gt", "p_star", "pi_next", "n_it", "q_eq_pi", "eta_u")
_W = {}


@pytest.fixture(autouse=True)
def _guard():
    before = H.real_state()
    yield
    assert H.real_state() == before and T.ALLOW_REAL_IT[0] is False


def world(w="a", seed=94420):
    """(мир, контроль) на реальном календаре, цель синтетическая — кэш."""
    if (w, seed) not in _W:
        H.seed_ok(seed)
        i = H.inp()
        m = GS.make(w, i, 2, seed)
        _W[(w, seed)] = (m, GS.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"]))
    return _W[(w, seed)]


def same(a, b, keys):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in keys)


def _corrupt(m, D):
    late, after = m["tp"] > D, m["d"] > D
    w = np.where
    return dict(Y=w(late, m["Y"] * 7.0, m["Y"]), B=w(after, m["B"] * 1.7, m["B"]), C=w(after, m["C"] * 0.6, m["C"]), s=w(after, 1 - m["s"], m["s"]), kappa=w(after, m["kappa"] + 0.3, m["kappa"]),
                on=w(after, ~m["on"], m["on"]), eta=w(after, m["eta"] * 3, m["eta"]), a0=w(after, 0.05, m["a0"]), a1=w(after, 0.05, m["a1"]))


def _positions(m):
    tpset = set(m["tp"].tolist())
    close = next(p for p in range(30, len(m["d"]) - 5) if m["d"][p].tolist() in tpset and m["tp"][p - 1] == m["d"][p])
    return (15, 38, close)


# ---------------- независимая цепочка: нет множителя, подмешивание после шага ----------------
@pytest.mark.parametrize("gaps,seed", [(True, 94421), (False, 94422)])
def test_pass_equals_independent_chain_with_own_solver(gaps, seed):
    m = H.mini(n=80, seed=seed, gaps=gaps)
    o = H.call(T, m)
    for solver in (H.ref_u, H.ref_u_brent):
        r = H.ref_chain_it(m["Y"], m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], m["eta"], m["a0"], m["a1"], solver)
        for k in ("pi", "pi0", "pi1", "F_issued"):
            assert H.close(o[k], r[k], 1e-9), (k, solver.__name__)
        pr = o["n_it"] >= 0
        assert pr.sum() > 60 and H.close(o["u_q"][pr], r["u_q"][pr], 1e-9) and H.close(o["u_star"][pr], r["u_star"][pr], 1e-9)


def test_pass_mixing_after_step_pi_next_formula_and_F_issued_equals_F():
    m = H.mini(n=80, seed=94423, gaps=False)
    o = H.call(T, m)
    pr = o["n_it"] >= 0
    a = np.where(m["s"] == 0, m["a0"], m["a1"])    # α дня i = j + 1 — цепочка s_j
    ai = np.array([(m["a0"][j + 1], m["a1"][j + 1])[int(m["s"][j])] for j in np.flatnonzero(pr)])
    want = (1 - ai) * expit(o["u_star"][pr]) + ai / 2
    assert np.allclose(o["pi_next"][pr], want, rtol=0, atol=1e-15) and a.shape == (80,)
    assert np.array_equal(o["F_issued"], o["F"]), "выпущенный F пары не пересчитывается"
    X = np.exp((1 - o["pi"]) * np.log(m["B"]) + o["pi"] * np.log(m["C"]))
    assert np.allclose(o["F"], np.where(m["on"], X * np.exp(m["kappa"]), X), rtol=1e-14, atol=0)


def test_forecast_of_pair_is_not_recomputed_by_later_parameters():
    m = H.mini(n=80, seed=94424)
    base, j = H.call(T, m), 30
    Y = m["Y"].copy()
    Y[j] *= 4.0
    o = H.call(T, m, Y=Y)
    assert np.array_equal(base["F"][:j + 1], o["F"][:j + 1]) and not np.array_equal(base["F"][j + 1:], o["F"][j + 1:]), "Y пары j не влияет на выпуск до дня обработки; после — влияет"
    k = H.call(T, m, kappa=m["kappa"] + 0.1 * (np.arange(80) > j))
    assert np.array_equal(base["F_issued"][:j + 1], k["F_issued"][:j + 1])


def test_u_gt_is_gt_step_when_q_equals_pi_and_gt_branch_is_wgt_core_bitwise():
    m = H.mini(n=80, seed=94425, gaps=False)
    o = H.call(T, m)
    pr = o["n_it"] >= 0
    g = K.signal_g(m["Y"], o["F_issued"], m["B"], m["C"])
    assert o["q_eq_pi"][pr].all() and np.allclose((o["u_gt"] - o["u_q"])[pr], (-o["eta_u"] * g)[pr], rtol=0, atol=1e-12), "u_GT = u_q − η·g_j (сигнал GT пары j в выпущенной точке)"
    for mm in (H.mini(n=80, seed=94426), m):
        a = H.call(T, mm, "gt")
        b = K.pass_(mm["Y"], mm["B"], mm["C"], mm["s"], mm["d"], mm["tp"], mm["kappa"], mm["on"], mm["eta"], mm["a0"], mm["a1"], "g")
        assert same(a, b, KEYS + ("g", "eta", "a0", "a1")), "step=gt = wgt_core.pass_ побитно"
        assert (a["n_it"] == -1).all(), "в ветке gt решатель не вызывается"


def test_dl_branch_equals_E1_run_on_synthetic_world_bitwise():
    m, c = world()
    i = H.inp()
    od = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], "dl")
    assert (od["pi"] == c["pi"]).all() and (od["X"] == c["X1"]).all() and (od["F"] == c["F"]).all()


def test_eta_to_zero_limit_matches_gt_step():
    m = H.mini(n=80, seed=94427)
    o = H.call(T, m, eta=m["eta"] * 1e-9)
    pr = o["n_it"] >= 0
    dit, dgt = (o["u_star"] - o["u_q"])[pr], (o["u_gt"] - o["u_q"])[pr]
    assert (np.abs(dit - dgt) - 1e-6 * np.abs(dgt)).max() <= 1e-15
    big = H.call(T, m, eta=m["eta"] * 1e3)
    assert np.abs((big["u_star"] - big["u_q"])[big["n_it"] >= 0]).mean() < np.abs((big["u_gt"] - big["u_q"])[big["n_it"] >= 0]).mean(), "η велико: неявный шаг короче явного"


# ---------------- P5: PIT ----------------
@pytest.mark.parametrize("seed", [94430, 94431])
def test_corrupting_after_D_does_not_change_the_past_bitwise(seed):
    m = H.mini(n=80, seed=seed)
    base = H.call(T, m)
    for p in _positions(m):
        D = m["d"][p]
        o = H.call(T, m, **_corrupt(m, D))
        le, closed = m["d"] <= D, m["tp"] <= D
        assert same({k: base[k][le] for k in KEYS}, {k: o[k][le] for k in KEYS}, KEYS), (seed, p)
        assert same({k: base[k][closed] for k in PAIR}, {k: o[k][closed] for k in PAIR}, PAIR), (seed, p)
        assert not np.array_equal(base["pi"][~le], o["pi"][~le]) and not np.array_equal(base["F"][~le], o["F"][~le]), "порча не видна после D — тест пуст"


def test_pair_with_t_plus_equal_D_is_used_on_day_D_and_not_before():
    m = H.mini(n=80, seed=94432)
    p = _positions(m)[2]
    D = m["d"][p]
    j = int(np.flatnonzero(m["tp"] == D)[0])
    base = H.call(T, m)
    for f, unchanged in ((1.0, True), (3.0, False)):
        Y = m["Y"].copy()
        Y[j] *= f
        o = H.call(T, m, Y=Y)
        before, at = m["d"] < D, m["d"] == D
        assert (o["pi"][before] == base["pi"][before]).all()
        assert unchanged == bool((o["pi0"][at] == base["pi0"][at]).all() and (o["pi1"][at] == base["pi1"][at]).all())


def test_pit_through_synthetic_control_pipeline_future_y_does_not_change_past():
    m, c = world()
    i = H.inp()
    D = i["d"][900]
    Y2 = np.where(i["tp"] > D, m["Y"] * 2.0, m["Y"])    # ×5 даёт ITSolverError (2022-09-27, пара 1149) — дефект решателя, см. test_s18_wit_core::test_defect_*
    c2 = GS.ctrl(Y2, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    o1 = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
    o2 = T.pass_(Y2, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c2["kappa"], c2["on"], c2["eta"], c2["a0"], c2["a1"])
    le = i["d"] <= D
    for k in ("eta", "a0", "a1", "kappa"):
        assert np.array_equal(c[k][le], c2[k][le], equal_nan=True), k
    assert same({k: o1[k][le] for k in ("pi", "F", "pi0", "pi1")}, {k: o2[k][le] for k in ("pi", "F", "pi0", "pi1")}, ("pi", "F", "pi0", "pi1"))
    assert not np.array_equal(o1["F"][~le], o2["F"][~le])


def test_mutation_closed_plus_one_in_test_is_caught(monkeypatch):
    E1 = K.E1
    m = H.mini(n=80, seed=94433)
    with monkeypatch.context() as mp:
        mp.setattr(E1, "closed_date", lambda tp, d: np.asarray(d))
        with pytest.raises(SystemExit):
            H.call(T, m)
    early = lambda tp, d: np.asarray(d)[np.clip(np.searchsorted(np.asarray(d), np.asarray(tp), side="left") - 1, 0, len(d) - 1)]
    D = m["d"][40]
    with monkeypatch.context() as mp:
        mp.setattr(E1, "closed_date", early)
        try:
            caught = not np.array_equal(H.call(T, m, **_corrupt(m, D))["pi"][m["d"] <= D], H.call(T, m)["pi"][m["d"] <= D])
        except SystemExit:
            caught = True
    assert caught


# ---------------- P8: q против π_i, порядок событий ----------------
def _artificial():
    d = np.array(["2020-01-0%d" % x for x in range(1, 7)], "datetime64[ns]")
    tp = np.array([d[1], d[3], d[4], d[4], d[5], d[5] + np.timedelta64(1, "D")])
    return dict(Y=np.array([1.2, 0.7, 2.0, 1.0, 0.9, 1.1]), B=np.ones(6), C=np.full(6, np.e), s=np.array([0, 0, 0, 0, 0, 1]), d=d, tp=tp, kappa=np.zeros(6), on=np.zeros(6, bool),
                eta=np.full(6, 2.0), a0=np.full(6, 0.1), a1=np.full(6, 0.1))


def test_q_eq_pi_artificial_calendar_false_exactly_at_hand_derived_pairs():
    """Пары 0 → день 1; 1 → день 3; 2, 3 → день 4; 4 → день 5. Пара 2 выпущена на дне 2 (до обработки пары 1), q (после пары 1) ≠ π_2; пара 3 выпущена на дне 3, до обработки пары 2 в тот же день 4 ⇒ q ≠ π_3; остальные q = π."""
    m = _artificial()
    o = H.call(T, m)
    pr = np.flatnonzero(o["n_it"] >= 0)
    assert list(pr) == [0, 1, 2, 3, 4] and sorted(int(j) for j in pr if not o["q_eq_pi"][j]) == [2, 3]
    assert H.close(o["pi"], H.ref_chain_it(m["Y"], m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], m["eta"], m["a0"], m["a1"])["pi"], 1e-9)
    g = H.call(T, m, "gt")
    ref = K.pass_(m["Y"], m["B"], m["C"], m["s"], m["d"], m["tp"], m["kappa"], m["on"], m["eta"], m["a0"], m["a1"], "g")
    assert np.array_equal(g["pi"], ref["pi"]), "шаг gt на том же календаре = wgt_core.pass_ (явный шаг) побитно"


def test_q_eq_pi_on_the_real_calendar_all_processed_pairs_and_F_i_of_pi_i_consistent():
    m, c = world("a", 94434)
    i = H.inp()
    o = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
    pr = o["n_it"] >= 0
    assert pr.sum() == len(i["d"]) - 1 == 2197 and o["q_eq_pi"][pr].all() and not o["q_eq_pi"][~pr].any()
    fr = np.exp(T.ln_f(o["pi"], np.log(m["Bt"]), np.log(m["Ct"]), np.where(c["on"], c["kappa"], 0.0))) / o["F_issued"] - 1.0
    assert np.abs(fr).max() <= 1e-14, "|F_i(π_i)/F_issued,i − 1| ≤ 1e-14"
    assert (o["n_it"][pr] >= 1).sum() > 2000 and o["n_it"].max() <= 200


def test_chain_state_comes_from_own_pairs_not_from_control_pi():
    """q берётся из состояния цепочки IT, а не из π контроля: подмена η, α контроля меняет π IT, но u_q пары 0 остаётся логитом ½ (старт состояний (0; 0))."""
    m = H.mini(n=80, seed=94435)
    o = H.call(T, m)
    first = int(np.flatnonzero(o["n_it"] >= 0)[0])
    assert o["u_q"][first] == 0.0
    c = H.call(T, m, eta=m["eta"] * 2.0)
    assert not np.array_equal(o["pi"], c["pi"]) and c["u_q"][first] == 0.0
