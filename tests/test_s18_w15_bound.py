"""W15-E-T, `w15_bound.py` (разд. 5 плана): известный ответ порогов 5.1, одновременная нижняя граница против независимого расчёта, мутанты в памяти.
Мутанты: связывающий бенчмарк (K2 вместо max), знаменатель A_b (Q_W9), не одновременная граница / уровень ≠ 0,90 / ddof, c_N с N = числу строк (№ 103), разные idx по рядам."""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_w15_helpers import QK2, QK3, QW, THR, W9, losses, mutant  # noqa: E402
from models_v2.s18 import w15_bound as B  # noqa: E402

N_DAYS, NB = 300, 3000


def _ls(a3: float = 4.0, seed: int = 3) -> dict:
    ls = losses(N_DAYS, seed, QW - a3 / 100 * QK3)
    ls["j"] = ls.pop("main")
    return ls


@pytest.fixture(scope="module")
def idx():
    return np.random.default_rng(5).integers(0, N_DAYS, (NB, N_DAYS))


def _lower_ref(ls, idx, N):
    """Независимый расчёт разд. 5.3–5.4 из определений."""
    qw, qj = ls[W9].mean(), ls["j"].mean()
    hat = np.array([100 * (qw - qj) / ls[b].mean() for b in ("K2", "K3")])
    star = np.column_stack([100 * (ls[W9][idx].mean(1) - ls["j"][idx].mean(1)) / ls[b][idx].mean(1) for b in ("K2", "K3")])
    s = star.std(axis=0, ddof=1)
    t = (star - hat) / s
    c = np.quantile(t.max(axis=1), 0.90)
    cn = NormalDist().inv_cdf(1 - 0.10 / (2 * N))
    return hat, s, c, hat - c * s, hat - np.quantile(t, 0.90, axis=0) * s, cn, hat - cn * s, np.corrcoef(star[:, 0], star[:, 1])[0, 1]


def test_constants_and_no_level_parameter():
    assert (B.LEVEL, B.ALPHA_N, B.C_LIST) == (0.90, 0.10, (3, 4, 5))
    import inspect
    assert "level" not in "".join(inspect.signature(B.lower).parameters)


def test_thr_known_answer_and_world_is_exact():
    th = B.thr(_ls())
    for c in (3, 4, 5):
        assert th[c] == pytest.approx(THR[c], abs=1e-11)
    assert float(_ls()["K3"].mean()) > float(_ls()["K2"].mean())        # связывает K3


def test_thr_refuses_when_inputs_differ_from_osnova():
    ls = _ls()
    ls["K3"] = ls["K3"] * 1.001
    with pytest.raises(ValueError):
        B.thr(ls)
    ls = _ls()
    ls[W9] = ls[W9] + 1e-6
    with pytest.raises(ValueError):
        B.thr(ls)


def test_mutant_threshold_by_k2_instead_of_binding_is_caught():
    m = mutant("w15_bound", "qb = _q(ls, W9), max(_q(ls, b) for b in BENCH)", "qb = _q(ls, W9), _q(ls, 'K2')")
    with pytest.raises(ValueError):
        m.thr(_ls())
    m2 = mutant("w15_bound", "max(_q(ls, b) for b in BENCH)", "min(_q(ls, b) for b in BENCH)")
    with pytest.raises(ValueError):
        m2.thr(_ls())


@pytest.mark.parametrize("c", [3, 4, 5])
def test_adds_known_answer_at_threshold(c):
    """Q_j = порог ⇒ A_K3 = c (K3 связывает), A_K2 = 3,0097 / 4,0129 / 5,0162; G(W9) по 5.1; бинд = K3."""
    ls = _ls(a3=float(c))
    a = B.adds(ls, "j")
    assert a["q_j"] == pytest.approx(THR[c], abs=1e-11)
    assert a["A_K3"] == pytest.approx(c, abs=1e-8)
    assert a["A_K2"] == pytest.approx({3: 3.009698, 4: 4.012930, 5: 5.016163}[c], abs=2e-6)
    assert a["G_K2_w9"] == pytest.approx(3.388410, abs=1e-6) and a["G_K3_w9"] == pytest.approx(3.699712, abs=1e-6)
    assert a["A_min"] == a["A_K3"] and a["binding"] == "K3" and a["A_K2"] > a["A_K3"]
    assert a["A_K2"] == pytest.approx(a["G_K2_j"] - a["G_K2_w9"]) and a["A_K3"] == pytest.approx(a["G_K3_j"] - a["G_K3_w9"])
    assert a["d_w9_pct"] == pytest.approx(100 * (THR[c] / QW - 1)) and a["d_w9_pct"] < 0


def test_adds_worse_than_w9_has_negative_a():
    ls = _ls(a3=-2.0)
    a = B.adds(ls, "j")
    assert a["A_K3"] == pytest.approx(-2.0, abs=1e-8) and a["A_min"] < 0 and a["d_w9_pct"] > 0


@pytest.mark.parametrize("old,new", [
    ("a = {b: g_j[b] - g_w9[b] for b in BENCH}", "a = {b: 100.0 * (qw - qj) / qw for b in BENCH}"),          # знаменатель Q_W9
    ("amin = min(a.values())", "amin = max(a.values())"),
    ("binding=min(BENCH, key=lambda b: (a[b], b))", "binding=max(BENCH, key=lambda b: (a[b], b))"),
    ("d_w9_pct=100.0 * (qj / qw - 1.0)", "d_w9_pct=100.0 * (1.0 - qj / qw)"),
])
def test_adds_mutants_are_caught(old, new):
    m = mutant("w15_bound", old, new)
    good, bad = B.adds(_ls(4.0), "j"), m.adds(_ls(4.0), "j")
    assert any(bad[k] != pytest.approx(good[k], abs=1e-9) for k in good if not isinstance(good[k], str)) or bad["binding"] != good["binding"]


def test_boot_adds_known_answer_with_constant_index():
    """idx: во всех повторах одна дата c ⇒ A* = 100(l_W9 − l_j)/l_b на дате c."""
    ls = _ls()
    for c in (0, 17, 250):
        ab = B.boot_adds(ls, "j", np.full((4, N_DAYS), c))
        want = [100 * (ls[W9][c] - ls["j"][c]) / ls[b][c] for b in ("K2", "K3")]
        assert ab.shape == (4, 2) and np.allclose(ab, want)


def test_boot_adds_one_index_for_all_four_series(idx):
    ls = _ls()
    got = B.boot_adds(ls, "j", idx)
    want = np.column_stack([100 * (ls[W9][idx].mean(1) - ls["j"][idx].mean(1)) / ls[b][idx].mean(1) for b in ("K2", "K3")])
    assert np.allclose(got, want, rtol=0, atol=1e-12)
    for old, new in [("mw, mj = _means(ls, W9, idx), _means(ls, j, idx)", "mw, mj = _means(ls, W9, idx[::-1]), _means(ls, j, idx)"),
                     ("_means(ls, b, idx) for b in BENCH", "_means(ls, b, idx[::-1]) for b in BENCH")]:
        assert not np.allclose(mutant("w15_bound", old, new).boot_adds(ls, "j", idx), want, atol=1e-9)


def test_lower_equals_independent_reference(idx):
    ls, N = _ls(), 1091
    o = B.lower(ls, "j", idx, N)
    hat, s, c, lsim, lind, cn, lsrc, rho = _lower_ref(ls, idx, N)
    assert (o["s_K2"], o["s_K3"]) == pytest.approx(tuple(s), abs=1e-12) and o["c_star"] == pytest.approx(c, abs=1e-12) and o["rho"] == pytest.approx(rho, abs=1e-12)
    assert (o["L_K2"], o["L_K3"]) == pytest.approx(tuple(lsim), abs=1e-12) and o["L_min"] == pytest.approx(lsim.min(), abs=1e-12)
    assert (o["Lind_K2"], o["Lind_K3"]) == pytest.approx(tuple(lind), abs=1e-12)
    assert o["c_N"] == pytest.approx(cn, abs=1e-12) and (o["LN_K2"], o["LN_K3"]) == pytest.approx(tuple(lsrc), abs=1e-12)
    assert o["N"] == N and o["flag_nest"] is False and o["A_min"] == pytest.approx(hat.min())


def test_simultaneous_between_individual_and_search(idx):
    """c* ≥ индивидуальных квантилей ⇒ L_min ≤ min L^ind; c_N > c* ⇒ L^N ≤ L; статусы вложены: поиск ⇒ одновременная ⇒ точка."""
    o = B.lower(_ls(), "j", idx, 1091)
    assert o["L_min"] <= min(o["Lind_K2"], o["Lind_K3"]) + 1e-12 and o["LN_min"] <= o["L_min"] and 1.0 < o["c_star"] < o["c_N"] < 4.0
    for ls_a in (1.0, 3.5, 6.0, 12.0):
        o = B.lower(_ls(ls_a), "j", idx, 1091)
        for c in (3, 4, 5):
            assert (not o["st_search_%d" % c] or o["st_sim_%d" % c]) and (not o["st_sim_%d" % c] or o["st_point_%d" % c])
            assert o["st_point_%d" % c] == (o["A_min"] >= c)


def test_c_n_known_value_and_n_matters(idx):
    ls = _ls()
    assert B.lower(ls, "j", idx, 1091)["c_N"] == pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 1091), abs=1e-12)
    assert B.lower(ls, "j", idx, 1091)["c_N"] != B.lower(ls, "j", idx, 1100)["c_N"]


@pytest.mark.parametrize("old,new", [
    ("cstar = float(np.quantile(t.max(axis=1), LEVEL))", "cstar = np.quantile(t, LEVEL, axis=0)"),                       # граница не одновременная
    ("cstar = float(np.quantile(t.max(axis=1), LEVEL))", "cstar = float(np.quantile(t.max(axis=1), 0.95))"),             # уровень ≠ 0,90
    ("cstar = float(np.quantile(t.max(axis=1), LEVEL))", "cstar = float(np.quantile(t.max(axis=1), 0.80))"),
    ("cstar = float(np.quantile(t.max(axis=1), LEVEL))", "cstar = float(np.quantile(t.min(axis=1), LEVEL))"),
    ("cn = NormalDist().inv_cdf(1.0 - ALPHA_N / (2.0 * N))", "cn = NormalDist().inv_cdf(1.0 - ALPHA_N / (2.0 * ab.shape[0]))"),   # N = числу строк (№ 103)
    ("cn = NormalDist().inv_cdf(1.0 - ALPHA_N / (2.0 * N))", "cn = NormalDist().inv_cdf(1.0 - ALPHA_N / N)"),
    ("s = ab.std(axis=0, ddof=1)", "s = ab.std(axis=0, ddof=0)"),
    ("lsim, lind, lsrc = hat - cstar * s, hat - qind * s, hat - cn * s", "lsim, lind, lsrc = hat + cstar * s, hat - qind * s, hat - cn * s"),
])
def test_lower_mutants_are_caught(old, new, idx):
    m = mutant("w15_bound", old, new)
    ls = _ls()
    bad = m.lower(ls, "j", idx, 1091)
    ref = _lower_ref(ls, idx, 1091)
    ok = (np.allclose(bad["c_star"], ref[2], atol=1e-12) and np.allclose([bad["L_K2"], bad["L_K3"]], ref[3], atol=1e-12) and np.allclose(bad["c_N"], ref[5], atol=1e-12)
          and np.allclose([bad["s_K2"], bad["s_K3"]], ref[1], atol=1e-12) and np.allclose([bad["LN_K2"], bad["LN_K3"]], ref[6], atol=1e-12))
    assert not ok, "мутант совпал с независимым расчётом"


@pytest.mark.parametrize("old,new", [('bool(o["L_min"] >= c)', 'bool(o["L_min"] >= c + 0.5)'), ('bool(o["LN_min"] >= c)', 'bool(o["L_min"] >= c)'),
                                     ('bool(o["A_min"] >= c)', 'bool(o["A_min"] >= c + 0.5)')])
def test_status_rule_and_mutants(old, new, idx):
    """st_point = A_min ≥ c; st_sim = L_min ≥ c; st_search = LN_min ≥ c; мутант статуса виден на сетке A."""
    def bad_any(mod):
        for a3 in (1.0, 3.2, 3.9, 4.3, 5.2, 6.5, 9.0, 14.0):
            o = mod.lower(_ls(a3), "j", idx, 1091)
            for c in (3, 4, 5):
                if (o["st_point_%d" % c], o["st_sim_%d" % c], o["st_search_%d" % c]) != (o["A_min"] >= c, o["L_min"] >= c, o["LN_min"] >= c):
                    return True
        return False
    assert not bad_any(B)
    assert bad_any(mutant("w15_bound", old, new))


def test_flat_series_gives_nest_flag_and_zero_width(idx):
    """Ряд ≡ W9: A = 0, ŝ = 0, L = A, flag_nest, ρ = NaN; границы не NaN и статусы «нет»."""
    ls = _ls()
    ls["j"] = ls[W9].copy()
    o = B.lower(ls, "j", idx, 1091)
    assert o["flag_nest"] is True and o["A_K2"] == o["A_K3"] == 0.0 and o["s_K2"] == o["s_K3"] == 0.0
    assert o["L_K2"] == o["L_K3"] == o["L_min"] == o["LN_min"] == 0.0 and np.isnan(o["rho"])
    assert not any(o["st_%s_%d" % (n, c)] for n in ("point", "sim", "search") for c in (3, 4, 5))
