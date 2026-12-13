"""AL-CORE-T, тестировщик: правило К1 `al_rule.decide_al` (S_AL_SPEC разд. 3; GATES_AL C.G1).
Известные ответы выписаны здесь независимо (разд. 3 п. 1–4); эталон — `al_spec_chk.decide_ref`; старая процедура — `r_walk.decide(G, "blocks")`.
Контроль силы (№ 184): случайные G содержат ничьи по w, расхождение «gbar» и «large» и точное равенство Ḡ — иначе вложения ничего не различали бы.
Мутанты (AL-M1, M11, M12) — `test_s18_al_rule_mut.py`. Реальные данные не читаются, ничего не пишется (класс № 145)."""
import numpy as np
import pytest

import test_s18_al_h as H

LAMS = H.LAMS
g = H.g_of


def AR():
    return H.real("rule")


def RW():
    from models_v2.s18 import r_walk
    return r_walk


def ref():
    from models_v2.s18 import al_spec_chk
    return al_spec_chk.decide_ref


def random_gs(n: int, seed: int = 20261114):
    rng = np.random.default_rng(seed)
    pool = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 2.0]) * 1e-3
    for _ in range(n):
        yield {lam: [float(v) for v in rng.choice(pool, 3)] for lam in LAMS}


def test_large_equals_old_decide_bitwise_on_10000_random_g():
    A, R = AR(), RW()
    for G in random_gs(10_000):
        assert A.decide_al(G, "large") == R.decide(G, "blocks")


def test_gbar_equals_reference_on_same_g_and_control_of_strength():
    A, d = AR(), ref()
    n_tie = n_diff = n_eq = 0
    for G in random_gs(10_000):
        got, want, old = A.decide_al(G, "gbar"), d(G, "gbar"), A.decide_al(G, "large")
        assert got == want
        w = want[1]
        ok = [l for l in LAMS if w[l] >= 2]
        T = [l for l in ok if w[l] == max(w[k] for k in ok)] if ok else []
        n_tie += len(T) >= 2
        n_diff += got[0] != old[0]
        gb = [sum(G[l]) / 3 for l in T]
        n_eq += len(T) >= 2 and len(set(gb)) < len(gb)
    assert n_tie > 500 and n_diff > 200 and n_eq > 20            # ничьи есть, новая действительно отличается, точные равенства Ḡ встречаются


def test_without_tie_new_equals_old_bitwise():
    A, R = AR(), RW()
    seen = 0
    for G in random_gs(10_000, 7):
        w = {l: sum(v < 0 for v in G[l]) for l in LAMS}
        ok = [l for l in LAMS if w[l] >= 2]
        if ok and sum(w[l] == max(w[k] for k in ok) for l in ok) >= 2:
            continue
        seen += 1
        assert A.decide_al(G, "gbar") == R.decide(G, "blocks") == A.decide_al(G, "large")
    assert seen > 1000


def test_known_tie_smaller_gbar_wins_not_larger_lambda():
    A, R = AR(), RW()
    G = g([-1, -1, 1], [-2, -2, 1], [1, 1, 1])                   # w: 2, 2, 0; Ḡ: -1/3, -1 → λ = 0,01
    assert A.decide_al(G, "gbar") == (0.01, {0.1: 2, 0.01: 2, 0.001: 0}) and R.decide(G, "blocks")[0] == 0.1
    G = g([-3, -3, 1], [-1, -1, 1], [1, 1, 1])                   # Ḡ: -5/3, -1/3 → λ = 0,1 (совпало со старым)
    assert A.decide_al(G, "gbar")[0] == 0.1 == R.decide(G, "blocks")[0]
    G = g([-1, -1, 1], [-1, -1, 1], [-3, -3, 1])                 # трое в ничьей: меньше всех Ḡ у 0,001
    assert A.decide_al(G, "gbar")[0] == 0.001 and R.decide(G, "blocks")[0] == 0.1


def test_known_exact_equal_gbar_goes_to_larger_lambda():
    A = AR()
    G = g([-1, -1, 1], [-1.5, -0.5, 1], [1, 1, 1])               # Ḡ обоих = -1/3 · 1 ровно: (-1-1+1)/3 и (-1,5-0,5+1)/3
    assert (-1 - 1 + 1) / 3 == (-1.5 - 0.5 + 1) / 3
    assert A.decide_al(G, "gbar")[0] == 0.1
    G = g([1, 1, 1], [-1, -1, 1], [-1.5, -0.5, 1])               # 0,1 вне A; равенство между 0,01 и 0,001 → больший λ = 0,01
    assert A.decide_al(G, "gbar")[0] == 0.01
    G = g([-1, -1, 1], [-3, -3, 1], [-3, -3, 1])                 # равенство минимумов между двумя из трёх → больший из них
    assert A.decide_al(G, "gbar")[0] == 0.01


def test_known_modification_acts_only_inside_tie():
    A = AR()
    G = g([-1, -1, -1], [-9, -9, 1], [1, 1, 1])                  # w: 3, 2, 0 — ничьей нет; Ḡ у 0,01 меньше, но выбирается 0,1
    assert A.decide_al(G, "gbar")[0] == 0.1
    G = g([1, 1, 1], [-1, -1, -1], [-2, -2, 1])                  # 0,01 — единственный максимум w
    assert A.decide_al(G, "gbar")[0] == 0.01


def test_known_gbar_is_mean_over_all_three_blocks():
    A = AR()
    G = g([-1, -1, 10], [-0.5, -0.5, 0.1], [1, 1, 1])            # три блока: 8/3 против -0,3 → 0,01; по первым двум — 0,1
    assert A.decide_al(G, "gbar")[0] == 0.01
    G = g([5, -3, -3], [-0.2, -0.2, 0.5], [1, 1, 1])             # три блока: -1/3 против 0,033 → 0,1; по последним двум — тоже 0,1; по первым двум — 0,01
    assert A.decide_al(G, "gbar")[0] == 0.1
    G = g([-9, -1, 1], [0.5, -0.3, -0.3], [1, 1, 1])             # три блока: -3 против -0,033 → 0,1; по последним двум — 0 против -0,3 → 0,01
    assert A.decide_al(G, "gbar")[0] == 0.1


def test_known_empty_admitted_set_gives_zero_and_w():
    A = AR()
    G = g([-1, 1, 1], [1, 1, 1], [-1, 1, 1])
    for tie in ("gbar", "large"):
        assert A.decide_al(G, tie) == (0.0, {0.1: 1, 0.01: 0, 0.001: 1})
    assert A.decide_al(g([0, 0, 0], [0, 0, 0], [0, 0, 0]), "gbar")[0] == 0.0       # нуль — не «меньше нуля»


def test_input_untouched_and_default_tie_is_gbar():
    A = AR()
    G = g([-1, -1, 1], [-2, -2, 1], [1, 1, 1])
    before = {k: list(v) for k, v in G.items()}
    assert A.decide_al(G) == A.decide_al(G, "gbar") and G == before


def test_unknown_tie_value_is_not_silently_accepted():
    with pytest.raises((ValueError, KeyError, SystemExit)):
        AR().decide_al(g([-1, -1, 1], [-2, -2, 1], [1, 1, 1]), "random")
