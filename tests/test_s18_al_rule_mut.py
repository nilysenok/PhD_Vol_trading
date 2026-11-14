"""AL-CORE-T, тестировщик: мутанты правила К1 (S_AL_SPEC разд. 8: AL-M1, AL-M11, AL-M12; GATES_AL C.G1; GATES_AL_CORE_T T2–T4).
Мутант — копия `al_rule.py` в tmp_path с точечной заменой (число вхождений проверяется, `test_s18_al_h.mutant`); на нём честные тесты `test_s18_al_rule.py` вызываются как обычные функции и ОБЯЗАНЫ упасть (AssertionError).
Состояние процесса возвращается при выходе из контекста (№ 185). Контроль: на честном коде те же тесты проходят (`test_honest_*`).
Ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import pytest

import test_s18_al_h as H
import test_s18_al_rule as T

DEC = [n for n in dir(T) if n.startswith("test_")]

M1 = [('    if len(T) == 1 or tie == "large":\n        return max(T), w', '    if len(T) == 1:\n        return max(T), w')]
M11 = [('    if len(T) == 1 or tie == "large":\n        return max(T), w\n    gbar = {lam: sum(G[lam]) / len(G[lam]) for lam in T}\n    best = min(gbar.values())\n    return max(lam for lam in T if gbar[lam] == best), w',
        '    if tie == "large":\n        return max(T), w\n    A = [lam for lam in RW.LAMS if w[lam] >= RW.MIN_W]\n    gbar = {lam: sum(G[lam]) / len(G[lam]) for lam in A}\n    best = min(gbar.values())\n    return max(lam for lam in A if gbar[lam] == best), w')]
GB = "gbar = {lam: sum(G[lam]) / len(G[lam]) for lam in T}"
M12 = {
    "argmax": [("best = min(gbar.values())", "best = max(gbar.values())")],
    "equal_to_smaller_lambda": [("return max(lam for lam in T if gbar[lam] == best), w", "return min(lam for lam in T if gbar[lam] == best), w")],
    "first_two_blocks": [(GB, "gbar = {lam: sum(G[lam][:2]) / 2 for lam in T}")],
    "last_two_blocks": [(GB, "gbar = {lam: sum(G[lam][1:]) / 2 for lam in T}")],
    "foreign_lambda": [(GB, "gbar = {lam: sum(G[RW.LAMS[(RW.LAMS.index(lam) + 1) % 3]]) / 3 for lam in T}")],
}


def failing(tmp_path, edits) -> set:
    out = set()
    with H.mutant("rule", [(o, n, 1) for o, n in edits], tmp_path):
        for name in DEC:
            try:
                getattr(T, name)()
            except AssertionError:
                out.add(name)
    return out


def test_honest_rule_tests_pass():
    assert len(DEC) >= 9
    for name in DEC:
        getattr(T, name)()


def test_al_m1_new_procedure_with_modification_off_differs_from_old_is_caught(tmp_path):
    got = failing(tmp_path, M1)
    assert "test_large_equals_old_decide_bitwise_on_10000_random_g" in got and "test_without_tie_new_equals_old_bitwise" not in got


def test_al_m11_modification_outside_tie_is_caught(tmp_path):
    got = failing(tmp_path, M11)
    assert {"test_without_tie_new_equals_old_bitwise", "test_known_modification_acts_only_inside_tie"} <= got


@pytest.mark.parametrize("kind", sorted(M12))
def test_al_m12_tie_break_variants_are_caught(tmp_path, kind):
    got = failing(tmp_path, M12[kind])
    want = {"argmax": "test_known_tie_smaller_gbar_wins_not_larger_lambda", "equal_to_smaller_lambda": "test_known_exact_equal_gbar_goes_to_larger_lambda",
            "first_two_blocks": "test_known_gbar_is_mean_over_all_three_blocks", "last_two_blocks": "test_known_gbar_is_mean_over_all_three_blocks",
            "foreign_lambda": "test_gbar_equals_reference_on_same_g_and_control_of_strength"}[kind]
    assert want in got and "test_gbar_equals_reference_on_same_g_and_control_of_strength" in got, got


def test_mutant_does_not_leak_into_process_state(tmp_path):
    before = H.real("rule")
    failing(tmp_path, M1)
    assert H.real("rule") is before and H.real("rule").decide_al(H.g_of([-1, -1, 1], [-1, -1, 1], [1, 1, 1]), "large")[0] == 0.1
