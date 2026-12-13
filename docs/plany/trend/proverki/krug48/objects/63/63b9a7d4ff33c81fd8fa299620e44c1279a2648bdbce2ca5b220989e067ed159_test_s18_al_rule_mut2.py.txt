"""AL-CORE-T, тестировщик: мутанты общего прохода (S_AL_SPEC разд. 8: AL-M2, AL-M3 на уровне прохода, AL-M6, AL-M14; GATES_AL C.G2–C.G4; GATES_AL_CORE_T T5–T8).
Мутант — копия `al_rule.py` в tmp_path с точечной заменой (число вхождений проверяется); на нём честные тесты `test_s18_al_rule_nest.py` (вложение старой процедуры) и `test_s18_al_rule_pit.py` (PIT через `walk2`) вызываются как функции и ОБЯЗАНЫ упасть.
AL-M14: мутант «закрыто + 1» только в цикле `walk2` (в `month2` всё честно) ловится лишь проверкой, идущей через `walk2`; CLI `al_core_chk` проверяется на нём же — только под AL_SLOW=1 (подпроцесс, `AL_MUT_DIR`, только чтение).
Реальная RV t⁺ не читается; ничего не пишется (класс № 145); состояние процесса возвращается (№ 185)."""
import os
import subprocess
import sys

import pytest

import test_s18_al_h as H
import test_s18_al_rule_nest as N
import test_s18_al_rule_pit as P

POOL = 'RL.pool_of(ctx.arch, ctx.D, ctx.x, a)'
APP = "np.append(P, days[0])"                      # «закрыто + 1»: пара дня a (t⁺ > D) попадает в пул
M2 = {
    "c_scaled": [("c=cm[0], m=cm[1])", "c=cm[0] * (1.0 + 1e-9), m=cm[1])")],
    "loss_mode_plain": [('RW.LOSS_MODE["R"]', 'RW.LOSS_MODE["plain"]')],
    "small_lambda_not_fitted": [("if lam > 0.0:", "if lam > 0.05:")],
    "c_at_zero_theta_rescaled": [("C=np.asarray(c0, float).copy())", "C=np.asarray(c0, float).copy() * (1.0 + 1e-9))")],
    "old_built_from_new": [('po.append((a, b, r["old"]))', 'po.append((a, b, r["new"]))')],
}
M3 = {
    "m_equals_one": [("c=cm[0], m=cm[1])", "c=cm[0], m=1.0)")],
    "c_infinite": [("c=cm[0], m=cm[1])", 'c=float("inf"), m=cm[1])')],
    "x1_layer_instead_of_f": [('    old["tie"], new["tie"],', '    old["F"] = old["X1_R"]\n    old["tie"], new["tie"],')],
}
M6 = {
    "pool_a_plus_1_in_walk2": [("r = month2(ctx, " + POOL + ",", "r = month2(ctx, RL.pool_of(ctx.arch, ctx.D, ctx.x, a + 1),")],
    "blocks_and_g": [('RW.choose(ctx, P, "R", "blocks")', 'RW.choose(ctx, ' + APP + ', "R", "blocks")')],
    "c_and_m": [('RW.stats_of(ctx.x0_train, P, "R")', "RW.stats_of(ctx.x0_train, " + APP + ', "R")')],
    "final_fit": [("RL.fit_r(ctx.view_train(P)", "RL.fit_r(ctx.view_train(" + APP + ")")],
}


def caught(fn, *a) -> bool:
    try:
        fn(*a)
    except AssertionError:
        return True
    return False


def nest_checks(mp) -> dict:
    return {"old_equals_walk_variant": caught(N.test_old_in_walk2_equals_r_walk_walk_variant_assembled_bitwise, "AM"),
            "month2_old_equals_fit_month": caught(N.test_month2_old_equals_fit_month_bitwise_and_g_is_computed_once, mp, "AM")}


def test_honest_nest_and_pit_checks_pass_on_boundary_cases(monkeypatch):
    assert nest_checks(monkeypatch) == {"old_equals_walk_variant": False, "month2_old_equals_fit_month": False}
    assert not caught(P.test_corrupting_pairs_with_t_plus_after_D_changes_nothing_in_the_month, "last")


@pytest.mark.parametrize("name", sorted(M2))
def test_al_m2_old_procedure_in_walk2_differs_from_r_walk_is_caught(tmp_path, monkeypatch, name):
    with H.mutant("rule", [(o, n, 1) for o, n in M2[name]], tmp_path):
        got = nest_checks(monkeypatch)
    assert got["old_equals_walk_variant"], (name, got)
    if name in ("c_scaled", "loss_mode_plain"):      # остальные видны только на всём проходе: месяцы {первый, средний, последний} их не различают
        assert got["month2_old_equals_fit_month"], (name, got)


@pytest.mark.parametrize("name", sorted(M3))
def test_al_m3_level_or_layer_changed_in_pass_is_caught(tmp_path, monkeypatch, name):
    with H.mutant("rule", [(o, n, 1) for o, n in M3[name]], tmp_path):
        got = nest_checks(monkeypatch)
    assert got["old_equals_walk_variant"], (name, got)


@pytest.mark.parametrize("name", sorted(M6))
@pytest.mark.parametrize("pos", ["mid", "last"])
def test_al_m6_closed_plus_one_is_caught_by_pit_through_walk2(tmp_path, name, pos):
    with H.mutant("rule", [(o, n, 1) for o, n in M6[name]], tmp_path):
        assert caught(P.test_corrupting_pairs_with_t_plus_after_D_changes_nothing_in_the_month, pos), (name, pos)


def run_cli(flag: str, mut_dir=None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("AL_MUT_DIR", None)
    if mut_dir:
        env["AL_MUT_DIR"] = str(mut_dir)
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.al_core_chk", flag], cwd=str(H.ROOT), env=env, capture_output=True, text=True, timeout=900)


@pytest.mark.skipif(not os.environ.get("AL_SLOW"), reason="AL_SLOW=1: подпроцесс CLI al_core_chk (минуты)")
def test_al_m14_cli_goes_through_walk2_and_catches_walk2_only_mutant(tmp_path):
    honest = run_cli("--check-pit")
    assert honest.returncode == 0 and "--check-pit: ok" in honest.stdout, honest.stdout + honest.stderr
    with H.mutant("rule", [(o, n, 1) for o, n in M6["pool_a_plus_1_in_walk2"]], tmp_path):
        for flag in ("--check-pit", "--check-nest"):
            r = run_cli(flag, tmp_path)
            assert r.returncode == 1 and "FAIL" in r.stdout, (flag, r.stdout, r.stderr)
