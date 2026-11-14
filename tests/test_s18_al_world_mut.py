"""AL-CORE-T, тестировщик: мутанты мира синтетики (S_AL_SPEC разд. 8: AL-M3 — признаки чужого вида, π не заморожен; AL-M7 — сторож снят, rv не заменён до слоёв, `am_walk.ctx` в синтетике; GATES_AL C.G3; GATES_AL_CORE_T T9–T10).
Мутант — копия `al_world.py` в tmp_path с точечной заменой (число вхождений проверяется); на нём честные тесты `test_s18_al_world*.py` вызываются как функции и ОБЯЗАНЫ упасть (любое исключение теста — отказ мутанта, ошибка сборки мутанта падает раньше, при входе в контекст).
Состояние процесса возвращается (сторож, `sys.modules`, № 185). Реальная RV t⁺ не читается; ничего не пишется (класс № 145)."""
import pytest

import test_s18_al_h as H
import test_s18_al_world as T
import test_s18_al_world_seeds as S

GUARD = "G.install()     # первой строкой входа, до любого чтения parquet"
FEAT = '("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower())'
RVSET = 'x["rv"] = y'
M = {
    "foreign_features_am_for_all": ([(FEAT, '"data/regen/harj_struct/AM/feat_am.parquet"')], ["feat_own", "kinds_differ"]),
    "pi_not_frozen_depends_on_y": ([(RVSET, RVSET + '\n    x["pi"] = x["pi"].to_numpy(float) * (1.0 + 0.01 * (y > np.median(y)))')], ["lnf0"]),
    "guard_removed": ([(GUARD, "G.uninstall()")], ["guard_import"]),
    "rv_not_replaced_ones": ([(RVSET, 'x["rv"] = np.ones(N)')], ["feat_own", "layers_y"]),
    "am_walk_ctx_called": ([("    f = _feat(kind)\n", "    f = _feat(kind)\n    from models_v2.s18 import am_walk as _AWK\n    _AWK.ctx(kind)\n")], ["bomb", "scanner"]),
}


def run(check: str, mp):
    if check == "feat_own":
        return T.test_ctx_rv_is_y_labels_nan_features_are_own_file_bitwise("AMT")
    if check == "kinds_differ":
        return T.test_three_kinds_have_pairwise_different_features_control_of_strength()
    if check == "lnf0":
        return T.test_lnf0_independent_bitwise_equals_ctx_all_kinds_and_does_not_depend_on_y()
    if check == "guard_import":
        return T.test_importing_world_installs_guard_first_before_any_read()
    if check == "layers_y":
        return T.test_layers_receive_synthetic_y_not_file_rv(mp, "AM")
    if check == "bomb":
        return S.test_real_entry_points_are_never_called_by_ctx(mp)
    if check == "scanner":
        return S.test_al_sources_do_not_import_forbidden_entry_points()
    raise KeyError(check)


def fails(check: str, mp) -> bool:
    try:
        run(check, mp)
    except Exception:             # noqa: BLE001  (падение теста любого рода — мутант пойман; сборка мутанта уже прошла)
        return True
    return False


ALL = sorted({c for _, cs in M.values() for c in cs})


def test_honest_world_checks_pass(monkeypatch):
    for c in ALL:
        run(c, monkeypatch)


@pytest.mark.parametrize("name", sorted(M))
def test_al_m3_m7_world_mutants_are_caught(tmp_path, monkeypatch, name):
    edits, expected = M[name]
    with H.mutant("world", [(o, n, 1) for o, n in edits], tmp_path):
        got = {c: fails(c, monkeypatch) for c in ALL}
    assert all(got[c] for c in expected), (name, got)


def test_world_mutant_does_not_leak_into_process_state(tmp_path):
    before = H.real("world")
    with H.mutant("world", [(RVSET, 'x["rv"] = np.ones(N)', 1)], tmp_path) as m:
        assert H.real("world") is m and m is not before
    assert H.real("world") is before
