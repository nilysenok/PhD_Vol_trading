"""AC-CORE-T, тестировщик: мутанты `ac_world` (S_AC_SPEC разд. 9: AC-M1, M2, M3, M8, M9, M16, M17, M18, M21, M23; GATES_AC W.G1–W.G3).
Мутант — копия `ac_world.py` в tmp_path (путь в `AC_MUT_DIR`) с точечной заменой (число вхождений проверяется: промах замены — ошибка теста, не «пойманный» мутант), подключённая вместо боевого модуля;
на нём независимые проверки `test_s18_ac_world_chk.chk_*` обязаны упасть (любое исключение, в т. ч. отказ `SystemExit` «Пикар не сошёлся»). Состояние процесса возвращается (сторож, sys.modules; № 43/52/110/185).
Медленные (каждый мутант заново генерирует истину, 10–60 с) — под `AC_SLOW=1`. Реальная RV t⁺ не читается; проверочный набор не генерируется; ничего не пишется."""
import pytest

import s18_ac_world_helpers as H
import test_s18_ac_world_chk as K

slow = pytest.mark.skipif(not H.SLOW, reason="AC_SLOW=1")
STOP = "if (fn == f).all():"
CTX = 'c = AL.ctx(kind, gen["Y"])'
RVSET = 'x["rv"] = np.asarray(y, float)'
M = {
    "m1a_archive_pi_beta_as_AL": ([('fn = L["F"].to_numpy(float)', 'fn = np.exp(AL.lnF_star("mem"))')], ["fixed", "seq"]),
    "m1b_picard_cut_k3": ([(STOP, "if k >= 3:")], ["fixed"]),
    "m1c_m16_tolerance_stop_oracle_not_zero": ([(STOP, "if np.allclose(fn, f, rtol=1e-6, atol=0):")], ["fixed", "e0"]),
    "m2a_y_of_next_pair_in_state": ([("L = layers_of(f * z, c)", "L = layers_of(np.r_[f[1:], f[-1]] * np.r_[z[1:], z[-1]], c)")], ["fixed", "pit"]),
    "m2b_pool_closed_plus_one": ([(RVSET, RVSET + '\n    x["t_plus"] = x["d"]')], ["fixed", "pit"]),
    "m2c_z_smoothed_with_next_day_converges": ([("z = np.asarray(z, float)\n    f = ", "z = np.asarray(z, float)\n    z = 0.5 * (z + np.r_[z[1:], z[-1]])\n    f = ")], ["pit", "seq"]),
    "m27_weak_noise_stress": ([('"weak": ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "cal")', '"weak": ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "stress")')], ["scen", "z"]),
    "m27_z_seed_with_extra_element": ([("np.random.SeedSequence([*SEEDS[name], int(r)])", "np.random.SeedSequence([*SEEDS[name], int(r), 5])")], ["z"]),
    "m27_z_scenario_argument_in_signature": ([("def z_of(name: str, r: int, kind: str = \"cal\")", "def z_of(name: str, r: int, kind: str = \"cal\", scen: str = \"\")")], ["z"]),
    "m8_level0_y_of_next_pair": ([('L = layers_of(y, AL.window()[0]["C"].to_numpy(float))', 'y = np.asarray(y, float)\n    L = layers_of(np.r_[y[1:], y[-1]], AL.window()[0]["C"].to_numpy(float))')], ["level0", "nest"]),
    "m17_level0_is_archive_pi_beta": ([('return _lv(L["pi"].to_numpy(float), L["beta_gap"].to_numpy(float), L["refit_date"].to_numpy())', 'return RL.level_arrays("CK", x=AL.window()[0], w5=AL.window()[2])')], ["level0", "nest"]),
    "m3_level_a_layers_recomputed_by_y": ([("lv = level_frozen(gen)", 'Lr = layers_of(gen["Y"], c)\n    lv = _lv(Lr["pi"].to_numpy(float), Lr["beta_gap"].to_numpy(float), Lr["refit_date"].to_numpy())')], ["frozen"]),
    "m23_ctx_on_rv_ones": ([(CTX, "c = AL.ctx(kind, np.ones(N))")], ["ctx"]),
    "m21_ctx_other_z": ([(CTX, 'c = AL.ctx(kind, gen["F"] * z_of("tune", 1, "cal"))')], ["ctx"]),
    "m21_generate_returns_other_z": ([('z=z, pi=L["pi"]', 'z=z[::-1].copy(), pi=L["pi"]')], ["fixed"]),
    "m9_guard_removed": ([("G.install()     # первой строкой входа, до любого чтения parquet", "G.uninstall()")], ["scan"]),
    "m9_m18_ctx_calls_am_walk": ([(CTX, "from models_v2.s18 import am_walk as _AW\n    _AW.ctx(kind)\n    " + CTX)], ["scan", "bomb"]),
}


def run(check: str, w, mp):
    if check == "fixed":
        return K.chk_fixed(w)
    if check == "seq":
        return K.chk_seq(w)
    if check == "pit":
        return K.chk_pit(w)
    if check == "level0":
        return K.chk_level0(w)
    if check == "frozen":
        return K.chk_frozen(w)
    if check == "nest":
        return K.chk_nest(w)
    if check == "e0":
        return K.chk_e0(w)
    if check == "ctx":
        return K.chk_ctx(w, "AM")
    if check == "scan":
        return K.chk_scan(w)
    if check == "bomb":
        return K.chk_bomb(w, mp)
    raise KeyError(check)


def fails(check: str, w, mp) -> bool:
    try:
        run(check, w, mp)
    except (Exception, SystemExit):            # падение любого рода — мутант пойман; сборка мутанта уже прошла в `mutant`
        return True
    return False


@pytest.fixture(autouse=True)
def _restore():
    yield
    H.restore()


@slow
@pytest.mark.parametrize("name", sorted(M))
def test_ac_core_mutants_are_caught(tmp_path, monkeypatch, name):
    edits, expected = M[name]
    with H.mutant([(o, n, 1) for o, n in edits], tmp_path) as w:
        got = {c: fails(c, w, monkeypatch) for c in expected}
    assert all(got.values()), (name, got)


def test_mutant_edits_hit_exactly_one_place_in_the_real_source():
    src = H.real_source()
    for name, (edits, _) in M.items():
        for old, _new in edits:
            assert src.count(old) == 1, (name, old)


def test_mutant_machinery_does_not_leak_into_process_state(tmp_path):
    import sys
    import pandas as pd
    before, read = H.real(), pd.read_parquet
    with H.mutant([(STOP, "if k >= 3:", 1)], tmp_path) as m:
        assert H.real() is m and m is not before and sys.modules["models_v2.s18.ac_world"] is m
    assert H.real() is before and pd.read_parquet is not None
    H.restore()
    assert pd.read_parquet is H.ORIG_READ or pd.read_parquet is read


def test_honest_module_passes_every_mutant_check_on_cheap_ones(monkeypatch):
    w = H.real()
    for c in ("level0", "frozen", "ctx", "scan", "bomb"):
        run(c, w, monkeypatch)
