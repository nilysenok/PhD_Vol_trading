"""AC-CORE-T, тестировщик: мир AC (S_AC_SPEC разд. 3–5, 9; GATES_AC W.G1–W.G3), честный модуль `ac_world` обязан пройти независимые проверки `test_s18_ac_world_chk.chk_*`.
Известный ответ: неподвижная точка (побитно), Пикар = прямая генерация «день за днём», PIT, L⁰ и заморозка уровня А, вложение Б (побитно) и А (≤ 1e-12), ctx ряда, сиды, отказ проверочного набора.
Медленное (все четыре сценария, 6 дат PIT × 2 порчи) — под `AC_SLOW=1`. Реальная RV t⁺ не читается (сторож); проверочный набор не генерируется; ничего не пишется (класс № 145)."""
import numpy as np
import pytest

import s18_ac_world_helpers as H
import test_s18_ac_world_chk as K
import test_s18_ac_world_chk2 as K2

slow = pytest.mark.skipif(not H.SLOW, reason="AC_SLOW=1")


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def W():
    return H.real()


def test_scenarios_and_seeds_declared_in_spec():
    K2.chk_scen(W())


def test_z_of_has_no_scenario_argument_and_weak_shares_z_ac_m27():
    K2.chk_z(W())


def test_f_d_does_not_depend_on_stub_or_own_y_zh272_cheap():
    K2.chk_stub(W(), "mem", days=(0, 130, 400))


@pytest.mark.parametrize("scen", sorted(H.THETA))
def test_c_star_is_cfg8_times_am_memory_bitwise(scen):
    c = W().c_star(scen)
    assert np.array_equal(c, H.c_star(scen)) and (c > 0).all()
    if scen == "null":
        assert np.array_equal(c, H.window()[0]["C"].to_numpy(float))
    else:
        assert not np.array_equal(c, H.window()[0]["C"].to_numpy(float))


@pytest.mark.parametrize("kind", ["cal", "stress"])
def test_z_of_tune_is_the_declared_seed_and_logged(kind):
    w = W()
    n0 = len(w.CALLS)
    for r in (0, 3):
        assert np.array_equal(w.z_of("tune", r, kind), H.z_tune(r, kind))
    assert w.CALLS[n0:] == [("tune", 0, kind), ("tune", 3, kind)]
    assert not np.array_equal(w.z_of("tune", 0, kind), w.z_of("tune", 1, kind))


def test_stub_check_is_sensitive_to_leaking_layers_known_answer():
    """Чувствительность проверки Ж-272: слои, где пара d закрыта уже в день d (t⁺ := d, мутация «в F_d использован Y_d»), зависят и от заглушки, и от Y_d, — проверка это видит."""
    g, c = K.gen(W()), H.c_star("mem")
    x0, gap, _ = H.window()
    xl = x0.copy()
    xl["t_plus"] = xl["d"]
    leaky = lambda y, cc: H.layers(y, cc, x=xl, gap=gap)
    for d in (130, 400):
        a, b = (H.f_day(leaky, c, g["Y"], d, s) for s in (1.0, 7.0))
        assert a != b and H.f_day(leaky, c, g["Y"], d, 1.0, own=g["Y"][d]) != a, d


def test_valid_set_refused_without_flag_and_never_generated_here():
    w = W()
    n0 = len(w.CALLS)
    for r in (0, 5):
        with pytest.raises(SystemExit):
            w.z_of("valid", r, "cal")
    with pytest.raises(SystemExit):
        w.z_of("valid", 0)
    assert len(w.CALLS) == n0 and not [c for c in w.CALLS if c[0] != "tune"]
    with pytest.raises(SystemExit):
        w.z_of("nope", 0, "cal")


def test_g1_fixed_point_bitwise_mem():
    K.chk_fixed(W(), "mem")


def test_sequential_generation_equals_picard_first_300_dates():
    """Ж-271 п. 3: последовательность против Пикара (независимый оракул, префиксы окна; будущие Y — мусор)."""
    K.chk_seq(W(), "mem", 300)


def test_g1_pit_future_z_does_not_change_past():
    K.chk_pit(W(), "mem", pos=(450,), hows=("x7",))


def test_level0_is_layers_over_cfg8_and_pit():
    K.chk_level0(W())


def test_level_frozen_and_f_a_frozen_pi_beta():
    K.chk_frozen(W())


def test_g2_nest_b_bitwise_a_1e12_mem():
    K.chk_nest(W(), "mem")


def test_oracle_e_zero_exactly():
    K.chk_e0(W(), "mem")


@pytest.mark.parametrize("kind", K.KINDS)
def test_g3_ctx_rv_is_y_own_features(kind):
    K.chk_ctx(W(), kind)


def test_g3_kinds_differ_and_scan_and_bomb(monkeypatch):
    w = W()
    K.chk_kinds_differ(w)
    K.chk_scan(w)
    K.chk_bomb(w, monkeypatch)


def test_ctx_rejects_unknown_level_and_kind():
    w = W()
    g = K.gen(w)
    with pytest.raises(SystemExit):
        w.ctx("AM", "C", g)
    with pytest.raises(SystemExit):
        w.ctx("XX", "B", g)


@slow
@pytest.mark.parametrize("scen", ["int", "null", "rob", "weak"])
def test_slow_fixed_nest_sequential_other_scenarios(scen):
    K.chk_fixed(W(), scen)
    K.chk_nest(W(), scen)
    K.chk_e0(W(), scen)
    K.chk_seq(W(), scen, 300)


@slow
@pytest.mark.parametrize("scen", ["int", "null"])
def test_slow_zh272_full_sequential_equals_picard_all_2198_dates(scen):
    """Ж-272 (ADD разд. 5): S-int′ и S-null′, r = 0 — F^seq == F* (Пикар) побитно на всех 2198 датах (префиксы окна: слои физически не видят строки ≥ d)."""
    K.chk_seq(W(), scen, H.N)


@slow
@pytest.mark.parametrize("scen", ["int", "null"])
def test_slow_zh272_stub_and_own_y_independence_early_and_first_active_months(scen):
    d = H.window()[0]["d"].to_numpy()
    a = int(np.flatnonzero(d >= np.datetime64("2020-08-03"))[0])          # первый активный день (n_pool ≥ 630)
    K2.chk_stub(W(), scen, days=(0, 20, 100, a, a + 10, a + 30, a + 62), stubs=(1.0, 7.0))


@slow
def test_slow_pit_six_dates_two_corruptions_int():
    d = H.window()[0]["d"]
    pos = tuple(int(np.flatnonzero(d.to_numpy() >= np.datetime64(t))[0]) for t in ("2018-11-01", "2019-06-03", "2020-08-03", "2022-03-01", "2024-05-06", "2025-08-01"))
    K.chk_pit(W(), "int", pos=pos, hows=("x7", "perm"))
