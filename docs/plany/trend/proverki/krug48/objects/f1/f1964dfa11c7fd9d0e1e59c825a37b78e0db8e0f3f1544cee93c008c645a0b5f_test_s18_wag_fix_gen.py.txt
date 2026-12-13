"""W12-AG `wag-pos-fix-1`, тестировщик, условия владельца (1) и (2): генерация причинна; условная истина — неподвижная точка рабочей рекурсии (`AUDIT_ADMIT.md` разд. 7; `S_AC_SPEC.md` разд. 3).
Известные ответы: Y = F*·Z побитно; 𝓛(Y, C*).F ≡ F* побитно, Пикар ≤ 400; порча Z/Y пар t⁺ > D не меняет F*, π*, β* дней ≤ D (и уровень мира F⁰_w, π⁰_w); прежняя истина F⁰·e^{π⁰ΔH*} (архивные π⁰, β⁰) — не неподвижная точка.
Seeds 98000/98001. Быстрые (≈ 15–60 с на проверку); ничего не пишется; реальная RV не читается."""
import numpy as np
import pytest

import test_s18_wag_fix_chk as C1
import test_s18_wag_fix_common as H


@pytest.fixture(scope="module")
def w():
    return H.real()


def test_truth_is_fixed_point_of_working_recursion_bitwise(w):
    C1.chk_fixed(w)


def test_picard_stops_before_kmax_and_refuses_when_cut(w):
    g = H.honest_gen()
    assert 2 <= g["iters"] < w.KMAX
    with pytest.raises(SystemExit):
        w.generate(w.c_star("pos"), w.z_of(H.SEED), kmax=3)


def test_c_star_equals_independent_cr_times_exp_dh_and_pos_differs_from_cr(w):
    c = w.c_star("pos")
    assert np.array_equal(c, H.c_star_ind()) and (c > 0).all()
    assert not np.array_equal(c, H.frame0()["CR"])
    assert np.array_equal(w.c_star("null"), H.frame0()["CR"])


def test_old_truth_archive_pi_beta_is_not_a_fixed_point(w):
    """Прежняя истина (AC-M1): F⁰·e^{π⁰ΔH*} с архивными π⁰, β⁰ — не неподвижная точка: слои на Y = F_old·Z дают другой F почти на всех датах."""
    from models_v2.s18 import wag_syn as SY
    c, z = H.c_star_ind(), w.z_of(H.SEED)
    f_old = SY.oracle(H.frame0(), SY.A_POS)
    nd = int((H.lay_ind(f_old * z, c)["F"].to_numpy(float) != f_old).sum())
    assert nd > 2000, nd


def test_world_is_not_trivial_f_star_differs_from_base_and_active_gap_positive(w):
    g = H.honest_gen()
    a = np.asarray(H.frame0()["d"] >= H.ACT0)
    fe = H.lay_ind(g["Y"], H.frame0()["CR"])["F"].to_numpy(float)
    assert not np.array_equal(fe, g["F"])
    assert H.qlike_ind(g["Y"][a], fe[a]) - H.qlike_ind(g["Y"][a], g["F"][a]) > 0


slow = pytest.mark.skipif(not H.SLOW, reason="WAG_FIX_SLOW=1")


def test_future_noise_does_not_change_past_f_pi_beta_bitwise(w):
    C1.chk_pit(w, 1000, "x7")


@slow
def test_future_noise_permuted_does_not_change_past_bitwise(w):
    C1.chk_pit(w, 1000, "perm")


@slow
def test_future_noise_second_date_late_in_sample(w):
    C1.chk_pit(w, 1800, "x7")


def test_world_level_f0_pi0_beta0_do_not_see_future_targets(w):
    C1.chk_level_pit(w)


def test_one_y_f_star_times_z_bitwise(w):
    g = H.honest_gen()
    assert np.array_equal(g["Y"], g["F"] * g["z"])
    assert np.array_equal(g["z"], w.z_of(H.SEED)) and np.array_equal(g["z"], np.exp(-0.125 + 0.5 * np.random.default_rng(H.SEED).standard_normal(len(g["z"]))))


@slow
def test_null_world_f_star_equals_base_bitwise_after_picard(w):
    """Нулевой согласованный мир (C* = C_R): F* ≡ F_e побитно (A-B8L′ опирается на это)."""
    c = H.frame0()["CR"]
    g = w.generate(c, w.z_of(H.SEED2))
    assert np.array_equal(H.lay_ind(g["Y"], c)["F"].to_numpy(float), g["F"])
    assert np.array_equal(w.lay(g["Y"], c)["F"].to_numpy(float), g["F"])
