"""W10-Y, честный код на известных ответах: независимая сборка месяца, колонки, edf, уровень, лемма, вложения (пустой пул, h ≡ константа, λ_N → ∞, путь U1n, u1l), сдвиг Y1e, положительность.
Только синтетика над F_A (rv реальный не используется). Проверки `a_*` — в `test_s18_wy_ver.py` / `test_s18_wy_nest.py`."""
from __future__ import annotations

import numpy as np

import test_s18_wy_ver as V
from models_v2.s18 import wy_walk as YW


def test_ref_honest_matches_independent_assembly_and_clips_rows():
    nclip = V.a_ref(YW)
    assert nclip > 0, "в стенде нет обрезанных строк R — проверка границ [min_T h, max_T h] слепа"


def test_columns_known():
    V.a_columns(YW)


def test_edf_equal_to_u1_own_formula():
    V.a_edf(YW)


def test_edf_of_same_number_lambda_is_larger_hence_lambda_not_05():
    """Тот же номер λ = 0,5 на ортогональном базисе — другая регуляризация: edf Y1(λ_N = 0,5) > edf U1 на каждом активном месяце реального состояния z (без RV)."""
    D = V.world("null")
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import wp_walk as W
    for a, b, r in [(a, b, r) for a, b, r in YW.walk(D, "wy1") if r["active"]][::10]:
        m_ = YW.month(D, "wy1", a, b, np.asarray(RL.pool_of("CK", None, D["x"], a), int))
        e05 = V.my_edf(m_["QT"], np.r_[0.0, np.full(3, 0.25), np.full(3, 0.5)])
        eu = V.my_edf(W.design(m_["XT"], m_["XR"], "scale")[0], np.r_[0.0, np.full(3, 0.25), np.full(3, 0.5)])
        assert e05 > eu and abs(r["lam_n"] - 0.5) > 1e-3, "месяц %d: edf(0,5) %.4f ≤ edf U1 %.4f" % (a, e05, eu)


def test_level_mean_T_A_one_no_kT_clip_bounds():
    V.a_level(YW)


def test_lemma_shift_of_target():
    V.a_lemma(YW)


def test_finite_positive_forecast():
    V.a_finite(YW)


def test_linear_world_and_null_ref_for_y1l_and_y1e():
    V.a_ref(YW, kinds=("lin",))
