"""S-B10-IMPL-1 (Ж-260), тестировщик: `b10_layers` — Н5, Н7, ветка при b = 0, β по gap, PIT-префикс на боевых рядах (только чтение). Автор кода тесты не менял."""
import numpy as np

from models_v2.s18 import b10_layers as BL
import test_s18_b10_layers_h as H


def test_n5_layers_b_zero_equals_cm_layers_bitwise_three_c():
    assert H.nest_problems(BL) == []


def test_n7_b_is_not_in_recursion():
    assert H.recursion_problems(BL) == []


def test_calib_branch_known_answer_and_39_dates():
    assert H.calib_problems(BL) == []


def test_state_is_own_state_and_beta_only_on_gap_days():
    assert H.state_problems(BL) == []


def test_pit_prefix_not_changed_by_c_b_rv_after_d():
    assert H.pit_problems(BL) == []


def test_layers_columns_per_spec():
    x, gap = H.inputs()
    lay = BL.layers(x, H.c_of("cfg8"), gap, np.zeros(2) + np.zeros((len(x), 2)))
    assert list(lay.columns[:10]) == ["d", "t_plus", "rv", "C", "pi_base", "pi", "X1", "F", "beta_gap", "refit_date"] and len(lay) == 2198
