"""S-B10-IMPL-2 (Ж-260), тестировщик: собственное состояние (W.G3) и PIT месяца (W.G4) для всех пяти видов — на боевых рядах, 3-й активный месяц (кэш прохода). Мутации — `test_s18_b10_walk_mut`."""
import pytest

import test_s18_b10_walk_h as K
import test_s18_b10_walk_h2 as K2


@pytest.mark.parametrize("var", K.VARS5)
def test_own_state_is_layers_over_issued_prefix_not_archive(var):
    assert K.state_problems(var) == []


@pytest.mark.parametrize("var", K.VARS5)
def test_pit_month_ignores_future_rv_features_and_filler(var):
    assert K2.pit_problems(var) == []
