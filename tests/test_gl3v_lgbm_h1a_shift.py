"""В2-H1A: контроль (е) — циклический сдвиг признаков внутри бумаги. Мутанты: лаг 0, сдвиг через границу бумаги, неодинаковый лаг столбцов."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import shift


def _pr():
    return pd.DataFrame({"ticker": ["A"] * 6 + ["B"] * 5,
                         "date": list(pd.bdate_range("2019-01-01", periods=6)) + list(pd.bdate_range("2019-01-01", periods=5))})


def test_known_answer_cyclic_within_ticker():
    Z = np.arange(11, dtype=float)[:, None]
    S = shift.cyclic_shift(_pr(), Z, 2)
    assert S[:6, 0].tolist() == [4, 5, 0, 1, 2, 3] and S[6:, 0].tolist() == [9, 10, 6, 7, 8]
    assert shift.problems(_pr(), Z, S, 2) == []


def test_all_columns_get_the_same_lag():
    Z = np.column_stack([np.arange(11.0), 100 + np.arange(11.0)])
    S = shift.cyclic_shift(_pr(), Z, 3)
    assert np.array_equal(S[:, 1] - 100, S[:, 0])


def test_lag_zero_is_refused_and_mutant_caught():
    Z = np.arange(11, dtype=float)[:, None]
    with pytest.raises(ValueError):
        shift.cyclic_shift(_pr(), Z, 0)
    with pytest.raises(ValueError):
        shift.cyclic_shift(_pr(), Z, 30)  # кратен 6 (бумага A) — сдвиг ничего не меняет
    assert shift.problems(_pr(), Z, Z.copy(), 0)  # мутант: контроль без сдвига (лаг 0) ловится


def test_roll_over_all_rows_mutant_caught():
    Z = np.arange(11, dtype=float)[:, None]
    assert shift.problems(_pr(), Z, np.roll(Z, 2, axis=0), 2)  # перенос через границу бумаги


def test_nan_pattern_moves_with_values():
    Z = np.arange(11, dtype=float)[:, None]
    Z[1] = np.nan
    S = shift.cyclic_shift(_pr(), Z, 1)
    assert np.isnan(S[2, 0]) and not np.isnan(S[1, 0])
    assert shift.problems(_pr(), Z, S, 1) == []


def test_lags_declared_in_advance():
    lg = shift.lags()
    assert lg == shift.lags() and len(lg) == 20 and lg[0] == 252 and len(set(lg)) == 20
    assert 0 not in lg and min(lg) >= 22 and max(lg) <= 1500


def test_unsorted_rows_refused():
    pr = _pr()
    pr = pr.iloc[[1, 0] + list(range(2, 11))].reset_index(drop=True)
    with pytest.raises(ValueError):
        shift.cyclic_shift(pr, np.zeros((11, 1)), 2)
