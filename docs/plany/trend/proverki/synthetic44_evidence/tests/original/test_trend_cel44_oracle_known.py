"""Known answers registered before reading implementation44; not run yet."""
from math import exp, log
import pytest
from oracle44 import (giveback, tail_concentration, previous_tail,
                      phase_admission, percentile_mean, ranked_ids,
                      s50, scalar_execution)


def test_giveback_known_latched_and_new_phase():
    c = [100, 103, 102, 101.5, 110, 108, 100, 106, 102]
    b = [1, 1, 1, 1, 1, 0, 1, 1, 1]
    assert giveback(c, b, 2, 50) == [1, 1, 1, 0, 0, 0, 1, 1, 0]
    assert giveback(c, b, 2, 75) == [1, 1, 0, 0, 0, 0, 1, 1, 0]
    assert giveback(c[:4], b[:4], 4, 50) == [1, 1, 1, 1]


def test_giveback_flat_never_arms():
    assert giveback([100]*6, [1]*6, 2, 50) == [1]*6


def test_concentration_equal_loss_distribution_changes_shape_not_sum():
    def tape(n):
        return [100 * exp(-.06 * i / n) for i in range(n+1)]
    assert tail_concentration(tape(3)) == pytest.approx(1.)
    assert tail_concentration(tape(6)) == pytest.approx(.5)
    assert tail_concentration(tape(12)) == pytest.approx(.25)
    assert tail_concentration([100, 101, 101, 102]) == 0.


def test_previous_tail_whole_own_window_and_current_day_ignored():
    dates = [1, 2, 4, 5, 8, 9]
    c = [100, 99, 98, 97, 96, 1]
    assert previous_tail(c, dates, 9, 4) == pytest.approx(tail_concentration(c[:5]))
    assert previous_tail(c, dates, 8, 4) is None
    c[-1] = 100000
    assert previous_tail(c, dates, 9, 4) == pytest.approx(tail_concentration(c[:5]))


@pytest.mark.parametrize('bad', [0., -1., float('nan'), float('inf')])
def test_bad_prices_are_errors(bad):
    with pytest.raises(ValueError):
        tail_concentration([100, bad, 101])


def test_phase_admission_does_not_turn_on_midphase():
    assert phase_admission([0, 1, 1, 1, 0, 1], range(6),
                           {1: False, 2: True, 3: True, 5: True}) == [0, 0, 0, 0, 0, 1]


def test_mean_places_known_ties_and_missing():
    assert percentile_mean([1, 2, 3], [3, 2, 1]) == [.5, .5, .5]
    assert ranked_ids([.5, .5, .1]) == [0, 1, 2]
    assert percentile_mean([1, 1, float('-inf')], [2, 2, 3])[:2] == [.5, .5]


def test_s50_known_weights_and_real_extra_names():
    assert s50([1, 0], [1, 1]) == [.5, 0.]
    assert s50([1, 1], [1, .5]) == [.5, .25]
    assert s50([1]*5, [1]*5) == [.2]*5
    assert s50([0]*5, [1]*5) == [0.]*5


def test_money_dividend_holder_cost_gap_known():
    r = scalar_execution([100, 100, 90, 91], [100, 100, 90, 90],
                         [1, 1, 0, 0], [0, 0, 8.7, 0])
    assert r['g_close'][2] == pytest.approx(log(.987))
    assert r['g_next'][2] == pytest.approx(log(.987))
    assert r['g_next'][3] == 0.
    assert r['cost'] == [0., .0005, 0., .0005]
    assert r['entries'] == [0., 1, 0., 0.]
