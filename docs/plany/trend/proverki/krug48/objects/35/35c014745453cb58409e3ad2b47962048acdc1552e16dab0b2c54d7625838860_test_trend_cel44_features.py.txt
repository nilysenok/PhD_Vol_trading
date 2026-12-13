"""Independent card44 known answers; execution awaits root GO."""
from math import exp
import numpy as np
import pytest
from adapter44 import module
from oracle44 import giveback, tail_concentration

S = module('cel_sel44')


def answer(base, close, arm=2, retained=50, mult=None):
    base = np.asarray(base, bool)
    mult = np.ones(len(base)) if mult is None else np.asarray(mult, float)
    got = S.giveback_phase(base, mult, np.asarray(close, float), arm, retained)
    q, m, reasons = got
    assert np.asarray(q).shape == base.shape
    assert np.array_equal(q, giveback(close, base, arm, retained))
    assert np.array_equal(m, mult)
    assert reasons is not None
    return q


@pytest.mark.parametrize('arm', [2, 4])
@pytest.mark.parametrize('retain', [50, 75])
def test_giveback_exact_phase_oracle(arm, retain):
    base = [0, 1, 1, 1, 1, 1, 0, 1, 1, 1]
    close = [99, 100, 103, 102, 101.5, 120, 110, 100, 106, 102]
    answer(base, close, arm, retain)


def test_giveback_zero_mult_is_not_new_entry_or_anchor():
    answer([1]*7, [100, 103, 102, 101.5, 109, 110, 111],
           mult=[0, 0, .5, 1, 0, .5, 1])


def test_giveback_missing_seat_not_an_input_state():
    # The helper receives the signal phase, even when it has no selected seat.
    close = [100, 106, 102, 111, 112]
    q = answer([1]*5, close)
    assert list(q) == [1, 1, 0, 0, 0]
    assert not q[3]  # gaining a seat here must not re-open the stopped phase


def test_giveback_flat_does_not_arm_and_original_zero_resets():
    assert np.array_equal(answer([1]*7, [100]*7), np.ones(7))
    assert list(answer([1, 1, 1, 0, 1, 1], [100, 106, 102, 100, 100, 101])) == [1, 1, 0, 0, 1, 1]


@pytest.mark.parametrize('window', [63, 126])
def test_tail_rolling_values_equal_independent_sort(window):
    increments = [.002, -.001, -.003, .0, -.002, .004, -.006]
    close = [100.]
    for i in range(window+25):
        close.append(close[-1] * exp(increments[i % len(increments)]))
    actual = np.asarray(S.tail_concentration(np.array(close), window))
    assert actual.shape == (len(close),)
    assert np.isnan(actual[:window]).all()
    for i in range(window, len(close)):
        assert actual[i] == pytest.approx(tail_concentration(close[i-window:i+1]), abs=1e-12)


@pytest.mark.parametrize('window', [63, 126])
@pytest.mark.parametrize('loss_days, expected', [(3, 1.), (6, .5), (12, .25)])
def test_tail_equal_total_loss_differs_in_concentration(window, loss_days, expected):
    close = [100.]
    for i in range(window):
        close.append(close[-1] * exp(-.06/loss_days if i < loss_days else 0))
    assert S.tail_concentration(np.array(close), window)[-1] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize('window', [63, 126])
def test_tail_no_losses_is_zero_only_after_full_history(window):
    actual = S.tail_concentration(np.ones(window+2)*100, window)
    assert np.isnan(actual[:window]).all()
    assert list(actual[window:]) == [0., 0.]


@pytest.mark.parametrize('bad', [0., -1., np.nan, np.inf])
def test_giveback_rejects_bad_price(bad):
    with pytest.raises((ValueError, AssertionError)):
        S.giveback_phase(np.ones(3, bool), np.ones(3), np.array([100, bad, 101]), 2, 50)


@pytest.mark.parametrize('bad', [0., -1., np.nan, np.inf])
def test_tail_rejects_bad_price(bad):
    values = np.ones(128)*100
    values[70] = bad
    with pytest.raises((ValueError, AssertionError)):
        S.tail_concentration(values, 63)


def test_test_oracle_catches_lost_latch_mutation(monkeypatch):
    original = S.giveback_phase
    def mutant(base, mult, close, arm, retained):
        q, m, reasons = original(base, mult, close, arm, retained)
        q = q.copy()
        q[-1] = True
        return q, m, reasons
    monkeypatch.setattr(S, 'giveback_phase', mutant)
    with pytest.raises(AssertionError):
        answer([1]*5, [100, 106, 102, 111, 112])


def test_test_oracle_catches_one_bar_early_exit_mutation(monkeypatch):
    original = S.giveback_phase
    def mutant(base, mult, close, arm, retained):
        q, m, reasons = original(base, mult, close, arm, retained)
        return np.r_[q[1:], False], m, reasons
    monkeypatch.setattr(S, 'giveback_phase', mutant)
    with pytest.raises(AssertionError):
        answer([1]*5, [100, 106, 104, 102, 111])


def test_test_oracle_catches_wrong_tail_numerator_mutation(monkeypatch):
    monkeypatch.setattr(S, 'tail_concentration', lambda c, w: np.zeros(len(c)))
    with pytest.raises(AssertionError):
        test_tail_equal_total_loss_differs_in_concentration(63, 3, 1.)
