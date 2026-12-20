import ybase as y
from yinspect import pair
import numpy as np


def test_reject_without_start(monkeypatch):
    def fail():
        raise AssertionError('forbidden')
    monkeypatch.setattr(y.r,'load',fail)
    monkeypatch.setattr(y.series,'log_entries',lambda folder:[dict(event='STOP')])
    import pytest
    with pytest.raises(ValueError):
        y.panel(y.BASE/'0'/'00',0)


def test_timing_and_cash():
    from test_series import example
    from check_extra import compare
    raw = np.zeros(9*140)
    raw[54] = 2.
    known = np.zeros_like(raw)
    prices = example(140)
    a,b = (compare(76,(*prices,pay)) for pay in (raw,known))
    for k in 'ABC':
        np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(b[k],b[k+'2'])
        np.testing.assert_array_equal(a[k+'2'][:54],b[k+'2'][:54])
