import numpy as np
import pytest

from audit_paid171 import bounds, sensitivity


@pytest.mark.parametrize('credit,low,high,result', [
    (.0009, 0, .002, 'denied'),
    (.004, .001, .002, 'kept'),
    (.002, .0015, .0015, 'lost'),
    (.002, 0, .0015, 'unresolved'),
    (.002, .001, .001, 'unresolved'),
])
def test_payout_bounds(credit, low, high, result):
    assert bounds(credit, low, high) == result


@pytest.mark.parametrize('low,high', [(-.1, 0), (.1, 0), (0, np.inf)])
def test_payout_invalid_bounds(low, high):
    with pytest.raises(ValueError, match='range'):
        bounds(.001, low, high)


def test_only_prior_sessions_and_same_stock_affect_permissions():
    raw = np.zeros((4, 17))
    raw[0, :2] = .0025
    reasons = np.zeros_like(raw, dtype=int)
    reasons[1:3, :2] = 1
    reasons[3, :2] = 2
    paid = np.zeros_like(raw)
    paid[1, 0] = .0008
    data = dict(main_reasons=reasons, main_G=raw*17/3, main_C=np.zeros_like(raw))
    assert sensitivity(data, paid, paid) == dict(
        kept=3, denied=2, lost=1, unresolved=0, touched_names=1)
    reasons[3, 0] = 1
    with pytest.raises(ValueError, match='original E'):
        sensitivity(data, paid, paid)
