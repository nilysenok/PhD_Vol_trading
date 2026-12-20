import numpy as np
import pytest

from audit_repeated220 import identical_policy, overnight


def trade(nights):
    row = np.zeros(1,dtype=[(k,'i8') for k in ('day','j','q','side','buy','sell','lot','net')]+
                   [('o','f8'),('x','f8'),('marks','f8',10),('future_net','i8',10)])
    row['q'] = row['side'] = row['lot'] = 1
    row['sell'] = 54*nights+8
    row['o'] = 100
    row['x'] = 110
    row['marks'][0,:nights] = 105
    return row


def test_s2_repeat_distinguishes_size_and_prices():
    a = trade(4)
    b = a.copy()
    b['q'] = 2
    b['net'] = 500
    assert identical_policy(a,b)==dict(n=1,same=0,larger=1,smaller=0,cents=500)
    for field in ('day','j','o','x','sell','buy','marks'):
        changed = b.copy()
        changed[field] += 1
        with pytest.raises(ValueError):
            identical_policy(a,changed)
    b['q'] = 1
    with pytest.raises(ValueError,match='same quantity'):
        identical_policy(a,b)


def test_s2_morning_matches_only_next_session_of_long_book():
    a,b,c = trade(5),trade(4),trade(1)
    b['day'] = 1
    c['j'] = 1
    c['net'] = -700
    assert overnight(np.concatenate([a,c]),b)==dict(shared=1,other=1,other_cents=-700)
    for field in ('day','j','sell','x','marks'):
        changed = b.copy()
        changed[field] += 1
        with pytest.raises(ValueError):
            overnight(a,changed)
