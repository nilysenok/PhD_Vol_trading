import pytest
from models_v2.gl3v.gibrid.planki_g004 import GOAL, BEST, KEYS, flags, indexed

P = (.009, .0005, .001)
D = (1, 1, 1)


def test_inclusive_loss_strict_p_and_rank():
    assert flags(GOAL, P, D)['level3']
    assert not flags(BEST, P, D)['level0']
    assert not flags(GOAL, (.01, .001, .001), D)['level2']
    assert not flags(GOAL, P, (1, -1, 1))['level2']
    assert flags((.3, .6, .7, .2, .2, .3), P, D)['level1']


def test_unrounded():
    scores = (.292000001, *GOAL[1:])
    assert flags(scores, P, D)['targets'] == 5
    assert not flags(scores, P, D)['level3']
    with pytest.raises(ValueError):
        flags(scores, (float('nan'), .01, .001), D)


def test_no_mixing():
    rows = [dict(pravilo='A', period=s, h=h) for s, h in KEYS]
    with pytest.raises(ValueError):
        indexed(rows + rows[:1], 'A', KEYS)
    rows[-1]['pravilo'] = 'B'
    with pytest.raises(ValueError):
        indexed(rows, 'A', KEYS)
