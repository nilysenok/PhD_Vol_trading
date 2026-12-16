import numpy as np
import pytest
from models_v2.gl3v.gibrid.queue810 import data, joint, weak


def pair(q, end):
    q = np.array(q, float)
    s = np.arange(len(q))
    return data(q, np.ones_like(q), end*np.ones_like(q), s, np.broadcast_to(s[:,None]+3, q.shape))


@pytest.mark.parametrize('q,g,best', [(2,1,0), (.5,2,0), (2,4,1-np.log(2)), (4,2,2-np.log(2))])
def test_max(q, g, best):
    a = pair([[q]], g)
    assert a.measure()['best'] == pytest.approx(best, abs=1e-14)
    assert joint([a], 'V')['sign'] <= 0


def test_two_calendars():
    s = np.arange(2)
    a = data(np.array([[2., np.nan], [np.nan, 2.]]), np.ones((2,2)),
             np.full((2,2), 2.), s, np.full((2,2), 3))
    assert a.measure()['dv'] == 0 < a.measure()['ds']
    assert weak(np.array([-2., -1.]), s) == -3


def test_personal():
    a = pair([[4,.5], [4,.5], [np.nan,.5]], 2)
    assert a.restrict(0).w.sum() == pytest.approx(.5)
    assert a.restrict(1).w.sum() == pytest.approx(.5)
    assert joint([a]*3, 'I')['sign'] == -1
    assert joint([a]*3, 'V')['sign'] == 1
    assert joint([a, pair([[.5]], 2)], 'H')['sign'] == -1


@pytest.mark.parametrize('family', ['H','V','I'])
def test_joint(family):
    a = pair([[3., 1.2]]*4, 3.)
    r = joint([a]*3, family)
    assert r['actual'] >= r['lower'] > 0
    assert joint([pair([[1.1]], 1.)], family)['sign'] == 0
