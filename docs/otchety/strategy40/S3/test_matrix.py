import numpy as np
from matrix import positions


def test_observed_exposure():
    state = np.zeros((9,17),bool)
    state[4:,5] = True
    obs = np.ones_like(state)
    obs[1,5] = False
    assert np.isclose(positions(state,obs)[0,5], 5/8*17/3)
    obs[1,5], obs[4,5] = True, False
    assert np.isclose(positions(state,obs)[0,5], 4/8*17/3)
