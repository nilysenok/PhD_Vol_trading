import numpy as np
import pandas as pd


def panel():
    c = np.ones((150,17))*100
    c[-1] = 80
    c[-5:,0] = 90
    c[-5:,1:4] = 100
    c[-127,3] = 125
    old = np.zeros_like(c,bool)
    old[-1,:3] = True
    h = c/pd.DataFrame(c).rolling(126).max().to_numpy()
    return dict(c=c,right=old,hh=h,fresh=np.ones_like(old,bool))


def test_drop():
    from s3rating import matched
    d = panel()
    z = matched(141,d)
    assert z['C'][0] and z['A'][0] and z['B'][0]
    d['c'][-127,3] = 100
    d['hh'][-5:,3] = 1
    w = matched(141,d)
    assert not w['C'][0] and not w['A'][0] and not w['B'][0]


def test_missing():
    from s3rating import matched
    d = panel()
    d['fresh'][-3,0] = False
    d['hh'][-2,3] = .95
    z = matched(141,d)
    assert z['A'][0] and not z['B'][0] and z['C'][0]
