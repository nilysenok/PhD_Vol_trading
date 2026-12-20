from y4 import MAP
from ybase import CANDIDATES
from yscore import size
import numpy as np
from test_s3_116 import tape
from s3rating import rank


def test_search():
    assert CANDIDATES[4]=='AB' and MAP[4]['A']=='138A' and MAP[4]['B']=='139A'
    assert 'C' not in MAP[4] and size(4)==11


def test_announcement_date():
    g,f = tape(140)
    f.on = g['k'][8::9]
    f.passed = np.ones_like(f.on)
    f.seat = np.zeros_like(f.on)
    f.start = np.arange(len(f.ds))//5*5
    for i in np.flatnonzero(f.reset&f.row):
        f.seat[i,np.argsort(-f.hh[i-1])[:3]] = True
    f.seat = f.seat[f.start]
    for n in (138,139):
        x = rank(n,f,g)
        change = dict(g,div=g['div'].copy())
        change['div'][900:,:] = 100
        y = rank(n,f,change)
        for old,new in zip(x[:2],y[:2]):
            for k in old:
                np.testing.assert_array_equal(old[k][:101],new[k][:101])
