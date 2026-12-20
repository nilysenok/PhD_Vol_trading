from turn85 import check,rules85,peer85
import numpy as np


def tape():
    o = np.ones((54,17))
    right = np.zeros_like(o,bool)
    right[:18,:3] = True
    right[18:36,1:4] = True
    right[36:,:3] = True
    g = dict(o=o,k=np.ones_like(right),right=right,month=np.arange(54)//18,end=np.arange(54)%9==8)
    above = np.zeros_like(right)
    above[40,0] = True
    m = np.zeros((6,17))
    m[2,3] = .02
    ok = np.ones_like(right)
    ok[26,0] = False
    return g,[(ok,above,m)]*2


def test_seats():
    g,stats = tape()
    for key in ('A','B','C','H'):
        a = check(key,g,(rules85,peer85),stats,(1,1))
        held = a[2].cumsum(0)
        assert np.all(held.sum(1)<=3)
        assert held[18,0]==int(key in ('A','H'))
        if key=='B':
            assert a[-1]>=1
        if key=='C':
            assert held[41,0]==0 and held[42,0]==1
        if key=='A':
            assert held[27,0]==0 and held[29,3]==1
    g['o'][18:23,0] = np.nan
    a = check('B',g,(rules85,peer85),stats,(1,1))
    held = a[2].cumsum(0)
    assert held[22,0] and not held[22,3] and held[23,3]
