from types import SimpleNamespace
import numpy as np
from rank import ranks


def dummy():
    reset = np.arange(180)%21==0
    mask = np.ones((180,17),bool)
    close = np.repeat((100+np.arange(180))[:,None],17,axis=1).astype(float)
    return SimpleNamespace(reset=reset,ds=reset,row=np.arange(180)>130,fresh=mask.copy(),
        passed=mask.copy(),on=mask.copy(),seat=mask.copy(),close=close,
        start=np.maximum.accumulate(np.where(reset,np.arange(180),0)))


def test_ties():
    f = dummy()
    r,s = ranks(79,f)
    assert r['B'][147,:3].all() and r['B2'][147,-3:].all()
    f.close[147,4] = 10000.
    f.fresh[146,0] = False
    f.passed[146,1] = False
    r,s = ranks(79,f)
    for k in 'ABC':
        assert np.where(r[k][147])[0].tolist()==[2,3]
        assert s['ABC'.index(k),147,4]==s['ABC'.index(k),147,3]
