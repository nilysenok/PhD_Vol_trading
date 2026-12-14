"""Exhaustive five-date synthetic calendars for C127."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from bound127_author import paper


def test_all_short_paths():
    for x in product([-1.,0.,1.],repeat=5):
        a = np.array(x)
        for mask in product([False,True],repeat=5):
            buy = np.array(mask)
            r = paper(a,buy,np.ones(5,dtype=bool))
            expected = max(-sum(x[i:j]) for i in range(1,6) for j in range(i,6) if not any(mask[i:j]))
            assert expected==r['bound']
            assert r['fixable']==sum(k and v<=0 for k,v in zip(mask,x))
            changed = a+3*buy
            assert paper(changed,buy,np.ones(5,dtype=bool))['dd']>=expected


def test_inactive_and_first_date():
    a = np.array([-5.,0.,-2.,1.])
    r = paper(a,np.array([False,True,False,False]),np.array([False,False,True,True]))
    assert r==dict(active=2,entries=1,positive=1,fixable=0,bound=2.,dd=2.)
