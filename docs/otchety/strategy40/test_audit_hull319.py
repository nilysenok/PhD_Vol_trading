import numpy as np
import pytest
import audit_hull319 as proof


def test_overflow_safe():
    x=np.array([[-10**15,10**15],[10**15-1,-10**15-1]],dtype=np.int64)
    assert proof.exact(x,[0,1],[10**8]*2)==-(10**8)


def test_separated():
    x=np.array([[-5,1],[1,-3]],dtype=np.int64)*proof.SCALE
    rows,weights,worst=proof.separate(x)
    assert set(rows)=={0,1} and proof.exact(x,rows,weights)==worst<0


def test_open():
    x=np.array([[-2,2],[2,-2]],dtype=np.int64)*proof.SCALE
    assert proof.separate(x) is None
    assert proof.separate(np.zeros_like(x)) is None


def test_paired():
    x=np.array([[-5,1],[1,-3]],dtype=np.int64)*proof.SCALE
    m=np.repeat(x[:,None,:],40,axis=1)
    results=[]
    def emit(event,**fields):
        if event=='CERTIFICATE':
            results.append({j for j,h,w in fields['terms']})
    assert proof.certificates(m,20,emit)==20
    assert len(set.union(*results))==sum(map(len,results))


def test_tiny():
    quarter=np.arange(0,36,3)[None,:]
    row=dict(coverage=dict(h2=dict(series=[-1e-10]*36)),trading_delta_pp=dict(main=dict(h2=-3.6e-9)))
    assert proof.months(row,'h2',quarter)[0]>0
    with pytest.raises(ValueError):
        proof.exact(np.ones((2,2)),[0,1],[1,-1])
