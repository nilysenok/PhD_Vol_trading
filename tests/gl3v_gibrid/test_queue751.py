from fractions import Fraction
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue751 as f,queue750 as z


def test_price():
    for lo,hi in [(2,3),(10**46,10**48)]:
        for p in (.01,.8,.2):
            k=f.price(lo,hi,p)
            assert k==float(Fraction(hi-lo,1)/(lo+Fraction(p)*(hi-lo)))
            assert k==f.price(32*lo,32*hi,p)
            for P in [0.,p,.6,1.]:
                assert abs(1+(P-p)*k-((1-P)*lo+P*hi)/((1-p)*lo+p*hi))<1.e-12
    assert f.price(0,2,.1)==f.price(5,5,.2)==f.price(1,2,0.)==0.
    with pytest.raises(ValueError):
        f.price(5,3,.2)


def test_ties():
    assert f.even(5,2)==2 and f.even(7,2)==4
    dist=f.distribution([7,5],[2,2])
    assert f.moments(dist,22,1)==f.moments(dist,33,1)==(25*10**31,35*10**31)


def test_gain():
    xp=np.ones((3,2))
    y=np.array([[.2,1.1],[2.,5.],[0.,3.]])
    date=np.arange(6).reshape(3,2)
    for value in (0.,.01,-.2,2.):
        b=np.full_like(xp,value)
        row=next(f.effects(y,date,xp,{'T':b}))
        truth=np.mean([(a[a>0]*value/(1+value)-np.log1p(value)).mean() for a in y.T])
        assert abs(row['gain']-truth)<1.e-13 and row['cost']>=0.
        assert np.all(f.forecast(xp,b)==1+value)
    with pytest.raises(ValueError):
        f.forecast(xp,-1.)


def test_mask():
    s=np.arange(30)
    raw=np.full((30,10),22)
    history=(s,s+5,np.zeros(30,int),raw,np.where((s%3==0)[:,None],4,1))
    today=np.full((5,17,10),22)
    tape=dict.fromkeys(s,44)
    mid=np.full((5,17),.25)
    def calc(a):
        use=z.eligible(z.classify(history,'R',a,tape,36))
        return f.slopes(history,'R',a,tape,36,use,mid[:len(a)])[0]
    k=calc(today)
    assert (k[:,0,0]==1.).all() and (k[:,0,1:]==3/1.75).all()
    assert not k[:,1:].any()
    today[2:]*=4
    np.testing.assert_array_equal(k[:2],calc(today)[:2])
    np.testing.assert_array_equal(k[:2],calc(today[:2]))
    with pytest.raises(ValueError):
        f.slopes(history,'R',today,tape,34,np.ones((5,17),bool),mid)


def test_empty():
    assert f.moments(f.distribution([],[]),22,1)==(0,0)
    assert f.price(2,3,1.)==0.
