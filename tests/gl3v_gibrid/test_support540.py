import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug540_542 as m


def example():
    return np.array([5,1,2,2,2,2,5,2,0,1,3,4,0,1,2,3])


def test_support_is_only_one_step():
    z = example()
    n = m.counts(z,6)
    s,w,p = m.laws(z,n,np.zeros_like(n))
    assert s[1,1]==0 and (s@s)[1,1]>0 and s[1,0]>0
    np.testing.assert_array_equal(s,p)
    for row in range(6):
        prior = (n.sum(0)+1)*m.ALLOWED[row]
        np.testing.assert_allclose(s[row]*(n[row].sum()+22)-n[row],
                                   22*prior/prior.sum(),atol=1.e-14)
    with pytest.raises(ValueError):
        m.laws(z,n+np.eye(6,dtype=int),n)


def test_age_and_joint_propagation():
    z = example()
    np.testing.assert_array_equal(m.age(z),[5,1,2,6,6,6,5,2,0,1,3,4,0,1,2,3])
    n = m.counts(z,6)
    law = m.laws(z,n,n)
    s,w,p = law
    assert w[1,6]==w[2,2]==w[6,2]==w[5,6]==0
    for h in m.day.HS:
        tested,ctrl = m.propagate(law,h)
        a,b,c = np.eye(6),np.eye(7),np.eye(6)
        for _ in range(h+1):
            a,b,c = a@s,b@w,c@p
        np.testing.assert_allclose(tested[:,2],b[:,2]+b[:,6])
        np.testing.assert_allclose(tested[:,1],a[m.PARENT,1])
        np.testing.assert_allclose(tested[:,3],c[m.PARENT,3])
        np.testing.assert_allclose(ctrl,a[m.PARENT])


@pytest.mark.parametrize('length',[0,1,2])
def test_short(length):
    z = example()[:length]
    n = m.counts(z,6)
    for a in m.laws(z,n,n):
        np.testing.assert_allclose(a.sum(1),1)
        assert np.min(a)>=0


def test_past_and_peer_exclusion():
    z = example()
    x = pd.DataFrame(dict(ticker=np.repeat(['a','b'],len(z)),
                          date=np.tile(np.arange(len(z)),2),
                          code=np.r_[z,np.zeros(len(z),int)]))
    cut = 12
    before = x[x.date<cut]
    want = m.estimates(before,cut)
    n = m.counts(z[:cut],6)
    others = m.counts(np.zeros(cut,int),6)
    correct = m.laws(z[:cut],n,others)
    for a,b in zip(want['a'],correct):
        np.testing.assert_array_equal(a,b)
    last = m.history(x).query('date==@cut').prior_code.to_numpy()
    x.loc[x.date>=cut,'code'] = 1
    np.testing.assert_array_equal(m.history(x).query('date==@cut').prior_code,last)
    got = m.estimates(x,cut)
    for t,state in zip(('a','b'),last):
        for h in m.day.HS:
            p = m.propagate(got[t],h)[0][state,1:4]
            q = m.propagate(want[t],h)[0][state,1:4]
            np.testing.assert_array_equal(m.old.multiplier(p,.3,.2,2.1),
                                          m.old.multiplier(q,.3,.2,2.1))
