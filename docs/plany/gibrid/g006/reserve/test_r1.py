"""Synthetic verification of the signed R1 diagnostic design."""
import numpy as np
import pandas as pd
import pytest
from geometry import covariance,correlation,duplicates,cluster,spectral
from diagnostics import measurements,groups
from run_r1 import check_frame,results


def panel():
    d = pd.to_datetime(['2019-01-03','2019-01-04','2019-08-03','2019-08-04'])
    q = pd.DataFrame(dict(date=np.repeat(d,2),ticker=['A','B']*4,state=[0,1]*4,
                      H152_P22=1.,rv=[1.,2.,.5,4.,3.,5.,4.,.25]))
    return q.assign(tp=q.date+pd.Timedelta(days=31))


def test_frame():
    p = panel()
    with pytest.raises(ValueError):
        check_frame(pd.concat([p,p]))
    p.loc[3,'rv'] = np.nan
    with pytest.raises(ValueError):
        check_frame(p)


def test_geometry():
    a = np.array([[1.,4.,2.,1.],[2.,4.,1.,2.],[3.,4.,0.,3.]])
    c,ok = covariance(a,np.array([.25,.5,.25]))
    np.testing.assert_array_equal(ok,[True,False,True,True])
    r = correlation(c,ok)
    np.testing.assert_allclose(r,[[1,-1,1],[-1,1,-1],[1,-1,1]])
    assert cluster(r)==[(0,2),(1,1),(0,2)]
    first,pairs = duplicates(a,a)
    np.testing.assert_array_equal(first,[0,1,2,0])
    assert pairs==[(0,3)]


def test_spectrum():
    e,u,m = spectral(np.diag([8.,1.,1.]))
    assert m[-2:]==(2,3)
    np.testing.assert_allclose(u@u.T,np.eye(3))
    assert spectral(np.zeros((2,2)))[2][-2:]==(0,0)
    with pytest.raises(ValueError):
        spectral(np.diag([1.,-.01]))


def test_bounds():
    p = panel().iloc[:-1]
    f = np.tile([1.,2.],(len(p),1))
    ref = f[:,0]
    _,_,v = measurements(p,f,ref)
    for i,y in enumerate(p.rv):
        loss = lambda a:y/a-1-np.log(y/a)
        np.testing.assert_allclose(v[i,:3],[loss(1),loss(min(2,max(1,y))),min(loss(1),loss(2))])
    w = np.where(p.ticker=='A',.125,1/6)
    r,_,_ = groups(p,ref,w,v)
    assert sum(t[4] for t in r if t[0]=='half')==pytest.approx(1.)


def test_one_date():
    p = panel().iloc[:1]
    c,active = covariance(np.array([[2.,1.]]),np.ones(1))
    assert correlation(c,active).size==0
    assert spectral(c)[2][3]==0
    assert len(check_frame(p))==1


def test_full(tmp_path):
    p = panel()
    f = np.column_stack([np.ones(len(p)),np.arange(1.,9.),np.ones(len(p))])
    roster = pd.DataFrame(dict(n=[1,2,3],pravilo=['A','B','C'],family=['A','B','B']))
    t = results(p,roster,f,tmp_path)
    assert len(t['rank'])==16
    assert len(t['registry'])==3
    assert t['registry'].iloc[-1].reason
    assert len(t['pairs'])==1 and len(t['close'])==1
    assert len(list(tmp_path.glob('*.npz')))==10


def test_nontransitive_close():
    x = np.array([[0.,9e-11,1.8e-10],[0.,0.,0.]])
    first,pairs = duplicates(np.exp(x),x)
    np.testing.assert_array_equal(first,[0,1,2])
    assert pairs==[(0,1),(1,2)]


def test_symmetric_gain():
    from diagnostics import families
    p = panel()
    f = np.column_stack([np.ones(len(p)),np.arange(1.,9.),np.ones(len(p))])
    axes,raw,v = measurements(p,f,f[:,0])
    w = np.ones(8)/8
    rec,pairs = families(p,np.array(['one','two','three']),w,raw,f,
                         axes['D'],v[:,0],p.date.dt.month.to_numpy()<=6,p.state.to_numpy())
    assert all(abs(q[-1])<1e-12 for q in pairs)
    assert all(np.isnan(q[-1]) for q in rec)


def test_offset():
    a = np.array([[1.,0.],[2.,4.],[3.,5.]])
    w = np.array([.25,.5,.25])
    np.testing.assert_array_equal(covariance(a,w)[0],covariance(a+2**45,w)[0])
