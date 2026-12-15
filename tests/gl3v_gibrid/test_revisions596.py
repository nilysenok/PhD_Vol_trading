import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, revisions596 as f, screen596 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_fixed_target():
    state = np.array([-.3,.2,.04,-.01,.22])[:,None,None]
    q,v = np.array([[.15]]),np.array([[.3]])
    after = f.old.update(state,q,v,np.array([np.nan]))
    for h in f.H:
        np.testing.assert_allclose(f.logmean(after,v,h),f.logmean(state,v,h+1))
        assert not np.allclose(f.logmean(after,v,h+1),f.logmean(state,v,h+1))
    plus = f.old.update(state,q,v,np.array([10.]))
    assert f.logmean(plus,v,1)>f.logmean(state,v,2)


def test_median():
    data = np.column_stack((np.arange(5),-np.arange(5),np.arange(-2,3)))
    np.testing.assert_allclose(f.summarize(data),[2,-2,1,1])
    np.testing.assert_allclose(f.summarize(data[:4]),[1.5,-1.5,1,1])


def test_support():
    x,names,dates = fixture()
    path = f.trajectory(x,names,dates[70])
    q = dates[[75]]
    for i in range(1,5):
        d,a,_,_ = path[i]
        a[d==q[0]-np.timedelta64(1+(i%2),'D')] = np.nan
    feat,m,_ = f.predictors(path,q)
    assert feat[0,0,6]==12/16 and m[0,0]==sum(1<<j for j in range(5,17))
    d,a,_,_ = path[5]
    a[d==q[0]-np.timedelta64(1,'D')] = np.nan
    assert not f.predictors(path,q)[0][0,0].any()
    assert not f.predictors(path,dates[[81]])[0][0,0].any()


@pytest.mark.parametrize('n',[0,21,22])
def test_fit(n):
    x,names,dates = fixture()
    block = [(np.ones((n,16)),np.full(n,1.3),np.ones(n),dates[:n]) for t in names]
    pars,record = f.estimate([block],names,dates[70])
    assert record[0]['rank']==int(n>0)
    assert np.any(pars[0,'RW'][1])==(n>=22)
    if n==22:
        with pytest.raises(ValueError):
            f.estimate([block],names,dates[21])
        x = np.random.default_rng(596).normal(size=(n,9))
        r = np.linspace(0,2,n)
        w,norm = f.solve(x,r)
        v = r*np.exp(-np.sum(x*w,axis=1))
        grad = np.sum(x*(1.-v[:,None]),axis=0)+22*w
        assert norm<1.e-9 and np.linalg.norm(grad)<1.e-9
        H = np.array([[sum(row[i]*row[j]*value for row,value in zip(x,v))
                       for j in range(9)] for i in range(9)])+22*np.eye(9)
        assert np.linalg.eigvalsh(H).min()>=22.-1.e-10


def test_cut():
    x,names,d = fixture()
    cut = d[70]
    axis = d[70:96]
    def trial(panel):
        path = f.trajectory(panel,names,cut)
        return f.predictors(path,axis)
    ref = trial(x)
    change = x.copy()
    change.loc[change.date>=pd.Timestamp(axis[-1]),'rv'] = 1.e9
    for other in (trial(change),trial(x[x.date<pd.Timestamp(axis[-1])])):
        for a,b in zip(ref,other):
            np.testing.assert_array_equal(a,b)
    sub = x.loc[x.date<=pd.Timestamp(d[99])]
    path = f.trajectory(sub,names,cut)
    y,tp,rev = f.labels(path,sub,names,axis,5)
    assert np.isnan(rev[10,0]) and np.isfinite(y[10,0])
    assert np.isnan(y[-1,0])
    block = f.matured(path,sub,names,axis,5,ref[0],ref[2][:,:,1])
    assert all((u[-1]<d[100]).all() for u in block)
    mock = {k:ref[2][:,:,1]*(.95 if k=='RW' else 1.) for k in f.RULES}
    for row in f.gains(axis,tp,y,rev,mock):
        assert row['gain']==pytest.approx(row['revision']+row['residual']+row['missing'])
