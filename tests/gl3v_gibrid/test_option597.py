import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, option597 as f, screen597 as r


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def grid(d):
    return {u:np.exp(np.arange(51)*.001)*30 for u in d}


def test_bridge():
    a = grid([1])[1]
    l,t,v = f.bridge(a)
    assert t==pytest.approx(.1) and v<1.e-14
    a[11] *= 2.
    for scale in [1.,2.]:
        u,t2,v2 = f.bridge(a*scale)
        assert v2==pytest.approx(np.sqrt(2)*2*np.log(2.))
        assert u==pytest.approx(l+2*np.log(scale)) and t==pytest.approx(t2)
    for b in [a[:-1],-a,a*np.nan]:
        with pytest.raises(ValueError):
            f.bridge(b)
    with pytest.raises(ValueError):
        f.read('invalid')


def test_support():
    x,names,dates = fixture()
    path = f.trajectory(x,names,dates[70])
    q = dates[[75]]
    for i in range(1,5):
        d,a,_,_ = path[i]
        a[d==q[0]-np.timedelta64(1+(i%2),'D')] = np.nan
    g = grid(dates)
    feat,m,bases = f.predictors(path,q,g)
    d,a,h,v = path[0]
    assert bases[0,0,2]==pytest.approx(np.exp(f.logmean(h[:,d.searchsorted(q[0])],v,23)))
    for r in (73,74):
        assert not f.predictors(path,q,{u:y for u,y in g.items() if u!=dates[r]})[0][0,0].any()
    assert feat[0,0,1]==12/16 and m[0,0]==sum(1<<j for j in range(5,17))
    d,a,_,_ = path[5]
    a[d==q[0]-np.timedelta64(1,'D')] = np.nan
    assert not f.predictors(path,q,g)[0][0,0].any()
    assert not f.predictors(path,dates[[81]],g)[0][0,0].any()


@pytest.mark.parametrize('n',[0,21,22])
def test_fit(n):
    x,names,dates = fixture()
    block = [(np.ones((n,16)),np.ones(n),np.full(n,1.3),dates[:n]) for t in names]
    pars,record = f.estimate([block],names,dates[70])
    assert record[0]['rank']==int(n>0)
    assert np.any(pars[0,'W'][1])==(n>=22)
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
    g = grid(d)
    def trial(panel,gr=g):
        path = f.trajectory(panel,names,cut)
        return f.predictors(path,axis,gr)
    ref = trial(x)
    change = x.copy()
    change.loc[change.date>=pd.Timestamp(axis[-1]),'rv'] = 1.e9
    for other in (trial(change,{u:(a if u<axis[-1] else 4*a) for u,a in g.items()}),
                  trial(x[x.date<pd.Timestamp(axis[-1])],{u:a for u,a in g.items() if u<axis[-1]})):
        for a,b in zip(ref,other):
            np.testing.assert_array_equal(a,b)
    sub = x.loc[x.date<=pd.Timestamp(d[99])]
    path = f.trajectory(sub,names,cut)
    y,tp,rev = f.labels(path,sub,names,axis,5)
    assert np.isnan(rev[10,0]) and np.isfinite(y[10,0])
    assert np.isnan(y[-1,0])
    block = f.matured(path,sub,names,axis,5,ref[0],ref[2][:,:,1])
    assert all((u[-1]<d[100]).all() for u in block)
    x.loc[(x.ticker=='T04')&x.date.eq(pd.Timestamp(d[69])),'rv'] = 0.
    assert trial(x)[0][0,5,0]==1.


def test_gain():
    y = np.tile([1.,2.,.5],(17,1)).T
    tp = np.tile(np.arange(3),(17,1)).T
    mock = {k:np.full_like(y,1.2 if k in 'LDV' else 1.) for k in f.RULES}
    for row in f.gains(np.arange(3),tp,y,mock):
        assert row['gain']==pytest.approx((y*(1.-1./1.2)-np.log(1.2)).mean())
        assert row['gain']==pytest.approx(row['pos']+row['neg'])
        assert row['false_up']==34 and row['up']==51 and row['cost']<0


def test_output_labels():
    n = np.ones((5,17))
    d = np.arange(5).astype('datetime64[D]')
    out = dict(groups=[],ledger=[])
    r.evaluate(list(range(17)),d,True,n,{k:n for k in f.RULES},n,dict.fromkeys(f.RULES,'sha'),out)
    assert tuple(row['rule'] for row in out['ledger'])==f.RULES
