"""K561. Independent identities on artificial sequences, before market inputs."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr
from models_v2.gl3v.gibrid import filter558 as f


def panel():
    x = pd.MultiIndex.from_product([['IRAO']+[f'T{i}' for i in range(16)],
        pd.bdate_range('2014-06-09','2015-03-02')],names=f.KEY).to_frame(index=False).sort_values(f.KEY)
    x = x.reset_index(drop=True)
    j = np.arange(len(x))
    x['rv'] = 1+.2*np.sin(j/9)+.1*np.cos(j/4)
    x['jump'] = .05*(j%3)
    return x


@pytest.mark.parametrize('phi,lam',[(.81,.57),(.6,1.),(.9,0.),(0.,.42)])
def test_against_conditional_gaussian(phi,lam):
    w = np.array([-.8,1.3,np.nan,-1.7,-.11,.8])
    state = f.filter_before(w,phi,lam)
    for i,(m,v,last,absent) in enumerate(state):
        index = np.flatnonzero(np.isfinite(w[:i]))
        a = phi**np.abs(index[:,None]-index)*lam**2+np.eye(len(index))*(1-lam**2)
        b = lam*phi**(i-index)
        fit = np.linalg.solve(a,b)
        assert abs(b@fit-(1-v))<2.e-15 and abs(m-w[index]@fit)<2.e-15
        assert bool(absent)==(not i or not np.isfinite(w[i-1]))
        assert last==(0 if absent else w[i-1])
    g = pd.DataFrame(state,columns=f.FIELDS[:4])
    for h in f.HS:
        mu,var,one,v0 = f.moments(g,h,5,{5:dict(phi=phi,lam=lam)})
        np.testing.assert_allclose(mu[1],phi**(h+1)*lam*w[0])
        if lam==1:
            ok = ~state[:,3].astype(bool)
            np.testing.assert_allclose(mu[ok],one[ok])
            np.testing.assert_allclose(var[ok],v0[ok])
        nodes,weights = np.polynomial.hermite.hermgauss(80)
        integral = (ndtr(mu[:,None]+np.sqrt(2*var[:,None])*nodes)@weights)/np.sqrt(np.pi)
        np.testing.assert_allclose(f.score(mu,var)+.5,integral,rtol=0,atol=6.e-16)


def test_current_and_future_cannot_change_existing_state():
    orig = panel()
    cut = pd.Timestamp('2015-02-02')
    x,p,s = f.attach(orig)
    pre = x[x.date<=cut].reset_index(drop=True)
    for thin in [False,True]:
        y = orig.copy()
        y.loc[y.date>=cut,'rv'] *= 1.e4
        if thin:
            y = y[y.date<=cut].reset_index(drop=True)
        a,b,c = f.attach(y)
        assert b==p
        pd.testing.assert_frame_equal(pre,a[a.date<=cut].reset_index(drop=True),check_exact=True)
        pd.testing.assert_frame_equal(s,c,check_exact=True)
    assert x.loc[x.date<f.START,f.FIELDS].isna().all().all()
    assert x.loc[x.date.eq(f.START),'m5'].eq(0.).all()
    q = x[x.date.eq(f.BREAK+pd.Timedelta(days=1))]
    assert q.loc[q.ticker.eq('IRAO'),'missing5'].eq(1).all()
    assert q.loc[q.ticker.eq('IRAO'),'missing22'].eq(0).all()
    assert q.loc[q.ticker.ne('IRAO'),'missing22'].eq(1).all()


def test_personal_clock_and_unavailable_donor():
    y = panel()
    gap = pd.Timestamp('2014-12-10')
    y = y[~(y.ticker.eq('T0')&y.date.eq(gap))].reset_index(drop=True)
    a,_,_ = f.attach(y)
    q = a[a.date.eq(gap+pd.Timedelta(days=1))]
    assert q.loc[q.ticker.eq('T0'),'missing22'].eq(0).all()
    assert q.loc[q.ticker.ne('T0'),'missing22'].eq(1).all()
    y.loc[y.ticker.eq('T1'),'jump'] = y.loc[y.ticker.eq('T1'),'rv']
    a,_,_ = f.attach(y)
    assert a.loc[a.date.ge(f.START)&a.ticker.eq('T1'),'m5'].eq(0.).all()


def test_missing_does_not_close_lag():
    info = f.calibrate([(np.arange(5),np.array([.1,np.nan,.3,.2,.4]))])
    assert (info['n1'],info['n2'])==(2,2)
    assert info['r2']==pytest.approx(.075)
    assert info['weak'] and info['phi']==info['lam']==0.
    with pytest.raises(ValueError):
        f.filter_before([.5],1.,.5)
