"""K570. Synthetic before either prefix is evaluated."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug564_566 as runner, block567 as b, spell566 as old


def test_delete():
    def d(ns,gs):
        return b.remove(np.array(ns),np.array(gs,float),np.zeros(len(ns)))
    assert d([23],[77])==0.
    assert d([22,21],[12,-12])==0.
    assert d([22,22],[12,-12])==-12/22
    assert d([22,22,22],[1,1,100])==2/22


def test_worst():
    z = np.zeros(2)
    assert b.worst(np.array([-1.,1.]),z)==0.
    assert b.worst(np.array([-1.,0.]),z)==0.
    g,h = np.array([45.,25.]),np.array([100.,0.])
    for sign in (-1,1):
        assert b.worst(sign*g,h)==pytest.approx(.4*sign,abs=1.e-14)
    rng = np.random.default_rng(12874)
    for _ in range(25):
        g,h = rng.uniform(.1,50,5),rng.uniform(0.,1000.,5)
        ans = b.worst(g,h)
        grid = np.linspace(-1.,1.,20001)
        obj = lambda t:np.max(.5*(22.+h)*t*t-g*t,axis=-1)
        assert obj(ans)<=obj(grid[:,None]).min()+1.e-13


def test_exact():
    r = np.r_[0.,.04,1.,2.,50.]
    q = np.array([1.,-.6,.2,.3,.81])
    d = b.estimate(63,q,r,np.arange(5))
    assert abs(np.sum(q*(1.-r*np.exp(-d*q)))+22*d)<1.e-12
    grid = np.linspace(-1.,1.,10001)
    def val(t):
        return (r*np.expm1(-t*q)+t*q).sum(axis=-1)+11*np.squeeze(t)**2
    assert val(d)<val(grid[:,None]).min()
    assert b.estimate(63,q*0.,r,np.arange(5))==0.
    assert b.estimate(63,-q,1.e6*r,np.arange(5))==-1.
    with pytest.raises(ValueError):
        b.estimate(5,q,np.full(5,np.nan),np.arange(5))


def test_freeze():
    rng = np.random.default_rng(570)
    cols = sorted(set(runner.mass.BASE+old.COLUMNS))
    g = pd.DataFrame(rng.normal(size=(500,len(cols))),columns=cols)
    g['date'] = pd.date_range('2015-01-01',periods=500)
    g[list(old.OK.values())] = 1.
    g[old.X[5]] = 77.
    y = np.exp(g[old.X[63]]+rng.normal(size=500))
    g = g.assign(tp=g.date+pd.Timedelta(days=22),ticker='A',h=22,y=y,B=1.,jump=.2*y,drop_train=False)
    cut = g.tp.iloc[400]
    def prior(frame,spec):
        return runner.sample(runner.mem.mature((None,frame,None),cut),spec)[1]
    ref = prior(g,b)
    earlier = prior(g,old)
    test = g.iloc[410:431].copy()
    g.loc[g.tp.ge(cut),['y','jump',*cols]] = 1.e8
    for k in runner.K:
        v = runner.predict(test,ref,k,'V',b)[0]
        np.testing.assert_array_equal(v,runner.predict(test,earlier,k,'V',old)[0])
        if k==5:
            np.testing.assert_array_equal(v,runner.predict(test,ref,k,'P',b)[0])
        for frame in (g,g.loc[g.tp<cut]):
            fit = prior(frame,b)
            for tag in ('P','V','T'):
                out = runner.predict(test,fit,k,tag,b)[0]
                np.testing.assert_array_equal(out,runner.predict(test,ref,k,tag,b)[0])
                assert (abs(np.log(out/v))<=1.+1.e-14).all()


def test_long_quarters(monkeypatch):
    rng = np.random.default_rng(567)
    for n in range(1,43):
        v = rng.normal(size=n)
        mask = np.ones((n,n))-np.eye(n)
        with np.errstate(all='raise'):
            a = b.checked_sum(mask,v)
        np.testing.assert_allclose(a,[sum(np.delete(v,i)) for i in range(n)],atol=1.e-13)
    with pytest.raises(ArithmeticError):
        b.checked_sum(mask,v*np.nan)
    monkeypatch.setattr(np,'einsum',lambda *args:np.zeros(n))
    with pytest.raises(ArithmeticError):
        b.checked_sum(mask,v)
