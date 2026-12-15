"""K573, output geometry, coupled scores and label isolation."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug570_572 as m, function570 as f, krug564_566 as runner


def test_output():
    gen = np.random.default_rng(573)
    z = gen.normal(size=(101,5))
    r = np.r_[0.,1.e5,np.exp(gen.normal(size=99))]
    def solve(a):
        vt,b,err = f.output_fit(a,r)
        g = f.mv(a,b)
        assert err<1.e-9
        assert np.max(abs(f.mv(a.T,1.-r*np.exp(-g)+22./len(a)*g)))<1.e-8
        assert not f.unsupported(a,vt).any()
        return g,vt
    g,_ = solve(z)
    d = np.column_stack([z,z[:,0],z[:,1]-2*z[:,3]])*np.arange(1,8)
    alt,vt = solve(d)
    np.testing.assert_allclose(alt,g,atol=1.e-10)
    d[0,-1] += .01
    assert f.unsupported(d,vt).sum()==1
    assert np.array_equal(solve(0.*z)[0],np.zeros(len(z)))
    with pytest.raises(ValueError):
        f.output_fit(z,-r)


def test_partial():
    gen = np.random.default_rng(1701)
    w = gen.normal(size=(70,5))
    x = gen.normal(size=len(w))
    _,_,q,ok = f.proj(w,x)
    assert ok and max(abs(f.mv(w.T,q)))<1.e-11
    assert not f.proj(w,w[:,0]+w[:,2])[-1]
    cases = {i:(q,np.exp(i*q)) for i in (-1,1)}
    assert f.pooled({})==(0.,{})
    theta,res = f.pooled(cases)
    assert res[-1][0]<0.<res[1][0]
    assert abs(theta-(res[1][0]+res[-1][0])/3)<1.e-12
    for i,(_,r) in cases.items():
        d = res[i][0]
        assert abs(np.sum(q*(1.-r*np.exp(-q*d)))+22*(d-theta))<1.e-10
    for sign in (-1.,1.):
        hot = sign*np.ones(22),np.ones(22)*1.e7
        assert f.local(*hot)[0]==sign
        center,answer = f.pooled({i:hot for i in range(17)})
        assert center==pytest.approx(sign*17/18)
        assert all(v[0]==sign for v in answer.values())


def test_freeze():
    rng = np.random.default_rng(573)
    cols = sorted(set(runner.mass.BASE+m.COLUMNS))
    g = pd.DataFrame(rng.normal(size=(900,len(cols))),columns=cols)
    g['date'] = np.tile(pd.date_range('2015-01-01',periods=300),3)
    g['ticker'] = np.repeat(['A','B','C'],300)
    g[m.OK[5]] = 1.
    g.loc[g.ticker.eq('C'),m.X[63]] = 0.
    y = np.exp(g[m.X[63]]+rng.normal(size=len(g)))
    g = g.assign(tp=g.date+pd.Timedelta(days=22),h=22,y=y,B=1.,jump=.2*y,drop_train=False)
    cut = g.tp.iloc[220]
    def prior(frame):
        return runner.panel(runner.mem.mature((None,frame,None),cut),m)
    ref = prior(g)
    test = g.loc[g.date.ge(cut)].copy()
    g.loc[g.tp.ge(cut),['y','jump',*cols]] = 1.e8
    for frame in (g,g.loc[g.tp<cut]):
        fit = prior(frame)
        for t,block in test.groupby('ticker'):
            s = fit[t][1]
            level = block.B.to_numpy()*(s[0]+s[1])
            for k in runner.K:
                for tag in ('P','V','T'):
                    out = runner.predict(block,s,k,tag,m)[0]
                    np.testing.assert_array_equal(out,runner.predict(block,ref[t][1],k,tag,m)[0])
                    assert (abs(np.log(out/level))<=1.+1.e-14).all()
                    if (k==22 and tag=='V') or (t=='C' and k==63 and tag!='T'):
                        np.testing.assert_array_equal(out,level)
