import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import identity600 as f


def sample():
    rng = np.random.default_rng(600)
    days = pd.date_range('2014-12-01',periods=90)
    names = [str(i) for i in range(17)]
    rv = np.exp(rng.normal(size=len(days)*17))
    panel = pd.DataFrame(dict(ticker=np.tile(names,len(days)),date=np.repeat(days,17),
        rv=rv,jump=rv*rng.random(len(rv))))
    return panel,names,days


def test_history():
    p,n,d = sample()
    t = pd.Period('2014Q4')
    a = f.samples(p,n,t)
    for k in f.SIGNALS:
        old = f.predict(f.profile(a,k))
        for mode in ('cut','change'):
            q = p.copy()
            if mode=='cut':
                q = q[q.date<=t.end_time]
            else:
                q.loc[q.date>t.end_time,['rv','jump']] = 1.e8
            np.testing.assert_array_equal(old,f.predict(f.profile(f.samples(q,n,t),k)))
    assert len(a[0])==31 and len(a[2]['P'][0])==30
    q = p.loc[~((p.date==d[10])&(p.ticker=='2'))].copy()
    q.loc[(q.date==d[15])&(q.ticker=='5'),'rv'] = 0.
    z = f.samples(q,n,t)
    assert len(z[0])==29 and len(z[2]['P'][0])==26
    assert len(f.samples(p,n,t+1)[0])==58
    a1 = f.profile(a,'P',4)
    np.testing.assert_array_equal(a1,f.profile(f.samples(p[~((p.date==d[4])&(p.ticker=='1'))],n,t),'P'))
    assert f.profile(a,'J')[0]==pytest.approx(p.jump.values[:31*17:17].sum()/p.rv.values[:31*17:17].sum())


@pytest.mark.parametrize('n',[21,22])
def test_cold(n):
    left = np.tile(np.arange(n)[:,None],(1,17)).astype(float)
    one = f.value(left,left,'P')
    assert np.isfinite(one).all()==(n==22)
    if n==21:
        assert not f.predict(one).any()
    assert np.isnan(f.value(left*0,left,'B')).all()


def test_permutations():
    d = np.arange(17.)
    a = f.predict(d)
    assert not a[0].any()
    assert a[2,16]==-8.
    errors,gain,center,worst = f.assess(d,d,a)
    assert errors[1]==0. and worst>0. and center==np.var(d)
    assert gain.sum()==17*np.var(d)
    assert f.assess(d,-d,a)[2]<0.
    c = .3*d
    assert f.assess(d,c,a)[2]<0.
    assert f.compare(f.centred(c),f.centred(d))[1]>0.


def test_joint():
    ix = f.indices(25,np.random.default_rng(800))
    assert ix.shape==(999,25)
    assert ((np.diff(ix[:,:22])%25)==1).all()
    panel,names,_ = sample()
    t = pd.Period('2014Q4')
    a,b = f.samples(panel,names,t),f.samples(panel,names,t+1)
    rng = np.random.default_rng(600000+2015*10)
    r = f.indices(len(a[2]['P'][0]),rng)[0]
    s = f.indices(len(b[2]['P'][0]),rng)[0]
    def corr(data,q):
        x,y = data[2]['P'][:2]
        return f.centred(np.array([np.corrcoef(u,v)[0,1] for u,v in zip(x[q].T,y[q].T)]))
    trial = f.bootstrap(a,b,'P',2015)
    assert trial[0]==pytest.approx(f.compare(corr(b,s),corr(a,r))[0])
    assert len(list(f.deleted(a,b,'P')))==len(a[0])+len(b[0])
