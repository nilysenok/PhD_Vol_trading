"""K566. Check projection, label maturity, moment and weighted-score identities."""
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import parts563 as m


def test_ordered_projection():
    points = np.random.default_rng(39).normal(size=(1000,3))
    points[:4] = [[0.,1.,0.],[1.,0.,1.],[2.,-3.,5.],[0.,0.,0.]]
    projected = m.project(points)
    for row,p in zip(points,projected):
        a,b,c = row
        ab,bc = (a+b)/2.,(b+c)/2.
        options = np.array([row,[ab,ab,c],[a,bc,bc],[row.mean()]*3]).clip(0.,1.)
        ok = options[(np.diff(options,axis=1)<=0.).all(axis=1)]
        expected = min(ok,key=lambda q:np.square(q-row).sum())
        np.testing.assert_allclose(p,expected,rtol=1.e-13,atol=1.e-14)


def example():
    rng = np.random.default_rng(104)
    x = pd.DataFrame(rng.normal(size=(500,12)),columns=m.Z)
    x['date'] = np.tile(pd.date_range('2015-01-01',periods=100),5)
    x['tp'] = x.date+pd.Timedelta(days=22)
    x['ticker'] = np.repeat(list('ABCDE'),100)
    x['y'] = np.exp(rng.normal(size=500))
    x['jump'] = x.y*rng.random(500)
    x.loc[::7,['y','jump']] = 0.
    return x.assign(B=1.,h=22,drop_train=False)


def test_weighted_intercept_and_linear_identities():
    x = m.train_rows((None,example(),None),pd.Timestamp('2016-01-01'))
    g = x[x.ticker=='A']
    _,s = m.estimate(g)
    z = m.normalize(g[m.Z].to_numpy(),s[2])[0]
    w = g.y.to_numpy()
    y = np.divide(g.jump.to_numpy(),w,out=np.zeros(len(g)),where=w>0)
    a = np.column_stack((np.ones(len(g)),z))
    augmented = np.vstack((a*np.sqrt(w[:,None]),np.diag([0.]+[np.sqrt(22.)]*12)))
    direct = np.linalg.lstsq(augmented,np.r_[np.sqrt(w)*y,np.zeros(13)],rcond=None)[0]
    fits = s[-1]
    np.testing.assert_allclose(fits['P22'][0],direct[1:],rtol=1.e-12,atol=1.e-14)
    for first,second,whole in [('C','D','R'),('A','T','D')]:
        np.testing.assert_allclose(fits[first][0]+fits[second][0],fits[whole][0],atol=1.e-14,rtol=1.e-12)
    out,diag = m.predict(g[g.y>0],s,True)
    assert diag['score_p']>=0.
    assert (out[22]<=2*(s[0]['c']+s[0]['d'])).all()


def test_never_use_unrealized_class():
    x = example()
    cut = x.tp.iloc[60]
    q = x.loc[x.ticker.eq('A')&x.date.ge(cut)].copy()
    def f(frame):
        pairs = m.train_rows((None,frame,None),cut)
        assert pairs.tp.lt(cut).all()
        _,s = m.estimate(pairs[pairs.ticker=='A'])
        return m.predict(q.drop(columns=['tp','y','jump']),s,False)[0]
    ref = f(x)
    x.loc[x.tp>=cut,['jump','y',*m.Z]] = 1.e9
    for new in [f(x),f(x[x.tp<cut].copy())]:
        for col in ref:
            np.testing.assert_array_equal(new[col],ref[col])


def test_no_tail_and_single_event():
    x = example().iloc[:100].copy()
    x['jump'] = 0.
    for n in (0,1):
        if n:
            x.loc[0,['jump','y']] = [5.,7.]
        g = x.join(m.peer.classify(x))
        assert m.estimate(g.iloc[:21])==(21,None)
        _,s = m.estimate(g)
        assert s[0]['unknown']==n and s[0]['common']==s[0]['personal']==0
        assert s[1]==4*n
        out,_ = m.predict(g,s,False)
        np.testing.assert_allclose(out[63],out['u63'],atol=1.e-14,rtol=1.e-12)
        if not n:
            assert s[0]['d']==0.
            for k in m.K:
                np.testing.assert_allclose(out[k],g.B*s[0]['c'])
    empty = g.assign(y=0.,jump=0.,Tu=0.)
    assert m.estimate(empty)[1][0]['n_eff']==0.


def test_stable_cold_start(monkeypatch):
    x = example().iloc[:30]
    monkeypatch.setattr(m.mem,'fallback',lambda *args:(np.full(len(x),.8),(9,None)))
    out,rows = m.adjust(x,22,(None,None))
    assert out.eq(.8).all(axis=None) and rows[0]['available']==0
