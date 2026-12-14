import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import assign550 as a


def tasks():
    rng = np.random.default_rng(550)
    return {t:(rng.lognormal(size=(50,3)),rng.lognormal(size=50),
               pd.date_range('2014-07-01',periods=50)) for t in 'ABC'}


def test_relative_scale():
    g = tasks()
    w = np.linspace(.1,2,50)
    b = a.scores(g)
    f = a.scores({t:(v,y*w,d) for t,(v,y,d) in g.items()})
    for t in g:
        np.testing.assert_allclose(f[t][2],b[t][2],atol=1.e-14)
        assert not np.allclose(f[t][1],b[t][1])
    v,y,d = g['A']
    u = a.scores({'A':(v,y,d)})['A']
    np.testing.assert_array_equal(u[1],u[2])
    z = a.scores({t:(v,y*0,d) for t,(v,y,d) in g.items()})
    assert all(np.isfinite(r).all() for r in z.values())


def test_rank_and_stable_tie():
    g = tasks()
    perm = {t:(v[:,::-1],y,d) for t,(v,y,d) in g.items()}
    for t,q in a.scores(g).items():
        other = a.scores(perm)[t]
        np.testing.assert_array_equal(q[1],other[1])
        # P63 anchors q at the unsorted 22-session forecast.
        assert not np.allclose(q[2],other[2])
    v,y,d = g['A']
    own,market = a.allocate(['A','B'],{'A':(v*0+1,y,d)})
    np.testing.assert_array_equal(own['A'],market)
    assert not market.any() and not own['B'].any()


def test_preserve_assignments_and_scale(monkeypatch):
    names = list('ABCDEFGHIJKLMNOPQ')
    request = pd.DataFrame({'ticker':names,'y':np.arange(1.,18.)})
    local = {s:np.array([j%3]*3) for j,s in enumerate(names)}
    def pred(g,h,t,model):
        scale = names.index(t)+1.
        f = np.array([[scale*2,scale,scale*4]])
        return (f[:,0],22,22,np.array([True]),f,np.sort(f),local,None)
    monkeypatch.setattr(a,'predictions',pred)
    r = a.shifts(request,1,(names,))
    np.testing.assert_allclose(r[:,0,:],np.repeat(r[:,0,:1],17,axis=1),atol=1.e-14)
    assert (r[:,1,1:]>0).all()
    for t in names:
        local[t][:] = 1
    assert not a.shifts(request,1,(names,))[:,1:].any()


def test_future_cut():
    panel = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),
        pd.date_range('2014-06-01',periods=380)],names=a.mem.KEY).to_frame(index=False)
    panel['rv'] = np.random.default_rng(550).lognormal(size=len(panel))
    cut = panel.date[340]
    def at(x):
        g = a.day.design(x)
        for col in a.mem.mix.edge.COMMON[:3]:
            g[col] = .5
        g = g.join(a.mem.contrasts(g))
        z = a.day.labels(g).merge(g[a.mem.KEY+a.FEATURES[1:]],on=a.mem.KEY)
        fit = a.fit((g,z,None),cut)
        q = g.loc[g.date.eq(cut),a.mem.KEY+a.FEATURES].reset_index(drop=True)
        q.loc[0,'other22'] = np.nan
        return [a.adjust(q,h,fit)[0] for h in a.day.HS]
    prev = at(panel)
    assert all(v.iloc[0].nunique()==1 for v in prev)
    assert all(v[22].ne(v[0]).any() for v in prev)
    panel.loc[panel.date.ge(cut),'rv'] *= 1.e6
    for p in (panel,panel[panel.date.le(cut)]):
        for v,w in zip(prev,at(p)):
            pd.testing.assert_frame_equal(v,w,check_exact=True)
