"""K564. Regression support must be predictable before observing the label."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug561_563 as model


def sample():
    rng = np.random.default_rng(413)
    names = list(dict.fromkeys(x for k in model.K for x in model.fields(k,'P')))
    g = pd.DataFrame(rng.normal(size=(120,len(names))),columns=names)
    g['date'] = pd.date_range('2015-01-01',periods=120)
    g['tp'] = g.date+pd.Timedelta(days=22)
    for k in model.K:
        g[model.noise.OK[k]] = 1.
    g['y'] = 1.+rng.random(len(g))
    return g.assign(B=1.,jump=.5*g.y,ticker='X',drop_train=False,h=22)


def test_late_labels_and_normalisation():
    g = sample()
    cut = g.tp.iloc[60]
    def run(x):
        return model.estimate(model.mem.mature((None,x,None),cut))[1]
    ref = run(g)
    q = g.iloc[70:90].copy()
    g.loc[g.tp>=cut,['y','jump',*model.noise.BASE]] = 1.e8
    for z in [run(g),run(g[g.tp<cut].copy())]:
        assert ref[:3]==z[:3]
        for k in model.K:
            for label in ('P','V','T'):
                np.testing.assert_array_equal(model.predict(q,z,k,label)[0],
                                              model.predict(q,ref,k,label)[0])


def test_small_and_constant():
    g = sample()
    assert model.estimate(g.iloc[:21])==(21,None)
    g[model.noise.X[22]] = 3.
    g.loc[g.index>=21,model.noise.OK[5]] = 0.
    g.loc[g.index>=22,model.noise.OK[63]] = 0.
    _,s = model.estimate(g)
    assert (5,'P') not in s[3] and (63,'P') in s[3]
    assert s[3][22,'P'][1][-1]==0.
    g[model.noise.X[22]] = 1.e6
    np.testing.assert_allclose(model.predict(g,s,22,'P')[0],model.predict(g,s,22,'V')[0],
                               rtol=1.e-13,atol=1.e-14)
    # All-zero labels use the symmetric prior. Pure excess gives c=0.
    zeros = model.estimate(g.assign(y=0.,jump=0.))[1]
    assert zeros[0]==zeros[1]==11./(len(g)+22)
    assert not model.estimate(g.assign(jump=g.y))[1][3]


def test_fallback_keeps_requests(monkeypatch):
    g = sample()
    params = model.estimate(g)
    g.loc[::2,model.noise.OK[22]] = 0.
    monkeypatch.setattr(model.mem,'fallback',lambda *args:(np.full(len(g),.7),params))
    v,rows = model.adjust(g,22,(None,None),True)
    check = next(a for a in rows if a['k']==22)
    assert check['available']==len(g)//2
    assert (v.loc[::2,22]==v.loc[::2,'v0']).all()
    assert v.index.equals(g.index)
    mask = g[model.noise.OK[22]].eq(1.)
    loss = lambda z:g.y/z-np.log(g.y/z)-1.
    delta = (loss(v[22])-loss(v['u22']))[mask]
    assert np.isclose(check['up']+check['down'],delta.sum(),atol=1.e-12)
    with pytest.raises(ValueError):
        model.estimate(g.assign(jump=-1.))


def test_residual_certificate():
    g = sample()
    _,s = model.estimate(g)
    c,d,_,fits = s
    for (k,label),(par,beta,resid) in fits.items():
        z = model.normalize(g[model.fields(k,label)].to_numpy(),par)[0]
        y = g.jump/g.B-d if label=='T' else g.y/g.B-(c+d)
        a = np.vstack((z,np.sqrt(22.)*np.eye(len(beta))))
        direct = np.linalg.lstsq(a,np.r_[y,np.zeros(len(beta))],rcond=None)[0]
        np.testing.assert_allclose(direct,beta,atol=1.e-14,rtol=1.e-12)
        assert resid<1.e-9
