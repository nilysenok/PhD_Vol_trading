import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug552_554 as r
from test_arrival549 import data, build


def test_projection_and_counterexample():
    f = np.array([[1.,2.,4.], [1.,1.,1.], [1.,1.+1.e-14,1.-1.e-14]])
    g,a,_ = r.design(f,np.ones((3,2)))
    d = np.tile([5.,-1.],(3,1))
    result = r.project(d,g,a)
    assert r.choose(d)[0] == 2 and r.choose(result)[0] == 0
    assert (result[1] == 0).all() and np.isfinite(result).all()
    for y in (0.,.5,4.,1.e4):
        actual = g+y*a
        np.testing.assert_allclose(r.project(actual,g,a),actual,atol=1.e-12)
        assert np.all(np.linalg.norm(actual-result,axis=1) <= np.linalg.norm(actual-d,axis=1)+1.e-10)
    with pytest.raises(ValueError):
        r.design(f*0,np.ones((3,2)))


def test_weight_identity_and_qr():
    rng = np.random.default_rng(552)
    f = rng.lognormal(size=(50,3))
    f[0,2] = 1.e-6
    g,a,w = r.design(f,rng.normal(size=(50,2)))
    y = rng.lognormal(size=len(f))
    y[1] = 0.
    wgt = np.sum(a*a,axis=1)
    target = r.mem.relative_loss(f,y*f[:,0])[:,1:]
    np.testing.assert_allclose(g+a*y[:,None],target,atol=1.e-14)
    b = r.weighted(w,y,wgt)
    guess = 1+w@b
    np.testing.assert_allclose(np.sum((g+guess[:,None]*a-target)**2),np.sum(wgt*(y-guess)**2))
    assert np.isfinite(b).all()
    assert not r.weighted(w,y,0*wgt).any()
    x = w[1:]
    est = r.weighted(x,y[1:],wgt[1:])
    rhs = x.T@(wgt[1:]*(y[1:]-1))
    np.testing.assert_allclose((x.T@(wgt[1:,None]*x)+22*np.eye(x.shape[1]))@est,rhs,atol=1.e-10)


def test_joint_gradient_and_bounds():
    rng = np.random.default_rng(255)
    x = np.column_stack((np.ones(50),rng.uniform(-1,1,(50,7))))
    y = rng.lognormal(size=50)
    y[0] = 0.
    v = rng.normal(size=8)*.1
    def objective(b):
        return np.sum(y*np.exp(-x@b)+x@b)+11*b@b
    grad = np.array([(objective(v+d)-objective(v-d))/2.e-6 for d in np.eye(8)*1.e-6])
    np.testing.assert_allclose(grad,r.order.derivatives(x,y,v)[0],atol=3.e-8)
    for z in [y,y*0.,y*100]:
        b,pg = r.order.joint(x,z)
        assert np.all(abs(b)<=1.) and pg<=1.e-9
        grad = x.T@(1-z*np.exp(-x@b))+22*b
        np.testing.assert_allclose(b,np.clip(b-grad,-1.,1.),atol=1.e-9,rtol=0.)


def test_prefix_and_controls():
    full = data()
    cut = full.date[340]
    def run(panel):
        table = build(panel)
        model = r.fit(table,cut)
        old = r.mem.fit(table,cut)
        request = table[0].loc[table[0].date.eq(cut),r.mem.KEY+r.FEATURES].copy()
        request.loc[request.ticker=='A','other22'] = np.nan
        frames = []
        for h in r.day.HS:
            out,_ = r.adjust(request,h,model)
            narrow,_ = r.mem.adjust(request,h,old)
            assert np.isfinite(out).all(axis=None)
            np.testing.assert_array_equal(out['u5'],narrow['d5'])
            np.testing.assert_array_equal(out['v0'],narrow['v0'])
            assert out.iloc[0].nunique()==1
            frames.append(out.reset_index(drop=True))
        return frames
    old = run(full)
    full.loc[full.date.ge(cut),'rv'] *= 1.e7
    for part in (full,full.loc[full.date.le(cut)]):
        for x,y in zip(run(part),old):
            pd.testing.assert_frame_equal(x,y,check_exact=True)


def test_gap_cold_start_and_units():
    panel = data()
    cut = panel.date[340]
    rows = r.mem.mature(build(panel),cut).query("ticker=='A' and h==22").copy()
    assert r.estimate(rows.iloc[:21],cut)[2] is None
    original = r.estimate(rows,cut)[2]
    split = cut-pd.Timedelta(days=126)
    rows.loc[rows.date.lt(split)&rows.tp.ge(split),'y'] = 1.e6
    _,_,c,f,w,_ = r.mem.stages(rows,cut)
    for change in (1.,1.e-5):
        scaled = rows.copy()
        scaled[['B','week','incoming','y']] *= change
        current = r.estimate(scaled,cut)[2]
        np.testing.assert_allclose(c,current[0])
        base = r.scores(f,w,original)
        got = r.scores(f*change,w,current)
        np.testing.assert_array_equal(got[0],base[0])
        np.testing.assert_allclose(got[1],base[1],atol=1.e-11)
        np.testing.assert_allclose(got[2],base[2],atol=1.e-11)
