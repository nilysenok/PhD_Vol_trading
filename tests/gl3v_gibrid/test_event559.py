from itertools import product
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import chance559 as model, event559 as e, bv558


def test_tails_and_session_boundary():
    bars = pd.DataFrame(dict(timestamp=pd.to_datetime([
        '2016-01-11 12:00','2016-01-11 12:10','2016-01-12 10:00',
        '2016-01-12 10:10','2016-01-13 12:00','2016-01-14 10:00',
        '2016-01-14 10:10']),close=[1.,2.,.25,.5,.5,.25,.5]))
    x = bv558.rebuild(bars).reset_index()
    result = e.signs(bars,x)
    np.testing.assert_allclose(result[0],[-1.,-1.,-1.])
    np.testing.assert_allclose(result[1],[.8,.9,1.-3*np.pi/20])
    assert (result[2]==0.).all() and result[3,-1]==0.
    with pytest.raises(ValueError):
        e.signs(bars,x.iloc[1:])


def test_exchangeable_reference():
    for length in range(2,10):
        w = np.array(list(product([0,1],repeat=length)))
        runs,_,x = e.spell(w)
        matches = (w==w[:,[-1]]).sum(axis=1)
        for k in range(1,length+1):
            for flag in [0,1]:
                sel = (matches==k)&(w[:,-1]==flag)
                assert abs(x[sel].mean())<1.e-15
                assert runs[sel].mean()==pytest.approx(length/(length+1-k))
    assert e.spell(np.ones((1,22)))[2][0]==0.


def test_turnover_equals_negative_covariance():
    data = np.full((4,16),np.nan)
    data[:3,:4] = [[1,1,0,0],[1,1,0,0],[0,0,1,1]]
    data[3,0] = 1.
    z = e.peers(data)
    np.testing.assert_array_equal(z[:,-1],[-.25,.25,0.])
    assert z[2,1]==1 and z[2,0]==1/16
    for j in [0,1]:
        assert z[j,-1]==-np.cov(data[j:j+2,:4],ddof=0)[0,1]


def panel():
    x = pd.MultiIndex.from_product([['IRAO']+[f'T{i}' for i in range(16)],
        pd.bdate_range('2014-11-03','2015-03-16')],names=e.KEY).to_frame(index=False)
    x = x[~(x.ticker.eq('T0')&x.date.eq('2015-01-19'))].reset_index(drop=True)
    j = np.arange(len(x))
    x['rv'] = 1+.2*np.sin(j/9)+.1*np.cos(j/4)
    x['jump'] = .05*(j%3)
    ok = x.rv.mask(x.ticker.eq('IRAO')&x.date.eq(e.BREAK))
    x['B'] = ok.groupby(x.ticker).transform(lambda a:a.shift().rolling(22).mean())
    return x


def test_prefix_and_exclusion():
    data = panel()
    cut = pd.Timestamp('2015-01-21')
    def signals(a):
        s = e.features(a,np.zeros((len(a),3)))
        return a[e.KEY].join(s).set_index(e.KEY)
    x = signals(data)
    assert x.loc[('T1',cut),'donors']==14/16
    assert x.loc[('T0',cut),'donors']==15/16
    data.loc[data.date.ge(cut),'jump'] = 0.
    y = signals(data[data.date.le(cut)].reset_index(drop=True))
    pd.testing.assert_frame_equal(x.loc[y.index],y,check_exact=True)
    data.loc[data.ticker.eq('T1'),'jump'] = 0.
    v = signals(data)
    pd.testing.assert_series_equal(x.loc[('T1',cut),e.EXTRA[63]],v.loc[('T1',cut),e.EXTRA[63]],check_exact=True)


def test_ridge_and_constant():
    a = np.column_stack((np.ones(100),np.sin(np.arange(100))))
    y = np.arange(100)%3-1
    params,beta,_ = model.solve(a,y)
    z,_ = model.normalize(a,params)
    ref = np.linalg.lstsq(np.vstack([z,np.sqrt(22)*np.eye(2)]),np.r_[y,0.,0.],rcond=None)[0]
    np.testing.assert_allclose(beta,ref,atol=1.e-15)
    assert beta[0]==0. and model.normalize(np.array([[7.,1.]]),params)[0][0,0]==0.


def test_estimate_and_delayed_labels():
    a = panel()
    g = a.join(e.features(a,np.zeros((len(a),3))))
    g['tp'] = g.groupby('ticker').date.shift(-5)
    g['y'] = g.groupby('ticker').rv.shift(-5)
    g['jump'] = g.groupby('ticker').jump.shift(-5)
    g = g[g.ticker.eq('T1')&g.B.notna()&g.y.notna()].assign(drop_train=False,h=5)
    cut = pd.Timestamp('2015-02-20')
    def calc(q):
        return model.estimate(model.mem.mature((None,q,None),cut))
    n,s = calc(g)
    assert model.estimate(g.iloc[:21])==(21,None)
    assert not calc(g.assign(jump=0.))[1][-1]
    assert not calc(g.assign(jump=g.y))[1][-1]
    assert not calc(g.assign(y=0.,jump=0.))[1][-1]
    g.loc[g.tp.ge(cut),'jump'] = 0.
    for q in [g,g[g.tp.lt(cut)]]:
        nn,t = calc(q)
        assert nn==n and s[:3]==t[:3]
        for k,label in s[-1]:
            pred = model.predict(g,s,k,label)[0]
            assert (pred>0).all()
            np.testing.assert_array_equal(pred,model.predict(g,t,k,label)[0])


def test_false_counts_and_bins():
    g = pd.DataFrame(dict(y=[0.,2.,3.,1.,.1],B=1.,jump=[0.,0.,1.,0.,.1]))
    p = np.array([0.,.2,.4,.6,1.])
    row,bins = model.evaluate(g,.1,p,p,np.array([-.1,.2,.4,.6,1.1]),1.+p,np.ones(5))
    assert [b['n'] for b in bins]==[1]*5
    assert row['raised']==4 and row['false']==row['false_n']==row['clipped']==2


def test_sign_features_preserve_existing_negative():
    x = panel().assign(negative=7.)
    result = x.join(e.features(x,np.zeros((len(x),3))))
    assert result.negative.eq(7.).all()
    assert result.loc[x.B.notna(),e.EXTRA[5]].eq(0.).all().all()
