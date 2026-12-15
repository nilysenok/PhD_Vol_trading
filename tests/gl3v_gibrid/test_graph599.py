import numpy as np
import pytest
from models_v2.gl3v.gibrid import graph599 as g,screen599 as r


def data(n=23):
    s = np.repeat(np.arange(n).astype('datetime64[D]'),17)
    i = np.tile(np.arange(17),n)
    rng = np.random.default_rng(599)
    x = rng.uniform(-.6,.6,(len(i),16))
    y = rng.exponential(size=len(i))
    return s,s+5,i,x,y


def test_weights():
    n,w = g.weights(np.array([1,1,1,3]))
    assert n==2
    np.testing.assert_allclose(w,[1/3]*3+[1.])


def test_graph():
    s,v,i,x,y = data(3)
    v[0] += 1
    x[:,11] = .25
    x[:,3] = -.5
    y[:] = 0.
    y[i<2] = 3.
    y[0] = 0.
    res,n,m,pairs = g.edges(s,v,i,x,y)
    assert (n[:,0]==3).all() and (n[:,1]==0).all() and np.array_equal(n,m)
    assert pairs['common'][0]==2 and pairs['J_both'][0]==pairs['J_any'][0]==2
    assert res['J'][0,1]==res['J0'][16,0]
    for a in res.values():
        np.testing.assert_array_equal(a,a.T)
        assert np.trace(a)==0 and a.sum()==pytest.approx(17.)
    np.testing.assert_allclose(res['A'],res['G'])


@pytest.mark.parametrize('days',[21,22,23])
def test_fit(days):
    s,v,i,x,y = data(days)
    x[i==0,9]=0.
    names = list(range(17))
    cut = v[-1]+1
    b,rows,_,diag = g.estimate([(s,v,i,x,y)],names,cut)
    assert all(r['active']==(r['ticker']!=0 and days>=22) for r in rows)
    assert np.any(b['I']!=0.)==(days>=22)
    assert b['I0'][1]==0. and b['I'][1]==0.
    np.testing.assert_array_equal(b['I0'][2:-1],b['I'][3:])
    with pytest.raises(ValueError):
        g.estimate([(s,v,i,x,y)],names,v[-1])
    predictions = g.issue(x.reshape(days,17,-1),np.ones((days,17)),np.ones((days,17)),b)
    assert tuple(predictions)==g.RULES
    for vals in predictions.values():
        assert (vals[:,0]==1.).all()
    for rec in diag:
        assert rec['active']==(16 if days>=22 else 0)


def test_gradient():
    s,v,i,x,y = data()
    ns,w = g.weights(s)
    a = g.edges(s,v,i,x,y)[0]['J']
    active = np.arange(17)!=7
    free,fn = g.system(i,x[:,9],y,w,active,'J',a)
    b = np.linspace(-1.,1.,18)
    b[~free]=0.
    obj,grad,hess = fn(b)
    assert np.linalg.eigvalsh(hess).min()>=22./17.-1.e-10
    for j,k in enumerate(np.flatnonzero(free)):
        eps = np.eye(18)[k]*1.e-5
        plus,minus = fn(b+eps),fn(b-eps)
        assert (plus[0]-minus[0])/2.e-5==pytest.approx(grad[j],abs=1.e-7)
        np.testing.assert_allclose((plus[1]-minus[1])/2.e-5,hess[j],atol=1.e-7)
    w1 = g.solve(i,x[:,9],y,w,active,'J',a)
    w2 = g.solve(i,x[:,9],y,w,active,'A',a.copy())
    np.testing.assert_array_equal(w1[0],w2[0])
    assert w2[1]<1.e-9


def test_gain():
    s,v,i,x,y = data()
    z = x.reshape(23,17,16)
    z[-1] = 0.
    b = dict.fromkeys(g.RULES[2:],np.ones(18))
    pred = g.issue(z,np.ones((23,17)),np.ones((23,17)),b)
    assert np.all(pred['I'][-1]==1.)
    pred['O'] *= .8
    for a in g.o.gains(s,v.reshape(23,17),y.reshape(23,17),pred,[('I','O')]):
        q = r.metrics(y.reshape(23,17),pred['O'])[1]
        other = r.metrics(y.reshape(23,17),pred['I'])[1]
        assert a['gain']==pytest.approx(q['loss']-other['loss'])
