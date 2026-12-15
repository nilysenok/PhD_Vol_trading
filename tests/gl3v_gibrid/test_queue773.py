import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue771 as x,queue772 as old,queue773 as r
from mpmath import mp

mp.dps=65


def fixture():
    rng=np.random.default_rng(998)
    names=['n%d'%i for i in range(17)]
    s=np.datetime64('2015-03-01')+np.arange(24)
    z=np.array([[*x.groups(row),16,1,2] for row in
                rng.integers(-2*x.U,2*x.U,size=(24,16)).tolist()])
    z=np.repeat(z[:,None,:],17,axis=1)
    y=np.ones((24,17))
    y[0]=50.
    v=np.repeat((s+1)[:,None],17,axis=1)
    a=old.sample(names,s,y,v,z,np.ones_like(y),s[-1]+2,True)
    return names,s,z,y,a


def test_replay_and_mask():
    names,s,z,y,a=fixture()
    cut=s[-1]+2
    state=r.prepare([a],cut)
    assert state[0]['active']
    with pytest.raises(ValueError):
        r.prepare([a],s[-1]+1)
    z[1,1,0]=0
    f,b,params=r.apply(names,state,z[:2],y[:2])
    assert f['F0'][1,1]==1 and f['F0'][0,1]>50
    for k in r.KEYS:
        assert b[k][1,1]==0 and (abs(b[k])<=.5).all()
        np.testing.assert_allclose(f[k+'_F']*(1+b[k]),f['F0'])
        np.testing.assert_allclose(f[k+'_M']*(1-b[k]),f['F0'])
        np.testing.assert_allclose(f[k+'_X']*(1+b[k]),y[:2])
    z[2:]=0
    y[2:]=500
    g,_,_=r.apply(names,state,z,y)
    for k in f:
        np.testing.assert_array_equal(f[k],g[k][:2])
    assert all(v['bound']+1e-11>=v['ideal'] for v in params if v['signal'] in 'CD')


def test_cold():
    names,s,z,y,a=fixture()
    empty=r.prepare([],s[0])
    f,b,params=r.apply(names,empty,z,y)
    assert all(np.array_equal(val,y) for val in f.values())
    assert all(v['actions']==0 and v['mu']==1 for v in params)
    same=np.repeat(z[:1],len(s),axis=0)
    state=r.prepare([(*a[:3],same.reshape(-1,25),a[4])],s[-1]+2)
    assert not state[0]['active'] and not state[0]['rank']


def test_direction():
    names,s,z,y,a=fixture()
    _,rows,model=r.prepare([a],s[-1]+2)[1][0]
    p,theta,_=r.fit(rows,model,'C')
    opposite=dict(model,T=-model['C'])
    q,other,_=r.fit(rows,opposite,'S')
    assert p['bound']>0 and q['bound']<0
    assert mp.norm(theta+other)<1.e-30
    shifted=dict(model,T=mp.mpc(10000,-2000))
    p,coef,_=r.fit(rows,shifted,'S')
    assert p['c']<.25 and p['tnorm']<.25
    assert r.fit(rows,dict(model,T=model['C']),'S')[0]==r.fit(rows,model,'C')[0]


def test_price():
    names,s,z,y,a=fixture()
    f=np.ones_like(y)
    b=np.full_like(y,-.25)
    e=r.effects(y,np.repeat(s[:,None],17,axis=1),f,b)
    assert e['price']>0
    assert abs(e['gain']-np.mean(np.log1p(b)-y*b))<1e-12
