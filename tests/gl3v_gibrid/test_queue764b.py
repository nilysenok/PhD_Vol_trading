from decimal import Decimal as D,localcontext
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue764b as r,screen764b as s


def construct():
    s=np.datetime64('2015-02-01')+np.arange(30)
    ok=np.ones((30,17,3),bool)
    v=s[:,None,None]+np.asarray(r.H)
    v=np.broadcast_to(v,ok.shape).copy()
    f=np.random.default_rng(42)
    x=f.integers(-1000000,1000000,(30,17,6))
    xp=f.uniform(1,2,ok.shape)
    y=f.uniform(.5,2.2,ok.shape)
    return s,v,ok,x,y,xp


def test_spectrum():
    with localcontext() as ctx:
        ctx.prec=72
        const=r.zeros()+1
        col=r.zeros()
        col[:,0]=D(1)
        col[:,1]=D(-1)
        row=r.zeros()
        row[0]=D(1)
        row[1]=D(-1)
        for a,k in [(const,72),(col,18),(row,4),(col*row,1)]:
            v=r.pooled(a,const)
            assert max(abs((v-a*k/D(22+k)).ravel()))<D('1e-50')
        a=r.zeros()
        a[0,0]=D(3)
        b=r.zeros()
        b[0,0]=D(1)
        assert r.pooled(a,b)[1,1]!=0
        assert r.separate(a,b,0)[0,1]==0
        assert r.separate(a,b,1)[1,0]==0


def test_maturity():
    history=construct()
    cut=np.datetime64('2015-05-01')
    assert r.support(history,cut)[1]
    with pytest.raises(ValueError):
        r.support(history,history[1].max())
    history[2][-1,:,2]=False
    a,denom,days=r.weights(history[2],False)
    assert days==30 and denom[-1]==34
    m,_,days=r.weights(history[2],True)
    assert days==29 and m[0].max()==28
    assert r.support(history,cut)[1]
    history[2][:,3,2]=False
    assert not r.support(history,cut)[1]


def test_clips():
    archive=construct()
    x=archive[3][:1]
    model=r.fit(None,False)
    assert not np.array(list(r.actions(x,model,0).values())).any()
    model['X'][0][0]=(D('1e-12'),None,None)
    model['X'][1]['J'][:]=D(1)
    x[0,:2,0]=[-4,3]
    assert list(r.actions(x,model,0)['X_J'][0,:2])==[-.5,.5]


def test_prefix():
    with localcontext() as ctx:
        ctx.prec=72
        data=construct()
        data[2][-1,:,2]=False
        short=tuple(v[:25].copy() for v in data)
        x=data[3][25:27].copy()
        a=r.actions(x,r.fit(short,True),1)
        data[3][25:]=100
        data[4][25:]=200
        other=tuple(v[:25] for v in data)
        b=r.actions(x,r.fit(other,True),1)
        other[3][:]*=-1
        c=r.actions(-x,r.fit(other,True),1)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a[key],c[key])


def test_fit_units():
    with localcontext() as ctx:
        ctx.prec=72
        past=construct()
        past[3][:]=10**11
        past[4][:]=1.
        past[5][:]=2.
        model=r.fit(past,True)
        a,b=model['R']
        assert abs(a[0][0]-D('.1'))<D('1e-55')
        assert abs(a[0][2].sum()-30)<D('1e-55')
        assert max(abs(b['S']-b['J']).ravel())<D('1e-55')
        assert max(abs(b['P']-b['J']).ravel())<D('1e-55')


def test_names():
    base=dict.fromkeys(('B','XP','T','P','OR'),1.)
    changes=r.actions(construct()[3][:1],r.fit(None,False),0)
    changes['X_P'][:]=.25
    out=s.merge(base,changes)
    assert len(out)==26 and out['XP']==1. and (out['X_P']==.8).all()
    with pytest.raises(ValueError,match='labels'):
        s.merge(base,{k.replace('_',''):v for k,v in changes.items()})
    changes.pop('X_P')
    with pytest.raises(ValueError,match='labels'):
        s.merge(base,changes)
