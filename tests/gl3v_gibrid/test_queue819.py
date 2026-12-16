import itertools
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue819 as r


def test_exact_center():
    z=np.random.default_rng(42).uniform(-1,1,(1,5,16))
    masks=np.array(list(itertools.combinations(range(16),8)))
    signs=np.full((len(masks),16),-1.)
    signs[np.arange(len(masks))[:,None],masks]=1.
    assert len(signs)==12870
    a=r.components(np.broadcast_to(z,(len(signs),5,16)),signs)
    np.testing.assert_allclose(np.mean(a,axis=1),0.,atol=1.e-14)
    b=r.components(z,-signs[:1])
    for column,back,parity in zip(a,b,(-1,-1,1,-1,1)):
        assert back[0]==pytest.approx(column[0]*parity)


def test_single_shock():
    z=np.zeros((1,5,16))
    z[0,:,1]=[.99,-.92,.8,.78,.9]
    sign=np.array([[-1]*8+[1]*8])
    np.testing.assert_allclose(r.components(z,sign)[2:],0,atol=1.e-15)
    z[0]=sign[0]
    assert r.components(z,sign)[2][0]==pytest.approx(14/15)


def test_ties():
    data=np.ones((2,22,16))
    data[1,2,0]=100.
    sign,ties,ok=r.orientation(data)
    assert ties.all() and ok.all()
    assert sign[0,0,0]==-1 and sign[0,1,0]==1
    assert (sign.sum(-1)==0).all()
    assert ((sign[0]*sign[1]).sum(-1)==0).all()


def panel():
    names=list('ABCDEFGHIJKLMNOPQ')
    days=pd.date_range('2015-03-01',periods=60)
    data=pd.DataFrame(dict(ticker=np.repeat(names,60),date=np.tile(days,17),
                           rv=np.random.default_rng(37).uniform(.001,.01,17*60)))
    return data,names,days.to_numpy('datetime64[D]')


def test_causality_and_exclusion():
    data,names,days=panel()
    s=days[25:49]
    ok=np.ones((len(s),17),bool)
    z,meta=r.build(data,names,s,ok)
    assert (meta[:2]==-1).all() and (meta[2:,:,30]==1).all()
    for pos in (0,2,9):
        name=names[pos]
        w,d=r.build(data[data.date<pd.Timestamp(s[-1])],
                    names,s,ok)
        np.testing.assert_array_equal(w,z)
        np.testing.assert_array_equal(d,meta)
        changed=data.copy()
        changed.loc[(data.ticker==name)|(data.date>=pd.Timestamp(s[-1])),'rv']=0
        w,d=r.build(changed,names,s,ok)
        np.testing.assert_array_equal(w[:,pos],z[:,pos])
        np.testing.assert_array_equal(d[:,pos],meta[:,pos])
        assert (d[:,(pos+1)%17]==-1).all()


def test_gap():
    data,names,days=panel()
    data=data[~((data.ticker=='A')&(data.date==pd.Timestamp(days[33])))]
    x,m=r.build(data,names,days[[34]],np.ones((1,17),bool))
    assert m[0,0,26]==days[33].astype('i8')
    assert m[0,1,26]==days[32].astype('i8')
    assert x[0,1,11]==.5 and x[0,0,11]==0.


def test_shared():
    rng=np.random.default_rng(819)
    x=rng.uniform(-1,1,(17,30,7))
    y=rng.exponential(size=(17,30))
    b,error=r.pooled(x,y)
    assert np.max(np.ptp(b,axis=0))==0. and error<=1.e-11
    v=1-y*np.exp(-r.fit.predict(x,b))
    assert np.linalg.norm(np.einsum('it,itp->p',v,x)/17+22*b[0])<1.e-11


def test_support():
    rng=np.random.default_rng(9)
    i=np.repeat(np.arange(17),31)
    s=np.tile(np.arange(31),17).astype('datetime64[D]')
    z=rng.uniform(-1,1,(len(i),19))
    z[:,11:13]=.5
    history=[(s,s+1,i,z,rng.exponential(size=len(i)))]
    meta,rows,state=r.eligible(history,s.max()+2)
    assert meta['c']==meta['d']==meta['l']==meta['varied']==17
    assert (state[3][:,:,11:13]==0).all()
    ready=np.ones((1,17),bool)
    ready[0,0]=False
    level=np.ones((1,17))
    values=np.full((1,17,19),10.)
    a,params,counts=r.apply(state,rows,values,ready,level,range(17))
    assert all(v[0,0]==1 for v in a.values())
    assert all(v['clipped']==16 for v in counts)
    assert len(params)==21*17
    assert tuple(a)==r.LABELS
    with pytest.raises(ValueError):
        r.eligible(history,s.max()+1)
    z[:,15]=z[:,13]
    assert r.eligible(history,s.max()+2)[2] is None
