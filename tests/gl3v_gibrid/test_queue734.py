import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue734 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


def test_times():
    names,p,s,_=setup_history()
    param=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=s[::35]
    clock=np.unique(p.date.to_numpy('datetime64[D]'))
    c=np.exp(np.random.default_rng(42).normal(size=(len(clock),17,51)))
    def make(frame,ask,axis,grid):
        raw=g.replay(frame,names,days[0],ask,param)
        inputs=g.positions(frame,names,ask,raw,axis,grid)
        xp=g.prior.old.forecast(raw[0],raw[1],5)
        return g.signals(raw,inputs,xp,5)
    full=make(p,days,clock,c)
    for i,day in enumerate(days):
        changed=p.copy()
        changed.loc[changed.date>=pd.Timestamp(day),'rv']=100.
        alt=c.copy()
        alt[clock>=day]=np.nan
        np.testing.assert_array_equal(full[[i]],make(changed,days[[i]],clock,alt))
        np.testing.assert_array_equal(full[[i]],make(p[p.date<pd.Timestamp(day)],days[[i]],
            clock[clock<day],c[clock<day]))


def test_support():
    names,p,s,_=setup_history()
    param=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=s[:2]
    clock=np.unique(p.date.to_numpy('datetime64[D]'))
    raw=g.replay(p,names,days[0],days,param)
    c=np.ones((len(clock),17,51))
    c[:,9:]=np.nan
    c[clock==days[0],8]=np.nan
    ok,features,m,donors=g.positions(p,names,days,raw,clock,c)
    assert ok[0].sum()==9 and not ok[1].any()
    assert (m[ok]==40).all() and (donors[0,0]==510).all()
    assert not features.any()
    c[:,:9,1:]*=2.
    c[:,0,5]=np.nan
    ok,_,m,_=g.positions(p,names,days,raw,clock,c)
    assert (m[ok]==34).all()
    cut=p[~((p.ticker=='A')&(p.date==pd.Timestamp(days[0])))]
    q=g.replay(cut,names,days[0],days,param)
    valid,_,m,_=g.positions(cut,names,days,q,clock,c)
    assert valid[1,0] and not valid[1,1:].any()
    early=clock[:1]
    empty=list(q)
    empty[3]=np.tile(early,(1,17))
    empty[4]=np.ones((1,17))
    assert not g.positions(p,names,clock[1:2],empty,clock,c)[0].any()


def test_reversal():
    c=np.exp(np.random.default_rng(42).normal(size=(3,2,17,51)))
    codes,m,val=g.twins(c)
    assert (m==40).all()
    for rev,cols in [(c[:,::-1],[1,0,3,2,5,4,6,7,8,9]),(c[...,::-1],list(range(10)))]:
        other,n,v=g.twins(rev)
        np.testing.assert_array_equal(other,codes)
        np.testing.assert_allclose(val[...,cols],v,atol=1.e-12)
    c[:,0]=c[:,1]
    v=g.twins(c)[2]
    assert (v[...,6]>=0).all() and not v[...,8].any()


def test_decomposition():
    y=np.ones((7,17))
    preds={k:y*(1.+j*.3) for j,k in enumerate(['XP',*g.MODELS])}
    rows=list(g.split(y,preds))
    assert [r['signal'] for r in rows]==['DR','PR','MR']
    for row in rows:
        ratio=1/preds[row['signal']][0,0]
        np.testing.assert_allclose(row['gain'],1+np.log(ratio)-ratio)


def test_center():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(500,17))
    i=np.arange(500)%17
    w=rng.uniform(.1,1.,500)
    now=rng.normal(size=(5,17,17))
    centered,test,m=g.project(w,i,a,now)
    for j in range(17):
        np.testing.assert_allclose(np.einsum('i,ij->j',w[i==j],centered[i==j]),0,atol=1.e-12)
    z,_,rank=g.direction('DR',centered,test,w)
    assert rank==11
    np.testing.assert_allclose(np.einsum('i,ij->j',z*w,centered[:,:11]),0.,atol=1.e-10)
    centered[:,11]=centered[:,2]
    z,_,_=g.direction('DR',centered,test,w)
    assert abs(z).max()<1.e-10


def test_fit():
    names,p,s,x=setup_history()
    rng=np.random.default_rng(42)
    obs=rng.normal(size=(len(s),17,17))
    valid=np.ones(x.shape[:2],bool)
    xp=x[:,:,0]
    history=g.train(s,s[:,None]+np.ones(valid.shape,dtype=int),valid,obs,xp*np.exp(obs[:,:,0]),xp)
    with pytest.raises(ValueError):
        g.apply([history],s[-1],obs,valid,xp)
    fallback,rows=g.apply([],s[-1],obs,valid,xp)
    assert all((v==xp).all() for v in fallback.values())
    pred,rows=g.apply([history],s[-1]+2,obs,valid,xp)
    assert all(r['identified'] for r in rows) and rows[0]['theta']<0
    assert all((v>0).all() for v in pred.values())
