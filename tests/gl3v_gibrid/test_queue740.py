import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue740 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    data["jump"]=data.rv/2
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


def test_layers():
    a=np.array([.5,.1,.3,0.,.5,.2,.3,.2,0.])
    f=np.array([.2,.3,.8,.2,.1,.3,.1,.1,0.])
    x=g.layers(a,f)
    assert x.shape==(9,46)
    np.testing.assert_array_equal(x[:,2],(a==.5)*.25)
    np.testing.assert_array_equal(x[:,3],(f==.8)*.8)
    np.testing.assert_array_equal(x[:,41::2],g.layers(np.roll(a,1),f)[:,40::2])
    np.testing.assert_allclose(x[:,44:].sum(0),0,atol=1.e-12)
    z=[g.channels(np.roll(a,i),f)[:2] for i in range(len(a))]
    np.testing.assert_allclose(np.mean(z,axis=0),0,atol=1.e-12)
    assert not g.layers(a,a*0)[:,40:].any()
    assert not g.channels(f,f)[2].any()


def test_controls():
    assert g.controls('P')==[*g.PARENTS,'U','PL','PC']
    assert g.controls('G')[-1:] == ['PR']
    assert g.controls('N')[-2:] == ['PR','GR']
    assert len(set(g.PAIRS))==15


def test_times():
    names,p,s,_=setup_history()
    names[0]='IRAO'
    p.loc[p.ticker=='A','ticker']='IRAO'
    p.loc[(p.ticker=='C')&(p.date=='2015-02-02'),['rv','jump']]=0
    p=p[~((p.ticker=='B')&(p.date=='2015-02-02'))].copy()
    param=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=s[[0,20,33,44]]
    def make(frame,ask):
        raw=g.replay(frame,names,days[0],ask,param)
        axis=np.unique(frame.date.to_numpy('datetime64[D]'))
        data=g.positions(frame,names,ask,raw,axis)
        xp=g.prior.old.forecast(raw[0],raw[1],5)
        return [*data,g.signals(raw,data,xp,5)]
    full=make(p,days)
    assert full[0][:,0].tolist()==[True,False,False,True]
    assert full[0][2,2] and not full[0][2,1] and full[-1][2,2,1]==-1
    assert full[3][2]==(1<<17)-4
    for i,day in enumerate(days):
        changed=p.copy()
        changed.loc[changed.date>=pd.Timestamp(day),['rv','jump']]=100.
        for data in [changed,p[p.date<pd.Timestamp(day)]]:
            for earlier,new in zip(full,make(data,days[[i]])):
                np.testing.assert_array_equal(earlier[[i]],new)
    p=p[~((p.date=='2014-12-31')&p.ticker.isin(names[8:]))]
    assert not make(p,days)[0][0].any()


def test_decomposition():
    y=np.ones((7,17))
    preds={k:y*(1.+j*.3) for j,k in enumerate(['XP',*g.MODELS])}
    rows=list(g.split(y,preds))
    assert [r['signal'] for r in rows]==['PR','GR','NR']
    for row in rows:
        ratio=1/preds[row['signal']][0,0]
        np.testing.assert_allclose(row['gain'],1+np.log(ratio)-ratio)


def test_center():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(500,48))
    i=np.arange(500)%17
    w=rng.uniform(.1,1.,500)
    now=rng.normal(size=(5,17,48))
    centered,test,m=g.project(w,i,a,now)
    for j in range(17):
        np.testing.assert_allclose(np.einsum('i,ij->j',w[i==j],centered[i==j]),0,atol=1.e-12)
    z,_,rank=g.direction('PR',centered,test,w)
    assert rank==42
    np.testing.assert_allclose(np.einsum('i,ij->j',z*w,centered[:,:42]),0.,atol=1.e-10)
    centered[:,42]=centered[:,2]
    z,_,_=g.direction('PR',centered,test,w)
    assert abs(z).max()<1.e-10


def test_fit():
    names,p,s,x=setup_history()
    rng=np.random.default_rng(42)
    obs=rng.normal(size=(len(s),17,48))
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
