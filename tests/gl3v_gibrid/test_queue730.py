import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue730 as g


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
    def make(frame,ask):
        raw=g.replay(frame,names,days[0],ask,param)
        inputs=g.positions(frame,names,ask,raw)
        xp=g.prior.old.forecast(raw[0],raw[1],5)
        return g.signals(raw,inputs,xp,5)
    full=make(p,days)
    for i,day in enumerate(days):
        changed=p.copy()
        changed.loc[changed.date>=pd.Timestamp(day),'rv']=100.
        for data in [changed,p[p.date<pd.Timestamp(day)]]:
            np.testing.assert_array_equal(full[[i]],make(data,days[[i]]))


def test_disruption():
    names,p,s,_=setup_history()
    names[0]='IRAO'
    p.loc[p.ticker=='A','ticker']='IRAO'
    dates=np.array(['2015-01-21','2015-02-13','2015-02-14'],dtype='datetime64[D]')
    par=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    p.loc[(p.date=='2015-02-13')&(p.ticker=='B'),'rv']=0
    raw=g.replay(p,names,dates[0],dates,par)
    ready,_,b,_,n=g.positions(p,names,dates,raw)
    assert ready[:,0].tolist()==[False,False,True]
    assert n[:,1].tolist()==[15,15,16]
    assert ready[-1,1] and b[-1,1,2]==-1
    for m in (8,9):
        ss=p[p.ticker.isin(names[:m])]
        q=g.replay(ss,names[:m],dates[0],dates,par[:m])
        assert g.positions(ss,names[:m],dates,q)[0][-1].all()==(m==9)


def test_center():
    rng=np.random.default_rng(42)
    a=rng.normal(size=(500,16))
    i=np.arange(500)%17
    w=rng.uniform(.1,1.,500)
    now=rng.normal(size=(5,17,16))
    centered,test,m=g.project(w,i,a,now)
    for j in range(17):
        np.testing.assert_allclose(np.sum(w[i==j,None]*centered[i==j],axis=0),0,atol=1.e-12)
    z,_,rank=g.direction('TR',centered,test,w)
    assert rank==11
    np.testing.assert_allclose(np.sum((z*w)[:,None]*centered[:,:11],axis=0),0.,atol=1.e-10)
    centered[:,12]=centered[:,2]
    z,_,_=g.direction('TR',centered,test,w)
    assert abs(z).max()<1.e-10


def test_fit():
    names,p,s,x=setup_history()
    rng=np.random.default_rng(42)
    obs=rng.normal(size=(len(s),17,16))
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
