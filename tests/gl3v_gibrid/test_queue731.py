import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue731 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


def test_calendar():
    names,p,s,_=setup_history()
    names[0]='IRAO'
    p.loc[p.ticker=='A','ticker']='IRAO'
    p.loc[p.date=='2015-01-21','rv']=0
    p.loc[p.date.isin(pd.to_datetime(['2015-02-01','2015-02-02'])),'rv']=.002
    par=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=np.array(['2015-01-21','2015-01-22','2015-01-23','2015-02-03'],dtype='datetime64[D]')
    def run(data,days):
        raw=g.replay(data,names,days[0],days,par)
        prices=g.paired(raw)
        xp=g.old.forecast(raw[0],raw[1],5)
        return raw[3],g.features(raw,5,dict(B=xp,XP=xp),prices)
    ready,x=run(p,days)
    assert ready[:,0].tolist()==[False,False,True,True]
    assert ready[:,1:].all() and (x[-1,:,2]==0).all()
    for i,day in enumerate(days):
        changed=p.copy()
        changed.loc[changed.date>=pd.Timestamp(day),'rv']=10
        for data in (changed,p[p.date<pd.Timestamp(day)]):
            np.testing.assert_array_equal(x[[i]],run(data,days[[i]])[1])


def test_algebra():
    a=np.array([[3.,1.,2.,0.,5.,4.,1.],[1.,-1.,2.,0.,3.,1.,2.]])
    out=g.signals(a)
    assert (out[:,2]==0).all()
    assert out[0,0]>0 and out[0,1]==0 and out[1,0]==0 and out[1,1]>0
    a[:,0]+=.4
    b=a[:,[4,5,6,3,0,1,2]]
    np.testing.assert_allclose(g.signals(b)[:,2],-g.signals(a)[:,2],atol=1.e-14)


def test_cold():
    names,p,s,_=setup_history()
    first=p.date.min()
    par=pd.DataFrame(dict(ticker=names,start=0,qP=.003,vP=.4))
    raw=g.replay(p,names,first.to_datetime64().astype('datetime64[D]'),s,par)
    xp=np.ones(raw[3].shape)
    assert not raw[3].any()
    x=g.features(raw,22,dict(XP=xp,B=xp),g.paired(raw))
    empty=g.design([],s[0])
    result,_=g.issue(names,x,xp,empty,dict.fromkeys(g.FIELDS,False))
    assert len(result)==15 and all((v==xp).all() for v in result.values())
    assert [r['signal'] for r in g.split(xp,dict(XP=xp,**result))]==['ST','RT','OT']


def test_fit():
    names,p,s,_=setup_history()
    v=s[:,None]+np.ones((len(s),17),int)
    ok=np.ones(v.shape,bool)
    x=np.full((*v.shape,9),.25)
    hist=[(s,v,ok,x,np.full(v.shape,1.15))]
    with pytest.raises(ValueError):
        g.design(hist,s[-1])
    ready=g.design(hist,s[-1]+2)
    result,rows=g.issue(names,x,np.ones(v.shape),ready,dict.fromkeys(g.FIELDS,True))
    assert all(r['theta']<0 and 0<r['weight']<1 for r in rows)
    assert (result['ST']>1).all()
