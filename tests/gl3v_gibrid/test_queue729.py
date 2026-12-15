import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue729 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


from scipy.integrate import quad
from scipy.special import polygamma


def case(a,b,d,p,days,valid,orient=1):
    v=a+2*b+d
    c=a+b+p*(d+b)
    lam=orient*g.loading(a,b,d)
    return g.shared(days,valid,v,c,lam,p),c


@pytest.mark.parametrize('p',[0.,1.,np.exp(-.4),np.exp(-4.6)])
def test_dense(p):
    rng=np.random.default_rng(42)
    a,d=rng.random((2,6,17))
    b=rng.uniform(-.95,.95,a.shape)*np.sqrt(a*d)
    b[0,0]=0
    a[0,0]=d[0,0]=g.E
    a[1,2],b[1,2],d[1,2]=p,-2*p/(1+p),1.
    r=rng.normal(size=a.shape)
    valid=rng.random(a.shape)>.13
    valid[:2]=True
    dates=np.full(a.shape,np.datetime64('2015-03-10'))
    parts,c=case(a,b,d,p,dates,valid)
    mirror,_=case(a,b,d,p,dates,valid,-1)
    steps=g.effects(parts,r,p)
    other=g.effects(mirror,r,p)
    order=rng.permutation(17)
    rotated,_=case(a[:,order],b[:,order],d[:,order],p,dates[:,order],valid[:,order])
    again=g.effects(rotated,r[:,order],p)
    lam,S,n=parts[:3]
    for k,j in zip(g.MODELS,[1,p,0]):
        np.testing.assert_array_equal(steps[k],other[k])
        np.testing.assert_allclose(steps[k][:,order],again[k],atol=1.e-13)
        for t in range(len(r)):
            common=np.outer(lam[t],lam[t])
            w=j*common
            np.fill_diagonal(w,c[t])
            l=np.linalg.solve(np.diag(n[t])+common,w.T).T
            expect=np.sum(l*(r[t]-.5*w),axis=1)-c[t]*(r[t]-.5*c[t])/S[t]
            np.testing.assert_allclose(steps[k][t],expect,atol=1.e-13)


def test_separation():
    d=np.array([['2016-01-03','2016-01-04','2016-01-04']],dtype='datetime64[D]')
    x=np.ones(d.shape)
    ok=x>0
    parts,c=case(x,x*.25,x,.4,d,ok)
    changes=g.effects(parts,x,.4)
    for k in g.MODELS:
        assert changes[k][0,0]==0
        assert changes[k][0,2]!=0
    ok[0,2]=False
    parts,c=case(x,x*.25,x,.4,d,ok)
    assert all((z==0).all() for z in g.effects(parts,x,.4).values())
    assert not g.loading(x,x,x).any()
    with pytest.raises(ValueError):
        g.loading(x,x*1.1,x)


def test_times():
    names,p,s,_=setup_history()
    param=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=s[::31]
    def run(data,days):
        h=22
        raw=g.replay(data,names,days[0],days,param)
        xp=g.prior.old.forecast(raw[0],raw[1],h)
        feat=g.features(raw,h,{'B':xp,'XP':xp})
        d,_,ok,r,V,C=feat
        parts=g.shared(d,ok,V,C,g.loading(*raw[-3:]),g.PHI**(h+1))
        single,prices,_=g.prices({},names,raw,feat,parts,h,xp)
        return np.stack([single,*prices.values()],axis=-1)
    values=run(p,days)
    for i,day in enumerate(days):
        prefix=p[p.date<pd.Timestamp(day)]
        changed=p.copy()
        changed.loc[changed.date>=pd.Timestamp(day),'rv']=999.
        for data in [prefix,changed]:
            np.testing.assert_allclose(values[i],run(data,days[[i]])[0],rtol=1.e-12,atol=0.)
        np.testing.assert_array_equal(run(prefix,days[[i]]),run(prefix,days[[i]]+1))
