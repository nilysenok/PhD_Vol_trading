import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue728 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


from scipy.integrate import quad
from scipy.special import polygamma


def test_priors():
    names,p,s,_=setup_history()
    param=pd.DataFrame(dict(ticker=names,start=23,qP=.003,vP=.4))
    days=s[::25]
    raw=g.replay(p,names,days[0],days,param)
    for h in (1,5,22):
        base={'B':np.ones_like(raw[4]),'XP':g.old.forecast(raw[0],raw[1],h)}
        full=g.features(raw,h,base)
        values=g.prices(raw,full,h,base['XP'])[0]
        for j,s0 in enumerate(days):
            clone=p.copy()
            clone.loc[clone.date>=pd.Timestamp(s0),'rv']=999.
            brief={k:v[[j]] for k,v in base.items()}
            for source in [clone,clone[clone.date<pd.Timestamp(s0)]]:
                small=g.replay(source,names,days[0],days[[j]],param)
                other=g.features(small,h,brief)
                for k,v in g.prices(small,other,h,brief['XP'])[0].items():
                    np.testing.assert_allclose(values[k][[j]],v,rtol=1.e-12,atol=0.)
    with pytest.raises(ValueError):
        g.replay(p,names,days[0],days,param.assign(start=22))


def test_unready():
    names,p,s,_=setup_history()
    d=s[20]
    j=names.index('D')
    p.loc[(p.date==pd.Timestamp(d-np.timedelta64(1,'D')))&(p.ticker=='D'),'rv']=0
    p=p[~((p.ticker=='Q')&(p.date<pd.Timestamp(d)))]
    par=pd.DataFrame(dict(ticker=names,start=[23]*16+[0],qP=.003,vP=.4))
    raw=g.replay(p,names,d,np.array([d]),par)
    base={'B':np.ones_like(raw[4]),'XP':g.old.forecast(raw[0],raw[1],1)}
    base['XP'][0,-1]=1.
    feat=g.features(raw,1,base)
    for v in g.prices(raw,feat,1,base['XP'])[0].values():
        np.testing.assert_array_equal(v[0,[j,-1]],base['XP'][0,[j,-1]])


def test_tilt():
    assert abs(polygamma(1,g.GAMMA)-g.E)<1.e-13
    r=np.array([-12.,-.3,0.,.9,10.])
    V=np.array([.01,.2,.3,.1,1.])
    C=V*.8
    changes,posterior=g.ratios(r,V,C)
    assert ((posterior>=0)&(posterior<=1)).all()
    for k,key in [(1.,'E1'),(g.GAMMA,'G1')]:
        for y,v,c,expected in zip(r,V,C,changes[key]):
            def density(t):
                z=y-np.sqrt(v)*t
                return np.exp(-.5*t*t+k*(z-np.exp(z)))
            num=quad(lambda t:density(t)*np.exp(c*t/np.sqrt(v)-.5*c*c/v),
                     -30,30,epsabs=1.e-46,epsrel=1.e-12)[0]
            den=quad(density,-30,30,epsabs=1.e-46,epsrel=1.e-12)[0]
            np.testing.assert_allclose(np.log(num/den),expected,atol=1.e-10,rtol=0.)


def test_slopes():
    for law in [g.laplace,lambda r,v:g.rare(r,v,1),lambda r,v:g.rare(r,v,-1)]:
        r=np.linspace(-10.,10.,101)
        h=1.e-5
        a,b,d=law(r,.25)[:3]
        pos,neg=law(r+h,.25),law(r-h,.25)
        np.testing.assert_allclose((pos[0]-neg[0])/(2*h),b,atol=2.e-9)
        np.testing.assert_allclose((pos[1]-neg[1])/(2*h),d,atol=2.e-9)
    z,_=g.ratios(r,np.full_like(r,.25),np.zeros_like(r))
    assert all((v==0).all() for v in z.values())


def test_integrals():
    for law in [lambda r:g.laplace(r,.4)[0],lambda r:g.rare(r,.4,1)[0],
                lambda r:-.5*(r+g.E/2)**2/(.4+g.E)]:
        den=quad(lambda r:np.exp(law(r)),-45,45,epsabs=1.e-11)[0]
        val=quad(lambda r:np.exp(law(r-.28)),-45,45,epsabs=1.e-11)[0]
        assert abs(val/den-1)<1.e-10
    a=np.linspace(-12.,12.,31)
    z,_=g.ratios(a,np.ones_like(a),np.full_like(a,.28))
    exact=((a+g.E/2)**2-(a-.28+g.E/2)**2)/(2*(1+g.E))
    np.testing.assert_allclose(z['L1'],exact,atol=1.e-13)
