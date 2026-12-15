import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from models_v2.gl3v.gibrid import queue727 as g
from models_v2.gl3v.gibrid.screen727 import personal


def test_laws():
    alpha,beta=(np.sqrt(13)+1)/2,(np.sqrt(13)-1)/2
    for b in [0.2,1.,2.,8.]:
        exp=quad(lambda u:4*b*u*np.exp(-(1+b)*u),0,np.inf)[0]
        np.testing.assert_allclose(exp,4*b/(1+b)**2)
        assert exp<=1+1.e-12
        assert np.exp(-.5/b)-np.exp(-2/b)<=g.QX+1.e-12
        assert ndtr((g.W-np.log(b)+g.E/2)/np.sqrt(g.E))-ndtr(
            (-g.W-np.log(b)+g.E/2)/np.sqrt(g.E))<=g.QL+1.e-12
        def density(x):
            return alpha*beta/(alpha+beta)*np.exp(min(beta*x,-alpha*x))
        assert quad(density,-g.W-np.log(b),g.W-np.log(b))[0]<=g.QW+1.e-9
        c=quad(lambda x:np.cos(g.T*(np.log(b)+x))*density(x),-np.inf,np.inf)[0]
        assert c<=g.Q+1.e-10
    assert g.QU==max(g.QW,g.QL,g.QX)


def test_common_days():
    days=np.array([1,1,2,3])
    index=np.array([0,1,0,1])
    r=np.array([.5,2.,4.,.25])
    changes=g.factors(r)
    _,values,h=g.path(days,index,changes,3)
    np.testing.assert_array_equal(h[:,2],0.)
    _,_,rev=g.path(days[::-1],index[::-1],changes[::-1],3)
    np.testing.assert_array_equal(h,rev)
    _,_,cut=g.path(days[:3],index[:3],changes[:3],3)
    np.testing.assert_array_equal(h[:2],cut)
    log,stats=g.aggregate(values,h)
    brute=np.array([np.log(np.exp(np.delete(values,i,axis=0).sum(0)).mean(0))
                    for i in range(len(values))])
    np.testing.assert_allclose(stats['low'],brute.min(0),atol=1.e-13)
    np.testing.assert_allclose(stats['high'],brute.max(0),atol=1.e-13)
    with pytest.raises(ValueError):
        g.path(days,np.zeros(4,int),changes,3)


def test_zero():
    with pytest.raises(ValueError):
        g.factors(np.array([0.]))
    assert np.isfinite(g.factors(np.array([1.e-90,1.e90]))).all()


def test_offsets():
    d=pd.date_range('2015-03-01',periods=69)
    panel=pd.concat([pd.DataFrame(dict(date=days,ticker=name,rv=100.))
                    for days,name in [(d,'AA'),(d.delete(21),'BB')]])
    s=d.to_numpy('datetime64[D]')
    old=np.ones((len(s),2))
    names=['AA','BB']
    for h in (1,5,22):
        rows=personal(panel,s,h,old,names)
        early=[r for r in rows if r[2]<s[40]]
        assert personal(panel[panel.date<d[40]],s[:40],h,old[:40],names)==early
        other=panel.copy()
        other.loc[other.date>=d[40],'rv']=13.
        assert [r for r in personal(other,s,h,old,names) if r[2]<s[40]]==early
        assert len(rows)==len(early)+58
        assert len(personal(panel[panel.date>=d[40]],s[40:],h,old[40:],names))==2*(29-h)
