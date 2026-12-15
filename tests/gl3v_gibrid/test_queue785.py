import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue785 as r,queue728 as step


def inputs():
    s=np.array([.3,.5,.1,-.01,.2])[:,None,None]
    v=np.array([.35])
    q=np.array([.02])
    return s,v,q,np.array([[5.]])


def test_roll_and_single_observation():
    s,v,q,y=inputs()
    a=r.prior(s,q,v)
    old=r.curve(s,v)
    f=r.curve(a,v)
    r.verify(f,r.shifted(old))
    for k in (np.nan,0.,5.):
        obs=y*0+k
        result=r.news(a,v,obs)[0]
        if np.isnan(k):
            np.testing.assert_array_equal(result,0.)
        new=r.old.update(s,q,v,obs[:,0])
        r.verify(f+result,r.curve(new,v))
    m=r.measure(old,f+result,a,v,a,v,y,False)
    assert m['large'].all() and not m['violation'].any()
    assert not m['disc'].any() and not m['interact'].any()
    assert (m['R']>0).all()
    assert not r.news(s*0,v*0,y)[0].any()


def test_refit_and_incompatible():
    s,v,q,y=inputs()
    a=r.prior(s,q,v)
    old=r.curve(s,v)
    for var,interaction in [(0.,False),(.2,True)]:
        b=a.copy()
        b[2]+=var
        after=r.curve(b,v)+r.news(b,v,y)[0]
        m=r.measure(old,after,a,v,b,v,y,True)
        assert bool(m['interact'].all())==interaction
    t=r.P**2+1
    x,b,c=r.coeff(t)
    assert b*b-4*x*c<0


def test_availability():
    d=np.arange('2015-01-19','2015-01-25',dtype='datetime64[D]')
    rv=np.array([1.,2.,np.nan,0.,1.,3.])[:,None]
    yes=np.array([True])
    def mask(values):
        return r.select(np.arange(6),d,values,['IRAO'],yes,yes)
    np.testing.assert_array_equal(mask(rv),[1,5])
    np.testing.assert_array_equal(mask(rv),mask(rv[:-1]))
    rv[-1]=np.nan
    np.testing.assert_array_equal(mask(rv),[1,5])
    assert len(r.select(np.arange(6),d,rv,['IRAO'],~yes,yes))==0


def test_prefix_and_refit():
    days=pd.date_range('2015-06-01',periods=35)
    panel=pd.DataFrame(dict(ticker='A',date=days,rv=np.linspace(.25,2.,35)))
    param=pd.DataFrame(dict(ticker=['A'],start=[22],qP=[.04],vP=[.13]))
    def replay(frame,pars):
        return step.replay(frame,['A'],days[24].to_datetime64(),days[26:31].values,pars)[0]
    a=replay(panel,param)
    np.testing.assert_array_equal(a,replay(panel.iloc[:30],param))
    alt=panel.copy()
    alt.loc[30:,'rv']=2000.
    np.testing.assert_array_equal(a,replay(alt,param))
    b=replay(panel,param.assign(vP=.71))
    assert abs(a[0,0,0]-b[0,0,0])>1.e-5
