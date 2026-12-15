from itertools import product,combinations
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue787 as r


def test_signs():
    v=[1,4,2,2,3,7,5]
    q=sum(i*i for i in v)
    zz=[]
    for signs in product([-1,1],repeat=len(v)):
        w=[x*y for x,y in zip(v,signs)]
        t=r.estimates([w[:2],w[2:4],w[4:6],w[6:]],q)
        P,S=t[-2:]
        a=[P,S,P*S,P*P-t[7],S*S-t[8]]
        for x,y in combinations(signs,2):
            a.extend([x*y*P,x*y*S])
        zz.append(a)
    assert abs(np.mean(zz,axis=0)).max()<1.e-11


def test_sphere_and_phase():
    assert r.sphere(0,0)==1 and r.sphere(13,0)==1
    assert abs(r.sphere(1,.41)-np.cos(np.sqrt(.41)))<1.e-11
    t=r.estimates([[1]]*4,4)
    assert abs(t[-2])<1.e-11 and t[-1]>0 and t[0]<np.exp(-.5)
    assert t[7]<1.e-11 and t[8]>1.e-5
    x=[1,2,3,4]+[r.NA]*9+[5,6]+[0]*35
    a=r.measure(x,91)
    assert a[0]==1 and a[1]==41 and a[3]==4 and a[6]==12
    assert a==r.measure(x[:4][::-1]+x[4:],91)
    assert a==r.measure([v if v==r.NA else -v for v in x],91)
    assert a[-12:]==[int(r.CTX.nint(v*r.UNIT)) for v in r.estimates(
        [[1,2,3,4],[5,6]+[0]*10,[0]*13,[0]*12],91,True)]
    assert r.measure([r.NA]*50,0)==[0]*27
    assert r.measure([1]*12+[0]*38,12)[15:]==[0]*12


def test_cut():
    days=pd.date_range('2015-01-15',periods=5,freq='2D')
    d=pd.DataFrame(dict(date=days,ticker='ONE'))
    x=np.arange(len(d)*27).reshape(-1,27)
    s=np.array(['2015-01-19'],dtype='datetime64[D]')
    z=r.query(d,x,s)
    assert np.array_equal(z[0,0],x[1])
    x[2:]=1
    d.loc[3:,'date']+=pd.Timedelta(days=12)
    assert np.array_equal(z,r.query(d,x,s))
    assert np.array_equal(z,r.query(d.iloc[:2],x[:2],s))
