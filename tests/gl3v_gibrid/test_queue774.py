from itertools import product
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue774 as r


def data(x,m,n=10):
    return {i:(z,sum(a*a for a in z if a!=r.NA),1) for i,z in enumerate([x]+[m]*(n-1))}


def run(x,m,n=10):
    return r.day(np.datetime64('2015-01-21'),data(x,m,n))[0]


def test_walsh():
    for k,h in enumerate(r.H):
        x=[0]*50
        m=[0]*50
        for j,t in enumerate((0,13,25,38)):
            x[t]=h[j]
            m[t]=1
        z=run(x,m)
        assert z[0]==1 and z[45+k]==r.U and z[45]==z[50] and z[54]==0
    x=[1,4,-3,9]
    for v,h in zip(r.contrasts(x),r.H):
        cross=sum(x[i]*x[j]*h[i]*h[j] for i in range(4) for j in range(i))
        assert 4*v==sum(t*t for t in x)+2*cross


def test_signs():
    x=[1,2,3]+[0]*47
    m=[1,2,-1]+[1]*47
    z=run(x,m)
    total=sum(sum(run([a*b for a,b in zip(w,x)]+[0]*47,m)[45:49])
              for w in product((-1,1),repeat=3))
    assert abs(total-8*z[51])<=16
    assert z[54]!=0
    x[1:3]=[0,0]
    assert abs(run(x,m)[54])<=1


def test_coverage():
    m=[1]*50
    x=m.copy()
    assert run(x,m)[1:3]==[50,50]
    assert run(x,m,9)[43]==r.U
    assert run(x,[0]*50)[44]==r.U
    assert run(x,[0]*13+[1]*37)[49]>0
    assert run([0]*50,m)==[0]*55
    items=data(x,m,11)
    items[1]=([1,r.NA]+[1]*48,50,1)
    assert r.day(np.datetime64('2015-01-21'),items)[0][7]==2
    assert r.day(r.BROKEN,items)[0]==[0]*43+[r.U]+[0]*11
    items=data(x,m)
    items[1]=([1,r.NA]+[1]*48,50,1)
    w=r.day(np.datetime64('2015-01-21'),items)[0]
    assert w[1:3]==[49,50] and w[43]==r.U//50
    assert run([-1]*50,m)[8]==-1


def test_residues():
    a=r.CTX.mpf(1)/3
    assert r.apportion([a,a,a,0,0,0,0])[:3]==[r.U//3+1,r.U//3,r.U//3]
    assert r.apportion([a]*3+[0]*4)[3:]==[0]*4


def test_cut():
    days=pd.date_range('2015-01-15',periods=5,freq='2D')
    d=pd.DataFrame(dict(date=days,ticker='ONE'))
    x=np.arange(len(d)*55).reshape(-1,55)
    s=np.array(['2015-01-19'],dtype='datetime64[D]')
    z=r.query(d,x,s)
    assert np.array_equal(z[0,0],x[1])
    x[2:]=1
    d.loc[3:,'date']+=pd.Timedelta(days=12)
    assert np.array_equal(z,r.query(d,x,s))
    assert np.array_equal(z,r.query(d.iloc[:2],x[:2],s))
