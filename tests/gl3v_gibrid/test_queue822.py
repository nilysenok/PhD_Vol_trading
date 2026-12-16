import itertools
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue822 as r


@pytest.mark.parametrize('n',[1,2,4,5])
def test_exact(n):
    rng=np.random.default_rng(n)
    c=np.arange(1,n+1,dtype=float)[None]/100
    a=c*rng.uniform(.1,5,c.shape)
    b=rng.uniform(-.5,.5,c.shape)
    d,inf=r.aggregate(c,a,b)
    costs=[]
    for ix in itertools.permutations(range(n)):
        u=b[:,ix]
        costs.append((a*(1-np.exp(-u))-c*u).sum())
    assert d['S'][0]==pytest.approx(costs[0])
    assert d['N'][0]==pytest.approx(np.mean(costs))
    assert d['perm'][0]==pytest.approx(np.var(costs))
    f=a/c
    g=f*np.exp(-b)
    def profile(z):
        u=z/(c*z).sum()*c.sum()
        return (c*(u-np.log(u)-1)).sum()
    assert d['J'][0]==pytest.approx(profile(f)-profile(g))
    np.testing.assert_allclose(r.aggregate(c,a*17,b)[0]['J'],d['J'],atol=1.e-14)
    for k in range(n):
        live=np.arange(n)!=k
        for key in r.STATS:
            val=r.aggregate(c[:,live],a[:,live],b[:,live])[0][key].sum() if live.any() else 0
            assert inf[key][k]==pytest.approx(val)


def test_same_action():
    c=np.array([[.2,0.,.3],[0.,.1,0.]])
    a=c*[1.,7.,6.]
    b=np.full(c.shape,.25)
    d,_=r.aggregate(c,a,b)
    for k in ('A','perm','J'):
        np.testing.assert_allclose(d[k],0,atol=1.e-14)


def test_join():
    v=np.repeat(np.arange(4).astype('datetime64[D]')[:,None],17,axis=1)
    v[:,1]+=2
    v[3,3]+=12
    y=np.ones(v.shape)
    y[0,0]=np.nan
    f=np.ones_like(y)
    d,c,a,b=r.panels(y,v,f,f)
    assert c[2,1]==1/68 and c[2,0]==1/51
    assert len(d)==7 and d[-1]-d[-2]>np.timedelta64(1,'D')
    assert (b==0).all()
    v[2,1]=v[1,1]
    with pytest.raises(ValueError):
        r.panels(y,v,f,f)


def test_one_episode():
    a=np.full(60,-.1)
    a[9:12]=3
    d=r.summarize(a)
    assert d['one']>0 and d['span']<0
    assert r.summarize(np.ones(26))['span']==0
    assert r.summarize(np.ones(27))['span']==0
    assert r.summarize(np.ones(28))['span']==1


def test_gates():
    x=pd.DataFrame([dict(branch='t',h=1,block=z,base=b,rule=k,dates=28,
                         **{c+s:1. for c in 'SJA' for s in ('one','span')})
                    for b,k in r.PAIRS for z in ('1Q','2Q','3Q','4Q','Y')])
    support=x[['branch','block','h']].drop_duplicates().assign(active=1).set_index(['branch','block','h']).sort_index()
    inf=pd.DataFrame([dict(branch='t',h=1,base=b,rule=k,S=1.,J=1.,A=1.) for b,k in r.PAIRS for _ in range(17)])
    x.loc[x.block=='1Q','Sone']=0
    assert all(row['passed'] for row in r.gates(x,inf,support))
    x.loc[x.block=='2Q','Aspan']=0
    assert all(not row['passed'] for row in r.gates(x,inf,support))
